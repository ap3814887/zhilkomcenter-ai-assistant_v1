"""Пять методов на общем наборе, автоматическая оценка по опубликованным эталонам."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from search_methods import NAMES, TRIGRAM_THRESHOLD, evaluate, exact
from scoring import ACTIONS, cell, grade, metrics, norm, suggestions

ROOT = Path(__file__).resolve().parent
GROUPS = {'Точные формулировки':25, 'Переформулированные запросы':25, 'Запросы с опечатками':20,
          'Неполные запросы':20, 'Нерелевантные запросы':10}
LABELS = {'answer':'Справочный ответ', 'clarification':'Уточнение', 'refusal':'Отказ по тематике'}
FIELDS = ['Метод','ID','Группа запросов','Текст запроса','Ожидаемая реакция','Эталон','match_type','Ответ',
          'Подсказки','Источники','Правило','Зачёт реакции','Зачёт для Accuracy@1','Основание']
CONFIG = ('app_version','embedding_model','embedding_revision','spacy_model','chunk_size','chunk_overlap','min_sim',
          'rag_min_score','top_k','hybrid_answer_threshold','hybrid_maybe_threshold','adaptive_threshold_enabled',
          'short_query_tokens','short_query_threshold_bonus','hybrid_semantic_weight','hybrid_trigram_weight',
          'hybrid_category_weight','domain_filter_enabled','domain_min_score')


def load_dataset(folder):
    with (folder/'100_requests.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f,delimiter=';'))
    rules = json.loads((folder/'rules.json').read_text(encoding='utf8'))
    if Counter(r['Группа запросов'] for r in rows) != GROUPS or len({r['ID'] for r in rows}) != 100:
        raise ValueError('Нарушен состав выборки или повторяются ID.')
    if len({norm(r['Текст запроса']) for r in rows}) != 100 or any(not r['Текст запроса'].strip() for r in rows):
        raise ValueError('Проверьте тексты запросов и дубликаты.')
    for r in rows:
        rule = rules[r['Правило']]
        if LABELS[rule['action']] != r['Ожидаемая реакция']:
            raise ValueError('Тип эталона не соответствует правилу для '+r['ID'])
        if rule['action']=='answer' and norm(r['Эталон']) not in {norm(s) for s in rule['accepted']}:
            raise ValueError('Эталон не входит в правило для '+r['ID'])
    return rows,rules


def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def run(exact_only=False, out=None, source_root=None):
    sys.path.insert(0,str(source_root or os.getcwd()))
    import app
    code_version = getattr(app, "__version__", "0.7.0")
    from app.core.config import settings
    from app.services.kb_version import fingerprint
    modes = ['exact'] if exact_only else ['exact','trigram','semantic','fragments','cascade']
    now = datetime.now(timezone.utc)
    out = out or ROOT/'results'/(now.strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
    out.mkdir(parents=True)
    for name in ('100_requests.csv','rules.json'):
        shutil.copyfile(ROOT/name,out/name)
    rows,rules = load_dataset(out)
    from app.services.quick_answers import ALIASES
    write_json(out/'alias_mapping.json', dict(sorted(ALIASES.items())))
    alias_hash = hashlib.sha256((out/'alias_mapping.json').read_bytes()).hexdigest()
    from app.services.kb_memory import read_documents
    document_hash = hashlib.sha256(json.dumps(read_documents(),ensure_ascii=False).encode()).hexdigest()
    fp = fingerprint()
    meta = dict(complete=False, code_version=code_version, alias_count=len(ALIASES), aliases_sha256=alias_hash, started_utc=now.isoformat(), modes=modes, knowledge_base_fingerprint=fp, document_sha256=document_hash,
                dataset_sha256=hashlib.sha256((out/'100_requests.csv').read_bytes()).hexdigest(),
                rules_sha256=hashlib.sha256((out/'rules.json').read_bytes()).hexdigest(),
                project_settings={k:getattr(settings,k) for k in CONFIG}, rewrite_used=False,
                trigram_cutoff_exclusive=TRIGRAM_THRESHOLD)
    write_json(out/'run.json',meta)
    try:
        if not exact_only:
            from app.db.session import SessionLocal
            from app.services.kb_version import index_is_current
            from app.services.nlp import NLPService
            from app.services.retriever import Retriever
            with SessionLocal() as db:
                if not index_is_current(db):
                    raise RuntimeError('Поисковый индекс не готов.')
            print(f'Загрузка модели для версии {code_version}…', flush=True)
            retriever = Retriever(NLPService())
        totals = []
        with (out/'protocol.csv').open('x',encoding='utf-8-sig',newline='') as f:
            writer = csv.writer(f,delimiter=';')
            writer.writerow(FIELDS)
            for mode in modes:
                outcomes=[]
                for n,r in enumerate(rows,1):
                    q = r['Текст запроса']
                    if mode=='exact':
                        payload = exact(q)
                    else:
                        with SessionLocal() as db:
                            payload = evaluate(mode,q,db,retriever)
                    ok,reason = grade(rules[r['Правило']],payload)
                    action=ACTIONS[payload['match_type']]
                    outcomes.append((action,ok))
                    writer.writerow([NAMES[mode],r['ID'],r['Группа запросов'],q,r['Ожидаемая реакция'],
                                     r['Эталон'],payload['match_type'],payload['answer'],' | '.join(suggestions(payload)),
                                     json.dumps(payload.get('sources',[]),ensure_ascii=False),r['Правило'],ok,
                                     int(ok and action in ('answer','clarification')),reason])
                    if n%25==0:
                        f.flush()
                        print(f'{NAMES[mode]}: {n}/{len(rows)}',flush=True)
                totals.append(metrics(mode,outcomes))
        if not exact_only:
            from dialogue_report import run_report
            run_report(out, rules, retriever, SessionLocal)
            from hybrid_diagnostics import run_diagnostics
            meta['hybrid_calibration'] = run_diagnostics(out, rows, rules, retriever, SessionLocal,
                                                         ROOT/'calibration.json')
        if fingerprint()!=fp:
            raise ValueError('Во время опыта изменилась база знаний.')
        if not exact_only:
            with SessionLocal() as db:
                if not index_is_current(db):
                    raise ValueError('Во время опыта изменился индекс.')
        with (out/'table9.csv').open('x',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,list(totals[0]),delimiter=';')
            w.writeheader()
            w.writerows([{k:cell(v) for k,v in row.items()} for row in totals])
        meta['complete']=True
        print('\nМетод | Accuracy@1 | Precision | Доля отказов')
        for row in totals:
            print(' | '.join(str(cell(row[k])) for k in ('Метод поиска','Accuracy@1','Precision','Доля отказов')))
        print(f'Готово: {out.name}/table9.csv и {out.name}/protocol.csv')
        return out
    except Exception as exc:
        meta['error']=str(exc)
        raise
    finally:
        write_json(out/'run.json',meta)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--exact-only',action='store_true',help='Только точное сопоставление, 100 запросов')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--source-root',type=Path)
    args=parser.parse_args()
    try:
        run(args.exact_only,args.output,args.source_root)
    except (KeyError,RuntimeError,ValueError,OSError) as e:
        raise SystemExit(str(e)) from e
