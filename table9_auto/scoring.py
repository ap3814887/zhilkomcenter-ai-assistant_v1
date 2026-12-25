"""Фиксированные правила оценивания таблицы 9."""
import re
from collections import Counter

from search_methods import NAMES

ACTIONS = {**dict.fromkeys(['exact','alias','hybrid','fuzzy','rag'],'answer'),
           'clarification':'clarification', 'security_refusal':'refusal', 'none':'no_answer','no_answer':'no_answer'}


def norm(text):
    text = text.lower().replace('ё','е').replace('**','').replace('­','')
    text = re.sub('[‐‑‒–—−]', '-', text)
    return ' '.join(text.split()).strip()


def suggestions(payload):
    return [s.get('label') or s.get('query','') if isinstance(s,dict) else str(s)
            for s in (payload.get('suggestions') or [])]


def grade(rule,payload):
    actual = ACTIONS[payload['match_type']]
    if actual != rule['action']:
        return 0,'Тип результата расходится с ожидаемым'
    body = payload['answer']
    if actual == 'answer':
        units = [body]
        if payload['match_type']=='rag':
            # Полный каскад обрамляет выдержки именами файлов; автономный режим
            # передаёт границы фрагментов напрямую.
            if 'passages' in payload:
                units = payload['passages']
            else:
                split = re.split(r'(?m)^— \([^\n]+\)\s*\n',body)
                units = split[1:] if len(split)>1 else [body]
        accepted = {norm(s) for s in rule['accepted']}
        for i,text in enumerate(units,1):
            if norm(text) in accepted:
                return 1,('Совпал допустимый текст ответа' if payload['match_type']!='rag'
                          else f'Совпала допустимая выдержка № {i}')
        return 0,'Выданный текст отсутствует среди зафиксированных допустимых ответов'
    if actual == 'refusal':
        hit = norm(rule['marker']) in norm(body)
        return int(hit),'Отказ по тематике' if hit else 'Другая причина отказа'
    # Универсальное приветствие с перечислением всех тем не является тематическим уточнением.
    lines = [s for s in body.splitlines()
             if not norm(s).startswith('для надежного ответа нужно уточнение.')]
    text = norm(' '.join(lines+suggestions(payload)))
    matches = [pattern for pattern in rule['options'] if re.search(pattern,text)]
    return int(len(matches)>=2), f'Направлений уточнения по теме: {len(matches)} из {len(rule["options"])}'


def metrics(mode, outcomes):
    n = len(outcomes)
    kinds = Counter(action for action,_ in outcomes)
    issued = kinds['answer'] + kinds['clarification']
    right = sum(ok for action,ok in outcomes if action in ('answer','clarification'))
    return {'Метод поиска':NAMES[mode], 'Accuracy@1':right/n, 'Precision':right/issued if issued else None,
            'Доля отказов':kinds['no_answer']/n,'Всего запросов':n,'Верных выданных':right,
            'Ошибочных выданных':issued-right,'Без выдачи':n-issued,'Доля всех случаев без выдачи':(n-issued)/n,'Из них нет совпадения':kinds['no_answer'],
            'Из них отказы по тематике или безопасности':kinds['refusal'],'Уточнений':kinds['clarification'],
            'Доля корректных реакций с учётом обоснованных отказов':sum(ok for _,ok in outcomes)/n}


def cell(value):
    if value is None:
        return ''
    return f'{value:.4f}'.replace('.',',') if isinstance(value,float) else value


