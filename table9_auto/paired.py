"""Воспроизводимое сравнение исходной и доработанной версий на одной базе."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from uuid import uuid4
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CURRENT = "0.7.8"
DEFAULT_BASELINE = "0.7.3"
REFERENCES = {
    "0.7.3": ("reference_v073.zip", "b2848ddbf23f723e1a4a560c404dd366abb2c17e917a16046133faf43b82b5ac"),
    "0.7.2": ("reference_v072.zip", "f6e060e67c6ea54b98b96214ae98f20899841ad95fba914d22c01714af1676d1"),
    "0.7.0": ("reference_v070.zip", "91f32bd53601c6a775b2ead622211a6bf04da7289a79800b633695a5b5cc4399"),
    "0.7.1": ("reference_v071.zip", "fbdfd39b88f14dd8f49d3d31a7fb0136d17531e55bc967f04cbc71777cb1aa14"),
}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter=';'))


def comparable_meta(path):
    meta = json.loads((path/'run.json').read_text(encoding='utf8'))
    if not meta['complete'] or meta['code_version'] != path.name:
        raise ValueError(f'Версия или статус серии неверны: {path.name}')
    settings = dict(meta['project_settings'])
    settings.pop('app_version')
    return (meta['dataset_sha256'], meta['rules_sha256'], meta['document_sha256'],
            meta.get('hybrid_calibration', {}).get('calibration_sha256'), settings)


def merge(out, exact_only, baseline=DEFAULT_BASELINE):
    before, after = out / baseline, out / CURRENT
    if comparable_meta(before) != comparable_meta(after):
        raise ValueError('Исходные условия двух прогонов различаются.')
    metrics = ['Accuracy@1','Precision','Доля отказов']
    data = []
    for version_dir in (before, after):
        cases = read_csv(version_dir/'table9.csv')
        if not exact_only:
            thresholds = read_csv(version_dir/'hybrid_thresholds.csv')
            configured = float(json.loads((version_dir/'run.json').read_text(encoding='utf8'))['hybrid_calibration']['configured_base'])
            for r in thresholds:
                if r['Выборка'] != 'Контроль':
                    continue
                if float(r['Базовый порог'].replace(',', '.')) == configured:
                    cases.append({**r, 'Метод поиска': 'Гибрид по карточкам: порог приложения'})
                if r['Выбран по настройке'] == '1':
                    cases.append({**r, 'Метод поиска': 'Гибрид по карточкам: порог с настроечной выборки'})
        data.append({r['Метод поиска']: r for r in cases})
    if data[0].keys() != data[1].keys():
        raise ValueError('Режимы двух серий различаются.')
    rows = []
    for mode in data[0]:
        old, new = [version[mode] for version in data]
        row = {'Метод поиска': mode}
        for metric in metrics:
            a, b = old[metric], new[metric]
            row[f'{metric} v{baseline}'] = a
            row[f'{metric} v{CURRENT}'] = b
            row[f'Изменение {metric}'] = (f"{float(b.replace(',','.'))-float(a.replace(',','.')):+.4f}".replace('.',',')
                                          if a and b else '')
        row[f'Порог v{baseline}'] = old.get('Базовый порог','')
        row[f'Порог v{CURRENT}'] = new.get('Базовый порог','')
        rows.append(row)
    with (out/'comparison.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=';')
        writer.writeheader()
        writer.writerows(rows)
    print('\nМетод | Accuracy@1 до → после | Precision до → после', flush=True)
    for row in rows:
        acc = f"{row[f'Accuracy@1 v{baseline}']} → {row[f'Accuracy@1 v{CURRENT}']}"
        precision = f"{row[f'Precision v{baseline}']} → {row[f'Precision v{CURRENT}']}"
        print(f"{row['Метод поиска']} | {acc} | {precision}")



def run(exact_only=False, baseline=DEFAULT_BASELINE):
    project = Path.cwd()
    sys.path.insert(0, str(project))
    from app import __version__
    from app.core.config import settings
    if __version__ != CURRENT:
        raise ValueError('Для запуска требуется каталог проекта v0.7.8.')
    out = HERE/'results'/(datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
    out.mkdir(parents=True)
    print('Результаты этого запуска: table9_auto/results/'+out.name, flush=True)
    filename, expected_hash = REFERENCES[baseline]
    ref = HERE / filename
    if hashlib.sha256(ref.read_bytes()).hexdigest() != expected_hash:
        raise ValueError('Изменён снимок исходной версии.')
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(ref) as archive:
            archive.extractall(tmp)
        for version, src in ((baseline, tmp), (CURRENT, project)):
            print(f'\nПроверка версии {version}', flush=True)
            args = [sys.executable, str(HERE/'auto.py'), '--source-root', str(src), '--output', str(out/version)]
            if exact_only:
                args.append('--exact-only')
            env = {**os.environ, 'APP_VERSION': version, 'KB_DIR': str(settings.kb_path)}
            if exact_only:
                subprocess.run(args, cwd=project, env=env, check=True)
                continue
            # Обе версии получают собственную временную базу и собственный индекс.
            import psycopg
            from psycopg import sql
            from sqlalchemy.engine import make_url
            url = make_url(os.environ["BENCH_ADMIN_URL"])
            name = "retrieval_test_" + uuid4().hex
            with psycopg.connect(url.set(drivername="postgresql").render_as_string(hide_password=False),
                                 autocommit=True) as admin:
                admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
                try:
                    env["DATABASE_URL"] = url.set(database=name).render_as_string(hide_password=False)
                    subprocess.run([sys.executable,"-m","alembic","upgrade","head"],cwd=project,env=env,check=True)
                    subprocess.run([sys.executable,"-m","app.cli","ingest"],cwd=src,env=env,check=True)
                    subprocess.run(args, cwd=project,env=env,check=True)
                finally:
                    admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
    merge(out, exact_only, baseline)
    if not exact_only:
        from alias_lexical_check import run as check_lexical
        check_lexical(HERE, out / CURRENT)
    print('Готово. Откройте table9_auto/results/'+out.name+'/comparison.csv')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exact-only', action='store_true')
    parser.add_argument('--baseline', choices=tuple(REFERENCES), default=DEFAULT_BASELINE)
    args = parser.parse_args()
    try:
        run(args.exact_only, args.baseline)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        raise SystemExit(str(err)) from err
