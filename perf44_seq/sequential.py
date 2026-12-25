"""Local HTTP experiment for section 4.4. Executed inside the project's Docker network."""
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HOST, PORT = 'api', 8000
DATA = Path('/benchdata/100_requests.csv')
RESULTS = Path('/bench/results')
KINDS = {'exact', 'alias', 'fuzzy', 'hybrid', 'rag', 'clarification', 'security_refusal', 'none', 'no_answer'}

def call(route, message=None):
    data = None if message is None else json.dumps({'message': message}, ensure_ascii=False).encode()
    conn = HTTPConnection(HOST, PORT, timeout=60)
    status = 0
    started = time.perf_counter()
    try:
        conn.request('GET' if data is None else 'POST', '/api/v1/' + route, body=data,
                     headers={'Content-Type': 'application/json'})
        response = conn.getresponse()
        status = response.status
        payload = json.loads(response.read())
        if not isinstance(payload, dict):
            raise ValueError('JSON object expected')
        error = ''
    except (OSError, HTTPException, ValueError) as exc:
        payload, error = {}, type(exc).__name__
    finally:
        conn.close()
    return status, payload, error, (time.perf_counter() - started) * 1000

def measure(item):
    idx, case = item
    status, obj, error, ms = call('chat', case['Текст запроса'])
    kind = obj.get('match_type', '')
    ok = status == 200 and not error and kind in KINDS and isinstance(obj.get('answer'), str) and bool(obj['answer'].strip())
    return dict(number=idx, id=case['ID'], group=case['Группа запросов'], status=status,
                ok=int(ok), match_type=kind, elapsed_ms=round(ms, 4),
                detail=error or ('' if ok else str(obj.get('detail', 'unexpected_response'))[:180]))

def distribution(times):
    if not times:
        return dict(mean_ms='', p95_ms='', max_ms='')
    return dict(mean_ms=round(statistics.mean(times), 3),
                p95_ms=round(sorted(times)[math.ceil(.95 * len(times))-1], 3),
                max_ms=round(max(times), 3))

def load_cases():
    with DATA.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter=';'))
    groups = defaultdict(list)
    for row in rows:
        groups[row['Группа запросов']].append(row)
    if len({r['ID'] for r in rows}) != 100 or sorted(map(len, groups.values())) != [10,20,20,25,25]:
        raise ValueError('Expected the original Table 8 dataset of 100 questions')
    rng = random.Random(44)
    for bucket in groups.values():
        rng.shuffle(bucket)
    # Weighted interleaving keeps short prefixes representative of all five groups.
    ordered = sorted(((i+.5)/len(bucket), group, row['ID'], row)
                     for group,bucket in groups.items() for i,row in enumerate(bucket))
    return [x[-1] for x in ordered]

def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=';')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: str(v).replace('.', ',') if isinstance(v,float) else v for k,v in row.items()})

def series(name, count, workers, gap, cases):
    print(f'{name}: {count} requests, {workers} workers', flush=True)
    items = [(i+1, cases[i % len(cases)]) for i in range(count)]
    start = time.perf_counter()
    results = []
    for item in items:
        sent = time.perf_counter()
        results.append(measure(item))
        if item[0] % 50 == 0:
            print(f'  {item[0]}/{count}', flush=True)
        if gap and item[0] != count:
            time.sleep(max(0, gap-(time.perf_counter()-sent)))
    duration = time.perf_counter()-start
    for row in results:
        row['series'] = name
    success = [r for r in results if r['ok']]
    codes = Counter(r['status'] for r in results)
    busy = sum(r['status']==503 and r['detail'].startswith('Сервис занят') for r in results)
    summary = dict(series=name, requests=count, workers=workers, valid_200=len(success),
                   http_429=codes[429], busy_503=busy, other_503=codes[503]-busy,
                   transport_no_status=codes[0], other_failures=count-len(success)-codes[429]-codes[503]-codes[0],
                   success_pct=round(100*len(success)/count,2), **distribution([r['elapsed_ms'] for r in success]),
                   elapsed_series_s=round(duration,3), valid_per_second=round(len(success)/duration,3))
    return results, summary

def run(folder, gap, cases):
    summaries, rows, probes = [], [], []
    def checkpoint(label, route, message=None):
        status, obj, error, ms = call(route, message)
        if route == 'chat':
            good = status==200 and obj.get('match_type')=='exact' and bool(obj.get('answer','').strip())
        else:
            good = status==200 and obj.get('status')=='ok'
        probes.append(dict(stage=label, route=route, status=status, passed=int(bool(good and not error)),
                           elapsed_ms=round(ms,3), detail=error or str(obj.get('checks',obj.get('match_type','')))))
        write_csv(folder/'checks.csv', probes)
        return good and not error
    if not checkpoint('before','health'):
        raise RuntimeError('API health check failed')
    for row in cases[:5]:
        code, obj, error, _=call('chat',row['Текст запроса'])
        if code!=200 or error or obj.get('match_type') not in KINDS:
            raise RuntimeError(f'Warm-up failed: {code} {error}')
        if gap:
            time.sleep(gap)
    for label,n,workers in [('seq_10',10,1),('seq_50',50,1),('seq_100',100,1),('seq_500',500,1)]:
        batch, summary=series(label,n,workers,gap,cases)
        rows.extend(batch)
        summaries.append(summary)
        write_csv(folder/'requests.csv',rows)
        write_csv(folder/'summary.csv',summaries)
        checkpoint(label,'health')
        if gap:
            time.sleep(gap)
    checkpoint('after_load','live')
    by_kind=defaultdict(list)
    for row in rows:
        if row['ok']:
            by_kind[(row['series'],row['match_type'])].append(row['elapsed_ms'])
    if by_kind:
        write_csv(folder/'by_match_type.csv',[dict(series=s,match_type=k,n=len(t),**distribution(t))
                    for (s,k),t in sorted(by_kind.items())])
    baseline = {10:(185.44,534.53,534.53), 50:(141.76,453.56,521.22),
                100:(135.00,457.82,532.95), 500:(138.56,485.77,602.36)}
    comparison = []
    for summary in summaries:
        n = summary['requests']
        for field, old in zip(('mean_ms','p95_ms','max_ms'), baseline[n]):
            new = summary[field]
            comparison.append(dict(requests=n, metric=field, original_ms=old,
                                   current_ms=new, valid_200=summary['valid_200'],
                                   reduction_pct=round(100*(old-new)/old,2)
                                   if summary['valid_200']==n else ''))
    write_csv(folder/'comparison.csv', comparison)
    return all(p['passed'] for p in probes) and all(s['valid_200']==s['requests'] for s in summaries)

def main():
    sys.path.insert(0,'/app')
    from app.core.config import settings
    from app import __version__
    mode = os.environ.get('SEQ44_MODE', 'paced')
    expected_rate = {'fast': 1000, 'paced': 30}.get(mode)
    if __version__ != '0.7.8' or expected_rate != settings.rate_limit_per_minute:
        raise RuntimeError(f'Unexpected version or rate limit for benchmark mode {mode!r}')
    gap = 0.0 if mode == 'fast' else 2.15
    print(f'Mode: {mode}, interval: {gap} s, per-IP limit: {expected_rate}/min', flush=True)
    digest=hashlib.sha256(DATA.read_bytes()).hexdigest()
    if digest != 'f48d40bd2b32c87c7f5ae880d27420f8edeed3953bc966b64ea6ac808def10b9':
        raise RuntimeError('Expected original table9_auto/100_requests.csv from 0.7.8')
    cases=load_cases()
    expected_order = Path('/app/benchmark/order.txt').read_text().splitlines()
    if [r['ID'] for r in cases] != expected_order:
        raise RuntimeError('Control question order differs from the reference')

    folder=RESULTS/(mode+'_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True)
    meta=dict(version=__version__, start_utc=datetime.now(timezone.utc).isoformat(),
              rate_per_min=settings.rate_limit_per_minute, concurrent_limit=settings.max_concurrent_requests,
              mode=mode, sequential_start_interval_s=gap, warmup_count=5,
              chat_worker_threads=settings.chat_worker_threads, encoder_parallel_calls=settings.encoder_parallel_calls,
              search_cache_size=settings.search_cache_size, query_vector_cache_size=settings.query_vector_cache_size,
              dataset_sha256=digest,
              client_platform=platform.platform(), client_python=platform.python_version(), visible_cpus=os.cpu_count(),
              transport='HTTP inside Compose network, fresh connection; no retries', status='incomplete')
    try:
        healthy=run(folder,gap,cases)
        meta['status']='completed' if healthy else 'completed_with_errors'
    except BaseException as exc:
        meta['error']=str(exc)
        raise
    finally:
        meta['end_utc']=datetime.now(timezone.utc).isoformat()
        (folder/'run.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        archive=folder.with_suffix('.zip')
        with ZipFile(archive,'x', ZIP_DEFLATED) as z:
            for f in sorted(folder.iterdir()):
                z.write(f, f.name)
        print('Report: perf44_seq/results/'+archive.name,flush=True)
    return 0 if healthy else 2

if __name__=='__main__':
    sys.exit(main())
