"""Repeat the single-IP parallel series on the private Compose service api."""
import csv
import hashlib
import http.client
import json
import math
import os
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

QUERY_FILE = Path("/bench/queries.csv")
ORDER_FILE = Path("/bench/order.txt")
OUTPUT_DIR = Path("/reports")
HOST, PORT = "api", 8000
CHAT = "/api/v1/chat"
TIMEOUT_S = 180


def call(method, path, data=None):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=TIMEOUT_S)
    body = json.dumps(data, ensure_ascii=False).encode("utf-8") if data is not None else None
    start = time.perf_counter()
    status = 0
    reply = {}
    error = ""
    try:
        conn.request(method, path, body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        status = response.status
        payload = json.loads(response.read())
        if isinstance(payload, dict):
            reply = payload
        else:
            error = "Invalid JSON response object"
    except (OSError, http.client.HTTPException, ValueError) as exc:
        error = type(exc).__name__ + ": " + str(exc)
    finally:
        end = time.perf_counter()
        conn.close()
    return status, reply, error, start, end


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def classify(status, reply, error):
    if status == 503:
        return "busy_503" if "Сервис занят" in str(reply.get("detail", "")) else "other_503"
    if status == 429:
        return "http_429"
    if status == 0:
        return "transport_error"
    if (status == 200 and not error and isinstance(reply.get("answer"), str)
            and reply["answer"].strip() and reply.get("match_type")):
        return "valid_200"
    return "other_response"


def occurrence_times(measured):
    """Сравнивает первые появления формулировок в измеряемой серии с повторами."""
    seen = set()
    groups = {"first": [], "repeat": []}
    totals = Counter()
    for row, start, end in sorted(measured, key=lambda item: (item[1], item[0]["number"])):
        group = "repeat" if row["id"] in seen else "first"
        seen.add(row["id"])
        totals[group] += 1
        if row["outcome"] == "valid_200":
            groups[group].append(row["elapsed_ms"])
    metrics = {}
    for group, times in groups.items():
        metrics[f"{group}_requests"] = totals[group]
        metrics[f"{group}_valid_200"] = len(times)
        metrics[f"{group}_mean_ms_200"] = round(mean(times), 3) if times else ""
        metrics[f"{group}_p95_ms_200"] = (round(sorted(times)[math.ceil(.95 * len(times))-1], 3)
                                          if times else "")
    return metrics


def main(distributed=None):
    workers = int(os.environ.get("LOADTEST_WORKERS", "50"))
    limit = int(os.environ.get("LOADTEST_LIMIT", "50"))
    if workers not in (50, 100) or limit not in (4, 50, 100):
        raise ValueError("Expected workers 50/100 and API limit 4/50/100.")
    print("Checking API and sending 5 warm-up requests ...", flush=True)
    with QUERY_FILE.open(encoding="utf-8-sig", newline="") as stream:
        questions = {row["ID"]: row["Текст запроса"] for row in csv.DictReader(stream, delimiter=";")}
    order = ORDER_FILE.read_text().splitlines()
    if len(questions) != 100 or len(order) != 100 or set(order) != questions.keys():
        raise ValueError("The 100 control questions and recorded order must match.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = OUTPUT_DIR / f"{stamp}_limit{limit}_workers{workers}"
    folder.mkdir(parents=True, exist_ok=False)
    if distributed:
        distributed.prepare(workers)
    checks = []

    def check(stage, method, route, data=None):
        status, reply, error, start, end = call(method, route, data)
        ok = status == 200 and not error
        if route.endswith("/health"):
            ok = ok and reply.get("status") == "ok" and all(
                reply.get("checks", {}).get(key) for key in ("database", "knowledge_base", "models"))
        if route == CHAT:
            ok = classify(status, reply, error) == "valid_200"
        checks.append(dict(stage=stage, path=route, status=status, ok=int(bool(ok)),
                           elapsed_ms=round((end-start)*1000, 3),
                           detail=error or json.dumps(reply, ensure_ascii=False)))
        write_csv(folder / "checks.csv", checks)
        return bool(ok), reply

    ready, _ = check("before", "GET", "/api/v1/health")
    if not ready:
        raise RuntimeError("API not ready. See checks.csv.")
    for query_id in order[:5]:
        ok, _ = check("warmup", "POST", CHAT, {"message": questions[query_id]})
        if not ok:
            raise RuntimeError("Warm-up failed. See checks.csv.")
    ok, limits = check("before_series", "POST", "/_bench/reset", {})
    if not ok or limits.get("limit") != limit or limits.get("rate_per_minute") != 1000:
        raise RuntimeError("Running API settings do not match benchmark configuration.")
    partial_path = folder / "requests.partial.csv"
    if distributed:
        measured = distributed.measure(order, questions, folder)
    else:
        gate = threading.Barrier(workers)
        series_start = time.perf_counter()

        def invoke(item):
            number, query_id = item
            if number <= workers:
                gate.wait(timeout=60)
            status, reply, error, start, end = call("POST", CHAT, {"message": questions[query_id]})
            row = dict(number=number, id=query_id, http_status=status, outcome=classify(status, reply, error),
                       match_type=reply.get("match_type", ""), elapsed_ms=round((end-start)*1000, 4),
                       start_offset_ms=round((start-series_start)*1000, 4),
                       detail=error or reply.get("detail", ""))
            return row, start, end

        jobs = order * 5
        measured = []
        columns = ("number", "id", "http_status", "outcome", "match_type",
                   "elapsed_ms", "start_offset_ms", "detail")
        print(f"Starting {len(jobs)} requests with {workers} client threads. "
              f"Running results: test-results/loadtest/{folder.name}/{partial_path.name}", flush=True)
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            with partial_path.open("x", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns, delimiter=";")
                writer.writeheader()
                stream.flush()
                pending = {pool.submit(invoke, item) for item in enumerate(jobs, 1)}
                next_update = time.perf_counter() + 5
                statuses = Counter()
                while pending:
                    remaining = max(0, next_update - time.perf_counter())
                    finished, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
                    for future in finished:
                        item = future.result()
                        measured.append(item)
                        row = item[0]
                        writer.writerow(row)
                        statuses[row["outcome"]] += 1
                    if finished:
                        stream.flush()
                    now = time.perf_counter()
                    if now >= next_update or not pending:
                        print(f"{len(measured)}/{len(jobs)} completed in {now-series_start:.1f}s | "
                              f"valid 200: {statuses['valid_200']} | "
                              f"503: {statuses['busy_503']+statuses['other_503']} | "
                              f"429: {statuses['http_429']} | "
                              f"other: {statuses['other_response']+statuses['transport_error']}",
                              flush=True)
                        next_update = now + 5
        except KeyboardInterrupt:
            gate.abort()
            print(f"Interrupted. Partial results: test-results/loadtest/{folder.name}/{partial_path.name}",
                  flush=True)
            return 130
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        measured.sort(key=lambda item: item[0]["number"])
    rows = [item[0] for item in measured]
    write_csv(folder / "requests.csv", rows)
    partial_path.unlink(missing_ok=True)
    starts = [s for _, s, _ in measured]
    ends = [e for _, _, e in measured]
    events = [(s, 1) for s in starts] + [(e, -1) for e in ends]
    running = peak = 0
    for _, delta in sorted(events):
        running += delta
        peak = max(peak, running)
    stats_ok, meter = check("after_series", "GET", "/_bench/stats")
    live_ok, _ = check("after_series", "GET", "/api/v1/live")
    health_ok, _ = check("after_series", "GET", "/api/v1/health")
    counts = Counter(row["outcome"] for row in rows)
    times = sorted(row["elapsed_ms"] for row in rows if row["outcome"] == "valid_200")
    summary = dict(api_version=limits.get("version"), requests=len(rows), workers=workers,
                   server_limit=limit, rate_limit_per_ip=1000, timeout_s=TIMEOUT_S,
                   client_peak_in_flight=peak, server_peak_admitted=meter.get("peak"),
                   server_admitted_total=meter.get("admitted"),
                   client_ips_seen_by_api=" ".join(meter.get("client_ips", [])),
                   valid_200=counts["valid_200"], busy_503=counts["busy_503"],
                   other_503=counts["other_503"], http_429=counts["http_429"],
                   transport_errors=counts["transport_error"], other_responses=counts["other_response"],
                   success_pct=round(100*len(times)/len(rows), 2),
                   mean_ms_200=round(mean(times), 3) if times else "",
                   p95_ms_200=round(times[math.ceil(0.95*len(times))-1], 3) if times else "",
                   max_ms_200=round(times[-1], 3) if times else "",
                   elapsed_series_s=round(max(ends)-min(starts), 3),
                   queries_sha256=hashlib.sha256(QUERY_FILE.read_bytes()).hexdigest(),
                   after_load_ready=int(live_ok and health_ok), recovery_ready="", control_ok="")
    timely = sum(t < 1000 for t in times)
    summary["valid_200_under_1000ms"] = timely
    summary["p95_target_met"] = int(len(times) == len(rows) == 500 and timely >= 475)
    print(f"Under 1000 ms: {timely}/{len(rows)}. P95 target with all 500 served: {summary['p95_target_met']}")
    summary["tuning_id"] = os.environ.get("RYZEN_TUNING_ID", "")
    summary.update(limits.get("resources", {}))
    summary.update(occurrence_times(measured))
    if distributed:
        summary.update(distributed.audit(rows, meter, folder))
    write_csv(folder / "summary.csv", [summary])
    print(f"HTTP 200: {len(times)}/500; busy 503: {counts['busy_503']}; HTTP 429: {counts['http_429']}")
    print(f"Peak in flight on client: {peak}; peak admitted by API: {meter.get('peak')}.")
    print("Waiting 61 seconds for the follow-up readiness check ...", flush=True)
    time.sleep(61)
    recovered, _ = check("recovery", "GET", "/api/v1/health")
    answered, _ = check("recovery", "POST", CHAT, {"message": "До какого числа нужно передавать показания?"})
    summary.update(recovery_ready=int(recovered), control_ok=int(answered))
    write_csv(folder / "summary.csv", [summary])
    directory = "multi-ip" if distributed else "loadtest"
    print(f"Report: test-results/{directory}/{folder.name}")
    if not (stats_ok and live_ok and health_ok and recovered and answered
            and summary.get("ip_counts_verified", 1)):
        print("A diagnostic check failed. See checks.csv.")
        return 1
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print("Interrupted; the run was not completed.", flush=True)
        exit_code = 130
    if exit_code == 130:
        # The client is a standalone container. Socket reads in unfinished
        # executor threads could otherwise hold it open until their timeout.
        os._exit(130)
    raise SystemExit(exit_code)
