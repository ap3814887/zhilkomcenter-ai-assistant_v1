"""Сравнить законченные серии одного подбора и сохранить лучший профиль Compose."""
import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROFILES = ((8, 1), (12, 2), (24, 3))
ROOT = Path(__file__).resolve().parents[1]


def choose(root, run_id):
    samples = defaultdict(list)
    expected_hash = hashlib.sha256((root / "table9_auto/100_requests.csv").read_bytes()).hexdigest()
    for report in sorted((root / "test-results/multi-ip").glob("*/summary.csv")):
        with report.open(encoding="utf-8-sig", newline="") as stream:
            row = next(csv.DictReader(stream, delimiter=";"), {})
        if row.get("tuning_id") != run_id:
            continue
        profile = (int(row["chat_worker_threads"]), int(row["encoder_parallel_calls"]))
        clients = int(row["workers"])
        valid = (row["api_version"] == "0.7.8" and row["queries_sha256"] == expected_hash
                 and row["valid_200"] == row["requests"] == "500"
                 and row["ip_counts_verified"] == row["recovery_ready"] == row["control_ok"] == row["after_load_ready"] == "1"
                 and clients == int(row["server_limit"]) == int(row["distinct_client_ips_seen"])
                 and row["encoder_cpu_threads"] == "1")
        p95 = float(row["p95_ms_200"] or "inf")
        samples[profile].append((clients, p95 if valid else math.inf))
    ranked = []
    for profile in PROFILES:
        series = samples[profile]
        if Counter(clients for clients, _ in series) != {50: 2, 100: 2}:
            continue
        worst = max(p95 for _, p95 in series)
        if math.isfinite(worst):
            ranked.append((worst, sum(p95 for _, p95 in series) / len(series), profile))
            print(f"Workers/encoder {profile}, worst P95 = {worst:.2f} ms")
    if not ranked:
        raise ValueError("No complete, healthy profile. Inspect test-results/multi-ip.")
    worst, _, (workers, encoder) = min(ranked)
    contents = (f"# Run {run_id}, worst observed P95 {worst:.2f} ms\n"
                f"CHAT_WORKER_THREADS={workers}\nENCODER_PARALLEL_CALLS={encoder}\nENCODER_CPU_THREADS=1\n")
    for path in (root / "test-results" / f"{run_id}.env", root / ".env.ryzen"):
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(contents, encoding="ascii")
        temp.replace(path)
    print(f"Selected {workers} chat threads / {encoder} encoder calls. Profile saved to .env.ryzen")
    return workers, encoder


if __name__ == "__main__":
    choose(ROOT, sys.argv[1])
