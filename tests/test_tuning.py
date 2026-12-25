import csv
import hashlib

from benchmark.tune import PROFILES, choose


def test_choose_uses_worst_rather_than_best_and_requires_every_response(tmp_path):
    queries = tmp_path / "table9_auto/100_requests.csv"
    queries.parent.mkdir()
    queries.write_bytes(b"input")
    for profile_index, (workers, calls) in enumerate(PROFILES):
        for i, clients in enumerate((50, 100, 50, 100)):
            time = ([100, 100, 100, 2000], [620, 800, 690, 900], [90, 90, 90, 90])[profile_index][i]
            count = 499 if profile_index == 2 and i == 1 else 500
            row = dict(api_version="0.7.8", tuning_id="run", chat_worker_threads=workers,
                       encoder_parallel_calls=calls, encoder_cpu_threads=1, workers=clients,
                       valid_200=count, requests=500, queries_sha256=hashlib.sha256(b"input").hexdigest(),
                       server_limit=clients, distinct_client_ips_seen=clients, ip_counts_verified=1,
                       control_ok=1, after_load_ready=1, recovery_ready=1, p95_ms_200=time)
            folder = tmp_path / "test-results/multi-ip" / f"{workers}-{i}"
            folder.mkdir(parents=True)
            with (folder / "summary.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row, delimiter=";")
                writer.writeheader()
                writer.writerow(row)
    assert choose(tmp_path, "run") == (12, 2)
    assert "CHAT_WORKER_THREADS=12" in (tmp_path / ".env.ryzen").read_text()
