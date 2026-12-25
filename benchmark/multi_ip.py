"""Distributed client for the project's isolated Compose network."""
import json
import os
import socket
import sys
import time
from collections import Counter
from pathlib import Path

import client

SHARED = Path("/sync")


def exchange_dir():
    token = os.environ["MULTI_RUN"]
    if not token.isascii() or not token.replace("-", "").isalnum():
        raise ValueError("Invalid benchmark run ID")
    folder = SHARED / token
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def publish(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def worker():
    folder = exchange_dir()
    ip = socket.gethostbyname(socket.gethostname())
    publish(folder / f"{ip}.ready", ip)
    deadline = time.monotonic() + 900
    plan_path = folder / "plan.json"
    while not plan_path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Coordinator did not start the series")
        time.sleep(0.2)
    plan = read(plan_path)
    sequence = plan["peers"].index(ip)
    stride = len(plan["peers"])
    time.sleep(max(0.0, plan["start"] - time.perf_counter()))
    for batch in range(len(plan["queries"]) // stride):
        i = batch*stride + (sequence + batch*17) % stride
        query_id, message = plan["queries"][i]
        status, reply, error, start, end = client.call("POST", client.CHAT, {"message": message})
        row = dict(number=i+1, id=query_id, client_ip=ip, http_status=status,
                   outcome=client.classify(status, reply, error),
                   match_type=reply.get("match_type", ""), elapsed_ms=round(1000*(end-start), 4),
                   start_offset_ms=round(1000*(start-plan["start"]), 4),
                   detail=error or reply.get("detail", ""))
        publish(folder / f"{i+1:03}.result", [row, start, end])


class DistributedSeries:
    def prepare(self, workers):
        self.folder = exchange_dir()
        deadline = time.monotonic() + 180
        while True:
            peers = sorted(read(p) for p in self.folder.glob("*.ready"))
            if len(peers) == workers and len(set(peers)) == workers:
                self.peers = peers
                print(f"Ready: {workers} client containers with distinct addresses.", flush=True)
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Only {len(peers)} of {workers} distinct clients registered.")
            time.sleep(0.25)

    def measure(self, order, questions, report):
        query_ids = order * 5
        start = time.perf_counter() + 2
        publish(self.folder / "plan.json", dict(peers=self.peers, start=start,
                queries=[[i, questions[i]] for i in query_ids]))
        deadline = start + (len(query_ids) // len(self.peers)) * client.TIMEOUT_S + 120
        next_update = 0
        completed = {}
        while len(completed) < len(query_ids):
            for p in self.folder.glob("*.result"):
                index = int(p.stem)
                if index not in completed:
                    completed[index] = read(p)
            now = time.perf_counter()
            if now >= next_update or len(completed) == len(query_ids):
                print(f"Completed {len(completed)}/{len(query_ids)} requests.", flush=True)
                if completed:
                    client.write_csv(report / "requests.partial.csv",
                                     [completed[k][0] for k in sorted(completed)])
                next_update = now + 5
            if now > deadline:
                raise TimeoutError("Not all client containers returned their results.")
            if len(completed) < len(query_ids):
                time.sleep(0.25)
        measured = [completed[i] for i in range(1, len(query_ids)+1)]
        if [v[0]["id"] for v in measured] != query_ids:
            raise ValueError("Question IDs do not match the benchmark plan.")
        return measured

    def audit(self, rows, meter, folder):
        expected = Counter(row["client_ip"] for row in rows)
        observed = meter.get("incoming_by_ip", {})
        per_peer = len(rows) // len(self.peers)
        all_ips = sorted(set(self.peers) | set(observed))
        client.write_csv(folder / "client_ips.csv",
                         [dict(ip=ip, sent=expected[ip], seen_by_api=observed.get(ip, 0)) for ip in all_ips])
        passed = (set(self.peers) == set(expected) == set(observed)
                  and all(expected[ip] == observed[ip] == per_peer for ip in self.peers))
        print(f"API saw {len(observed)} distinct source IPs; per-IP counts verified: {passed}.", flush=True)
        return dict(client_mode="multi_ip", expected_client_ips=len(self.peers),
                    distinct_client_ips_seen=len(observed), ip_counts_verified=int(passed),
                    all_client_ips_seen_by_api=" ".join(sorted(observed)))


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    elif sys.argv[1:] == ["coordinate"]:
        raise SystemExit(client.main(distributed=DistributedSeries()))
    else:
        raise SystemExit("Select worker or coordinate")
