"""Measure admitted chat requests on the isolated single-worker benchmark server."""
from collections import Counter
import os
from pathlib import Path

from starlette.middleware import Middleware

from app.core.config import settings
from app.main import app


def server_resources():
    def read(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return ""
    cpu_name = next((line.partition(":")[2].strip() for line in read("/proc/cpuinfo").splitlines()
                     if line.startswith("model name")), "")
    return dict(chat_worker_threads=settings.chat_worker_threads,
                encoder_parallel_calls=settings.encoder_parallel_calls,
                encoder_cpu_threads=settings.encoder_cpu_threads, cpu_model=cpu_name, cpu_affinity_count=len(os.sched_getaffinity(0)),
                cgroup_cpu_max=read("/sys/fs/cgroup/cpu.max"),
                cgroup_memory_max=read("/sys/fs/cgroup/memory.max"))


class Meter:
    def __init__(self):
        self.active = 0
        self.reset()

    def reset(self):
        self.peak = self.active
        self.clients = set()
        self.incoming_by_ip = Counter()
        self.admitted = 0

    def snapshot(self):
        return dict(resources=server_resources(), incoming_by_ip=dict(self.incoming_by_ip), peak=self.peak, active=self.active, admitted=self.admitted,
                    client_ips=sorted(self.clients), limit=settings.max_concurrent_requests,
                    rate_per_minute=settings.rate_limit_per_minute, version=settings.app_version)


class CountAdmitted:
    def __init__(self, app, meter):
        self.app = app
        self.meter = meter

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"] != "/api/v1/chat"):
            return await self.app(scope, receive, send)
        meter = self.meter
        meter.active += 1
        meter.admitted += 1
        meter.peak = max(meter.peak, meter.active)
        meter.clients.add(scope["client"][0])
        try:
            await self.app(scope, receive, send)
        finally:
            meter.active -= 1


class CountIncoming:
    def __init__(self, app, meter):
        self.app = app
        self.meter = meter

    async def __call__(self, scope, receive, send):
        if (scope["type"] == "http" and scope["method"] == "POST"
                and scope["path"] == "/api/v1/chat"):
            self.meter.incoming_by_ip[scope["client"][0]] += 1
        await self.app(scope, receive, send)


meter = Meter()
# Count actual TCP peers before rate/concurrency rejection, including HTTP 503.
app.add_middleware(CountIncoming, meter=meter)
# The probe is inside RequestLimitsMiddleware. Rejected requests do not enter it.
app.user_middleware.append(Middleware(CountAdmitted, meter=meter))


@app.get("/_bench/stats", include_in_schema=False)
async def stats():
    return meter.snapshot()


@app.post("/_bench/reset", include_in_schema=False)
async def reset():
    meter.reset()
    return meter.snapshot()
