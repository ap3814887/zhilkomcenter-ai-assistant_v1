"""Проверка запущенного API; результаты сохраняются без искусственных метрик качества."""
import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", type=Path, default=Path("evaluation/smoke_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("test-results/smoke.json"))
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results = []
    for case in cases:
        started = time.perf_counter()
        try:
            request = Request(args.base_url.rstrip("/") + "/api/v1/chat",
                              data=json.dumps({"message": case["query"]}).encode(),
                              headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(request, timeout=60) as response:
                payload = json.load(response)
            answer = payload["answer"].lower()
            passed = (payload["match_type"] in case["match_types"]
                      and all(value.lower() in answer for value in case.get("contains", []))
                      and all(value.lower() not in answer for value in case.get("excludes", [])))
            results.append({"query": case["query"], "passed": passed, "response": payload,
                            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2)})
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as exc:
            results.append({"query": case["query"], "passed": False, "error_type": type(exc).__name__})
    report = {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "passed": sum(item["passed"] for item in results), "total": len(results), "cases": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{report['passed']}/{report['total']} checks passed; {args.output}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
