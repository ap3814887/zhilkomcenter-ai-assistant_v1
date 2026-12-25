from __future__ import annotations

import argparse
import json

from app.db.init_db import init_database
from app.db.session import SessionLocal
from app.services.ingest import ingest_kb
from app.services.kb_version import index_is_current


def run_ingest(force: bool = False) -> dict:
    # Отдельная CLI-команда нужна, чтобы индексация не тормозила каждый старт API.
    init_database()
    with SessionLocal() as db:
        if not force and index_is_current(db):
            return {"skipped": True, "reason": "База знаний не изменилась"}
        db.rollback()
        from app.services.nlp import NLPService
        stats = ingest_kb(db, NLPService())
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI для служебных операций проекта")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Загрузить Markdown в PostgreSQL")
    ingest_parser.add_argument("--force", action="store_true", help="Перестроить индекс без проверки версии")

    args = parser.parse_args()

    if args.command == "ingest":
        stats = run_ingest(force=args.force)
        print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
