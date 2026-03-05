
from fastapi import FastAPI
from fastapi import Request
from fastapi.responses import JSONResponse, FileResponse
import traceback
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.api.router import api_router
from app.core.config import settings
from app.db.init_db import init_database
from app.db.session import SessionLocal
from app.services.ingest import ingest_kb
from app.services.nlp import NLPService
from app.services.retriever import Retriever


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_title,
        version=settings.app_version,
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    # --- Минимальный фронт (страница с чат-виджетом) ---
    # Делаем отдельную страницу /assistant и раздачу статики /static.
    web_dir = Path(__file__).resolve().parent / "web"
    static_dir = web_dir / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    index_file = web_dir / "assistant.html"

    @app.get("/assistant", include_in_schema=False)
    def assistant_page():
        if not index_file.exists():
            # Если фронта нет в образе, показываем ...
            return JSONResponse(
                {"detail": "Assistant UI not found. Ensure app/web/assistant.html exists."},
                status_code=404,
            )
        return FileResponse(str(index_file))

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception):
        """Единый обработчик непойманных ошибок.

        Чтобы в Swagger/клиенте вместо 'Internal Server Error' возвращалось понятное JSON-сообщение,
        а в логах был traceback.
        """
        tb = traceback.format_exc()
        print(tb)
        return JSONResponse(status_code=500, content={"detail": "Internal Server Error", "error": str(exc)})

    @app.on_event("startup")
    def on_startup() -> None:
        # 1) Инициализация БД (extensions + таблицы)
        init_database()

        # 2) Инициализация NLP (spaCy + Transformers)
        nlp = NLPService()

        # 3) Инжестим md в Postgres (если данных ещё нет)
        with SessionLocal() as db:
            stats = ingest_kb(db, nlp)

        # 4) Создаём ретривер и кладём в app.state
        app.state.retriever = Retriever(nlp)
        app.state.kb_stats = stats

    return app


app = create_app()
