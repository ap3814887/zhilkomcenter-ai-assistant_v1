import logging
from contextlib import asynccontextmanager
from pathlib import Path

from anyio import CapacityLimiter
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.router import api_router
from app.core.config import settings
from app.db.init_db import init_database
from app.db.session import engine
from app.services.llm import build_llm_service
from app.api.limits import RequestLimitsMiddleware
from app.services.retriever import Retriever
from app.services.index_checks import IndexChecks
from app.services.search_cache import SearchCache
from app.services.quick_answers import missing_alias_targets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    missing = missing_alias_targets()
    if missing:
        logger.warning("В текущей базе нет %d карточек из словарей алиасов", len(missing))
    init_database()
    from app.services.nlp import NLPService
    app.state.retriever = Retriever(NLPService())
    app.state.chat_limiter = CapacityLimiter(settings.chat_worker_threads)
    app.state.search_cache = SearchCache(settings.search_cache_size)
    app.state.llm = build_llm_service()
    logger.info("Application started | llm_enabled=%s", app.state.llm.is_enabled())
    try:
        yield
    finally:
        engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        lifespan=lifespan,
        title=settings.app_title,
        version=settings.app_version,
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.state.index_checks = IndexChecks()
    app.add_middleware(RequestLimitsMiddleware)
    app.add_middleware(
        CORSMiddleware,
        # Ограничиваем список доменов через настройки, чтобы не держать CORS полностью открытым.
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    web_dir = Path(__file__).resolve().parent / "web"
    static_dir = web_dir / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    index_file = web_dir / "assistant.html"

    @app.get("/assistant", include_in_schema=False)
    def assistant_page():
        if not index_file.exists():
            return JSONResponse(
                {"detail": "Assistant UI not found. Ensure app/web/assistant.html exists."},
                status_code=404,
            )
        return FileResponse(str(index_file))

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled error: method=%s type=%s", request.method, type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})


    return app


app = create_app()
