
from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health", summary="Проверка сервиса")
def health():
    return {"status": "ok"}
