"""BASE 3 — выдача токена администратору."""

from fastapi import APIRouter, HTTPException

from src.api.schemas.auth import Credentials, Token

router = APIRouter(tags=["Авторизация"])


@router.post("/auth/token")
def issue_token(credentials: Credentials) -> Token:
    raise HTTPException(503, "Выдача JWT ещё не подключена")
