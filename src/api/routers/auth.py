"""
BASE 3 — выдача токена администратору.
В маршрутизаторе находится только логика обработки HTTP-запроса
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.core.config import Settings, get_settings
from src.api.core.security import authenticate_admin, create_access_token
from src.api.schemas.auth import Credentials, Token

router = APIRouter(tags=["Авторизация"]) # отдельный маршрутизатор для авторизации

@router.post(
    "/auth/token",
    response_model=Token,
    responses={
        401: {"description": "Неверные учётные данные"},
        503: {"description": "Авторизация не настроена"},
    },
    summary="Получить JWT администратора",
)
def issue_token(
    credentials: Credentials,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Token:
    if not authenticate_admin(credentials.username, credentials.password.get_secret_value(), settings):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED,"Неверные учётные данные",headers={"WWW-Authenticate": "Bearer"})
    return Token(access_token=create_access_token(settings))
