"""Проверка пароля администратора, выдача и проверка JWT."""

import hmac
import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.api.core.config import Settings, get_settings
from src.api.core.passwords import hash_password, verify_password

__all__ = ["authenticate_admin", "create_access_token", "hash_password", "require_admin", "verify_password"]

_UNAUTHORIZED_HEADERS = {"WWW-Authenticate": "Bearer"} # заголовок ответа при ошибке аутентификации (401)

bearer = HTTPBearer(auto_error=False, bearerFormat="JWT", scheme_name="AdminJWT")


def _get_key(settings: Settings) -> str:
    '''
    Получает секретный ключ и проверяет настройки авторизации

    '''
    secret = settings.jwt_secret_key
    if secret is None or len(secret.get_secret_value()) < 32:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "JWT не настроен")
    if settings.admin_password_hash is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Администратор не настроен")
    return secret.get_secret_value()

def authenticate_admin(username: str, password: str, settings: Settings) -> bool:
    """
    Проверяет логин и пароль администратора
    """
    _get_key(settings)
    assert settings.admin_password_hash is not None
    username_ok = hmac.compare_digest(username.encode("utf-8"), settings.admin_username.encode("utf-8"))
    password_ok = verify_password(password, settings.admin_password_hash.get_secret_value())
    return username_ok and password_ok

def create_access_token(settings: Settings, *, subject: str | None = None) -> str:
    """
    Создаёт JWT с ограниченным сроком действия
    """
    key = _get_key(settings)
    now = datetime.now(UTC)
    claims = {
        "sub": subject if subject is not None else settings.admin_username,
        "role": "admin",
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "nbf": now,
        "exp": now + timedelta(minutes=settings.jwt_expire_minutes),
        "jti": secrets.token_hex(16),
    }
    return jwt.encode(claims, key, algorithm="HS256")




def require_admin(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],settings: Annotated[Settings, Depends(get_settings)]) -> None:
    """
    Проверяет JWT и наличие административных прав
    """
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED,"Требуется Bearer-токен",headers=_UNAUTHORIZED_HEADERS)
    key = _get_key(settings)
    try:
        claims = jwt.decode(
            credentials.credentials,
            key,
            algorithms=["HS256"],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={"require": ["sub", "role", "exp", "iat", "nbf", "iss", "aud"]},
        )
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED,"Недействительный или просроченный токен",headers=_UNAUTHORIZED_HEADERS) from exc
    if claims.get("sub") != settings.admin_username:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED,"Недействительный пользователь",headers=_UNAUTHORIZED_HEADERS)
    if claims.get("role") != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Недостаточно прав")
