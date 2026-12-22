"""BASE 3 подключает проверку JWT. До этого доступ закрыт для всех токенов."""

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.api.core.config import Settings, get_settings

# ниже приведены констаты безопасности. использование _ в начале имени - означает внутренне использование
_PASSWORD_ITERATIONS = 600_000 # кол-во итераций алгоритма хеширования пароля
_PASSWORD_SALT_BYTES = 16 # размер случайности для того чтобы не получить одинаковые hash
_PASSWORD_DIGEST_BYTES = 32 # размер результата хеширования в байтах
_UNAUTHORIZED_HEADERS = {"WWW-Authenticate": "Bearer"} # заголовок ответа при ошибке аутентификации (401)

bearer = HTTPBearer(auto_error=False, bearerFormat="JWT", scheme_name="AdminJWT")


def hash_password(password: str) -> str:
    """
    Создаёт хеш пароля администратора со случайной солью
    (зачем? что бы не появилось одинаковых hash из-за одинаковых паролей. 
    А благодаря добавлению случайности одинаковые пароли получат разный hash)

    А если ты злоумышленник, то пожалуйста не взламывай админку, но мы на всякий случай
    поставим PASSWORD_ITERATIONS)))
    """
    if len(password) < 12:
        raise ValueError("Пароль администратора должен содержать не менее 12 символов")
    salt = secrets.token_bytes(_PASSWORD_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PASSWORD_ITERATIONS)
    return f"pbkdf2_sha256${_PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"

def verify_password(password: str, stored_hash: str) -> bool:
    """
    Проверяет соответствие пароля сохранённому хешу.
    (здесь не восстанавливается пароль, а идет вычисления hash)
    """
    try:
        algorithm, rounds, salt_hex, digest_hex = stored_hash.split("$")
        if algorithm != "pbkdf2_sha256" or int(rounds) != _PASSWORD_ITERATIONS:
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        if len(salt) != _PASSWORD_SALT_BYTES or len(expected) != _PASSWORD_DIGEST_BYTES:
            return False
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PASSWORD_ITERATIONS)
    return hmac.compare_digest(actual, expected)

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
    now = datetime.now(timezone.utc)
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
