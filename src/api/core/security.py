"""BASE 3 подключает проверку JWT. До этого доступ закрыт для всех токенов."""

from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer = HTTPBearer(auto_error=False, bearerFormat="JWT")


def require_admin(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> None:
    if credentials is None:
        raise HTTPException(401, "Требуется Bearer-токен", headers={"WWW-Authenticate": "Bearer"})
    raise HTTPException(503, "Проверка JWT ещё не подключена")
