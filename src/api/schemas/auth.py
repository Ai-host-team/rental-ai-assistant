"""Pydantic-схемы запросов и ответов для авторизации."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Credentials(BaseModel):
    """
    Учётные данные администратора для получения JWT
    (исользование BaseModel предоставляет возможность валедировать 
    передаваемые значения и проверять их типы, нежеди если сосздавать 
    обычный класс который этого сделать не сможет без дополнительных проверок)
    """
    model_config = ConfigDict(extra="forbid") # запрещаем передачу полей, не предусмотренных схемой

    username: str = Field(min_length=1, max_length=64) # имя с условием длины
    password: SecretStr = Field(min_length=1, max_length=256) #пароль с защитой от вывода его в логах


class Token(BaseModel):
    """
    Ответ сервера после успешной авторизации
    (если администратор успешно прошёл проверку логина и пароля, сервер должен вернуть ему JWT-токен)
    """
    access_token: str
    token_type: Literal["bearer"] = "bearer"
