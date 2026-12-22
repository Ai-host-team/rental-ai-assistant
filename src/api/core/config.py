from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    database_url: str | None = None #переменная адреса подключения к db
    admin_username: str = Field(default="admin", min_length=1, max_length=64) #переменная имени администратора
    admin_password_hash: SecretStr | None = None #Хеш пароля администратора
    jwt_secret_key: SecretStr | None = None # секретный ключ для JWT-токенов
    jwt_expire_minutes: int = Field(default=30, ge=1, le=1440) # время жизни токена, чтобы защитить сестему от получения другим человеком админского токена
    jwt_issuer: str = "rental-ai-assistant" # кто выпустил
    jwt_audience: str = "rental-ai-assistant-api" # для кого выпустили


@lru_cache(maxsize=1) # сздесь важен этот декоратор, так как при большом кол-ве запросов важно не создавать новый объект а хратить в кеше для быстрого доступа
def get_settings() -> Settings:
    return Settings()
