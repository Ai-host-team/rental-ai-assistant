"""Пароли администратора. Только стандартная библиотека для настройки до сборки API."""

import hashlib
import hmac
import secrets

_PASSWORD_ITERATIONS = 600_000
_PASSWORD_SALT_BYTES = 16
_PASSWORD_DIGEST_BYTES = 32


def hash_password(password: str) -> str:
    """Создаёт хеш с индивидуальной случайной солью."""
    if len(password) < 12:
        raise ValueError("Пароль администратора должен содержать не менее 12 символов")
    salt = secrets.token_bytes(_PASSWORD_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PASSWORD_ITERATIONS)
    return f"pbkdf2_sha256${_PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Проверяет пароль по сохранённому хешу."""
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
