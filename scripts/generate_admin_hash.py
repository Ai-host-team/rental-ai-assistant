"""Интерактивная настройка администратора без пароля в истории команд."""

import argparse
import os
import secrets
from getpass import getpass
from pathlib import Path

from src.api.core.passwords import hash_password


def init_env(root: Path, password_hash: str) -> None:
    values = {
        "POSTGRES_PASSWORD": secrets.token_urlsafe(32),
        "JWT_SECRET_KEY": secrets.token_urlsafe(48),
        "ADMIN_PASSWORD_HASH": f"'{password_hash}'",
    }
    template = (root / ".env.example").read_text(encoding="utf-8")
    lines = []
    for line in template.splitlines():
        key, sep, _ = line.partition("=")
        if sep and key in values:
            line = f"{key}={values.pop(key)}"
        lines.append(line)
    if values:
        raise ValueError(f"В .env.example отсутствуют поля {', '.join(values)}")
    # O_EXCL защищает существующую конфигурацию даже при одновременном запуске.
    fd = os.open(root / ".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-env", action="store_true", help="Создать .env из .env.example")
    args = parser.parse_args()
    root = Path.cwd()
    if args.init_env and (root / ".env").exists():
        raise SystemExit("Файл .env уже существует. Настройки сохранены без изменений.")
    password = getpass("Новый пароль администратора (не менее 12 символов): ")
    if password != getpass("Повторите пароль: "):
        raise SystemExit("Пароли не совпадают")
    try:
        result = hash_password(password)
        if args.init_env:
            init_env(root, result)
            print("Создан .env. Для входа в API используйте admin и введённый пароль.")
        else:
            print("\nADMIN_PASSWORD_HASH (сохраните только в локальном .env):")
            print(result)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
