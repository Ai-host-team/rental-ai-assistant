"""
Консольная утилита для генерации хеша пароля администратора.
Пароль вводится интерактивно и не передаётся через аргументы командной строки.
"""

from getpass import getpass

from src.api.core.security import hash_password


def main() -> None:
    password = getpass("Новый пароль администратора (не менее 12 символов): ")
    confirmation = getpass("Повторите пароль: ")
    if password != confirmation:
        raise SystemExit("Пароли не совпадают")
    try:
        result = hash_password(password)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print("\nADMIN_PASSWORD_HASH (сохраните только в локальном .env):")
    print(result)
    print("\nПароль потребуется для POST /auth/token, сам хеш — только для запуска API.")


if __name__ == "__main__":
    main()
