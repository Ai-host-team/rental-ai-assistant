from pathlib import Path
from shutil import copyfile

import pytest
from dotenv import dotenv_values

from scripts.generate_admin_hash import init_env
from src.api.core.passwords import hash_password, verify_password

from .auth_helpers import PASSWORD


def test_init_env_creates_secrets_once(tmp_path: Path) -> None:
    copyfile(Path(__file__).resolve().parents[2] / ".env.example", tmp_path / ".env.example")
    init_env(tmp_path, hash_password(PASSWORD))
    path = tmp_path / ".env"
    settings = dotenv_values(path)
    assert len(settings["JWT_SECRET_KEY"] or "") >= 32
    assert settings["POSTGRES_PASSWORD"]
    assert settings["API_BUILD_TARGET"] == "full"
    assert verify_password(PASSWORD, settings["ADMIN_PASSWORD_HASH"] or "")
    original = path.read_text()
    assert PASSWORD not in original
    with pytest.raises(FileExistsError):
        init_env(tmp_path, "replacement")
    assert path.read_text() == original
