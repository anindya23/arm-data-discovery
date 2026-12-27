import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.phase1_config import Phase1Settings


@pytest.fixture(autouse=True)
def configure_test_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    # Isolate tests from real Phase 1 environment variables.
    for key in list(os.environ):
        if key.upper().startswith("PHASE1_"):
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv(
        "PHASE1_DATABASE_URL",
        "postgresql://arm:test-password@localhost:5432/arm",
    )

    monkeypatch.setenv(
        "PHASE1_S3_ACCESS_KEY_ID",
        "test-access-key",
    )

    monkeypatch.setenv(
        "PHASE1_S3_SECRET_ACCESS_KEY",
        "test-secret-key",
    )


def test_default_configuration() -> None:

    settings = Phase1Settings(_env_file=None)

    assert settings.environment == "local"
    assert settings.fetch_concurrency == 3
    assert settings.max_attempts == 4


def test_environment_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv(
        "PHASE1_FETCH_CONCURRENCY",
        "8",
    )

    settings = Phase1Settings(_env_file=None)

    assert settings.fetch_concurrency == 8


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "17", "100"],
)
def test_invalid_concurrency(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:

    monkeypatch.setenv(
        "PHASE1_FETCH_CONCURRENCY",
        value,
    )

    with pytest.raises(ValidationError):
        Phase1Settings(_env_file=None)


def test_invalid_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv(
        "PHASE1_DATABASE_URL",
        "not-a-database-url",
    )

    with pytest.raises(ValidationError):
        Phase1Settings(_env_file=None)


def test_missing_database_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.delenv("PHASE1_DATABASE_URL")

    with pytest.raises(ValidationError):
        Phase1Settings(_env_file=None)


def test_secret_representation() -> None:

    settings = Phase1Settings(_env_file=None)

    assert "test-password" not in repr(settings.database_url)

    assert "test-secret-key" not in repr(settings.s3_secret_access_key)


def test_invalid_retry_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv(
        "PHASE1_RETRY_BASE_SECONDS",
        "10",
    )

    monkeypatch.setenv(
        "PHASE1_RETRY_MAX_SECONDS",
        "5",
    )

    with pytest.raises(ValidationError):
        Phase1Settings(_env_file=None)


def test_invalid_task_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv(
        "PHASE1_HTTP_TIMEOUT_SECONDS",
        "60",
    )

    monkeypatch.setenv(
        "PHASE1_TASK_LEASE_SECONDS",
        "60",
    )

    with pytest.raises(ValidationError):
        Phase1Settings(_env_file=None)


def test_production_requires_https(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv(
        "PHASE1_ENVIRONMENT",
        "production",
    )

    monkeypatch.setenv(
        "PHASE1_S3_ENDPOINT_URL",
        "http://minio:9000",
    )

    with pytest.raises(ValidationError):
        Phase1Settings(_env_file=None)


def test_valid_production_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv(
        "PHASE1_ENVIRONMENT",
        "production",
    )

    monkeypatch.setenv(
        "PHASE1_DATABASE_URL",
        "postgresql://arm:test-password@db.example.com/arm?sslmode=verify-full",
    )

    monkeypatch.setenv(
        "PHASE1_S3_ENDPOINT_URL",
        "https://storage.example.com",
    )

    settings = Phase1Settings(_env_file=None)

    assert settings.environment == "production"


def test_dotenv_loading(tmp_path: Path) -> None:

    env_file = tmp_path / ".env.test"

    env_file.write_text(
        "PHASE1_FETCH_CONCURRENCY=7\n",
        encoding="utf-8",
    )

    settings = Phase1Settings(
        _env_file=env_file,
    )

    assert settings.fetch_concurrency == 7
