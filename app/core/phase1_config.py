from functools import lru_cache
from typing import Literal, Self
from urllib.parse import parse_qs, urlsplit

from pydantic import (
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class Phase1Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PHASE1_",
        env_file=".env.phase1",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )

    # Application configuration
    environment: Literal["local", "staging", "production"] = "local"

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # PostgreSQL configuration
    database_url: SecretStr

    db_pool_size: int = Field(
        default=3,
        ge=1,
        le=20,
    )

    db_max_overflow: int = Field(
        default=2,
        ge=0,
        le=20,
    )

    db_pool_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=120,
    )

    # MinIO / S3 configuration
    s3_endpoint_url: str = "http://127.0.0.1:19000"

    s3_bucket: str = "arm-raw-metadata"

    s3_region: str = "us-east-1"

    s3_access_key_id: SecretStr

    s3_secret_access_key: SecretStr

    # HTTP ingestion configuration
    fetch_concurrency: int = Field(
        default=3,
        ge=1,
        le=16,
    )

    global_request_rate: float = Field(
        default=1.0,
        gt=0,
        le=2.0,
    )

    http_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=120.0,
    )

    http_max_response_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=1024,
        le=50 * 1024 * 1024,
    )

    # Retry configuration
    max_attempts: int = Field(
        default=4,
        ge=1,
        le=10,
    )

    retry_base_seconds: float = Field(
        default=2.0,
        gt=0,
        le=60.0,
    )

    retry_max_seconds: float = Field(
        default=60.0,
        gt=0,
        le=3600.0,
    )

    # Distributed task queue
    task_lease_seconds: int = Field(
        default=300,
        ge=60,
        le=3600,
    )

    @field_validator("database_url")
    @classmethod
    def validate_database_url(
        cls,
        value: SecretStr,
    ) -> SecretStr:

        try:
            parsed = urlsplit(value.get_secret_value())

            # Accessing port also validates its format.
            _ = parsed.port

            valid = (
                parsed.scheme
                in {
                    "postgresql",
                    "postgresql+psycopg",
                }
                and parsed.hostname is not None
                and parsed.username is not None
                and bool(parsed.path.strip("/"))
                and not parsed.fragment
            )

        except ValueError:
            valid = False

        if not valid:
            raise ValueError("A valid PostgreSQL connection URL is required")

        return value

    @field_validator("s3_endpoint_url")
    @classmethod
    def validate_s3_endpoint(
        cls,
        value: str,
    ) -> str:

        try:
            parsed = urlsplit(value)

            _ = parsed.port

            valid = (
                parsed.scheme in {"http", "https"}
                and parsed.hostname is not None
                and parsed.username is None
                and parsed.password is None
                and parsed.path in {"", "/"}
                and not parsed.query
                and not parsed.fragment
            )

        except ValueError:
            valid = False

        if not valid:
            raise ValueError("S3 endpoint must be an HTTP or HTTPS URL")

        return value.rstrip("/")

    @field_validator(
        "s3_access_key_id",
        "s3_secret_access_key",
    )
    @classmethod
    def validate_credentials(
        cls,
        value: SecretStr,
    ) -> SecretStr:

        if not value.get_secret_value().strip():
            raise ValueError("Object storage credentials cannot be empty")

        return value

    @model_validator(mode="after")
    def validate_configuration(self) -> Self:

        if self.retry_max_seconds < self.retry_base_seconds:
            raise ValueError(
                "Maximum retry delay cannot be smaller than the initial delay"
            )

        if self.task_lease_seconds < 2 * self.http_timeout_seconds:
            raise ValueError("Task lease must be at least twice the HTTP timeout")

        if self.environment == "production":
            if not self.s3_endpoint_url.startswith("https://"):
                raise ValueError("Production requires an HTTPS object storage endpoint")

            parsed = urlsplit(self.database_url.get_secret_value())

            query = parse_qs(parsed.query)

            if query.get("sslmode") != ["verify-full"]:
                raise ValueError("Production requires PostgreSQL sslmode=verify-full")

        return self


@lru_cache(maxsize=1)
def get_phase1_settings() -> Phase1Settings:
    return Phase1Settings()
