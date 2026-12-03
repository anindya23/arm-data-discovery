from functools import lru_cache
from pathlib import Path

from pydantic import Field, HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ARM Scientific Data Discovery"
    app_env: str = "development"
    log_level: str = "INFO"

    arm_sitemap_url: HttpUrl = HttpUrl("https://adc.arm.gov/metadata/guc/sitemap.xml")

    arm_xml_base_url: HttpUrl = HttpUrl("https://www.archive.arm.gov/metadata/guc/xml/")

    http_timeout_seconds: float = Field(
        default=30,
        gt=0,
    )

    http_max_retries: int = Field(
        default=3,
        ge=1,
        le=5,
    )

    http_request_delay_seconds: float = Field(
        default=1.0,
        ge=0.5,
    )

    http_max_response_bytes: int = Field(
        default=10 * 1024 * 1024,
        gt=0,
    )

    max_metadata_records: int = Field(
        default=100,
        ge=1,
        le=1000,
    )

    # Scientific data processing
    netcdf_data_dir: Path = Path("data/raw/netcdf")

    scientific_fixture_dir: Path = Path("data/fixtures/netcdf")

    scientific_manifest_path: Path = Path("configs/scientific_manifest.json")

    netcdf_engine: str = "netcdf4"

    max_netcdf_file_bytes: int = Field(
        default=268435456,
        gt=0,
    )

    max_statistics_elements: int = Field(
        default=100000,
        gt=0,
    )

    product_catalog_path: Path = Path("data/processed/metadata_deduplicated.jsonl")

    raw_metadata_dir: Path = Path("data/raw/metadata")

    processed_data_dir: Path = Path("data/processed")

    reports_dir: Path = Path("data/reports")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
