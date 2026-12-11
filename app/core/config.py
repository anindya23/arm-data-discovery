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

    # PostgreSQL
    database_url: str = (
        "postgresql+psycopg://arm_user:Ani?/Roy83@127.0.0.1:5433/arm_discovery"
    )

    # Retrieval catalog
    retrieval_catalog_path: Path = Path("data/processed/metadata_enriched.jsonl")

    scientific_catalog_path: Path = Path("data/processed/scientific_files.jsonl")

    # Embeddings
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"

    embedding_dimension: int = Field(
        default=384,
        gt=0,
    )

    embedding_batch_size: int = Field(
        default=8,
        gt=0,
    )

    embedding_max_length: int = Field(
        default=512,
        gt=0,
    )

    # Reranker
    reranker_model_name: str = "BAAI/bge-reranker-base"

    reranker_batch_size: int = Field(
        default=4,
        gt=0,
    )

    reranker_max_length: int = Field(
        default=512,
        gt=0,
    )

    # Execution
    model_device: str = "cpu"

    model_cpu_threads: int = Field(
        default=2,
        gt=0,
    )

    model_cache_dir: Path = Path("data/models")

    # Retrieval
    bm25_top_k: int = Field(default=20, gt=0)

    dense_top_k: int = Field(default=20, gt=0)

    rrf_k: int = Field(default=60, gt=0)

    rerank_top_k: int = Field(default=10, gt=0)

    final_top_k: int = Field(default=5, gt=0)

    enable_reranker: bool = True

    # Phase 4 Addition
    training_catalog_path: Path = Path("data/processed/metadata_enriched.jsonl")

    training_data_dir: Path = Path("data/training")

    annotation_data_dir: Path = Path("data/annotations")

    dataset_reports_dir: Path = Path("data/reports/datasets")

    training_config_path: Path = Path("configs/training_dataset.json")

    annotation_enabled: bool = True

    annotation_config_path: Path = Path("configs/auto_annotation.json")

    annotation_checkpoint_dir: Path = Path("data/annotations/checkpoints")

    llm_base_url: str = "http://127.0.0.1:8080/v1"

    llm_model: str = "qwen2.5-3b-instruct"

    llm_timeout_seconds: int = 900

    annotation_mlflow_uri: str = "sqlite:///data/annotations/mlflow.db"

    annotation_experiment: str = "arm-scientific-annotation"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
