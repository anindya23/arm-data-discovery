import json

from app.core.phase1_config import get_phase1_settings


def main() -> None:

    settings = get_phase1_settings()

    result = {
        "environment": settings.environment,
        "log_level": settings.log_level,
        "database_configured": True,
        "db_pool_size": settings.db_pool_size,
        "db_max_overflow": settings.db_max_overflow,
        "s3_endpoint": settings.s3_endpoint_url,
        "s3_bucket": settings.s3_bucket,
        "fetch_concurrency": settings.fetch_concurrency,
        "global_request_rate": settings.global_request_rate,
        "http_timeout_seconds": settings.http_timeout_seconds,
        "max_attempts": settings.max_attempts,
        "task_lease_seconds": settings.task_lease_seconds,
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
