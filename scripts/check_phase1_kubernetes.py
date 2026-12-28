import socket
from urllib.parse import urlsplit

from pydantic import ValidationError

from app.core.phase1_config import get_phase1_settings


def check_tcp_connection(
    service_name: str,
    host: str,
    port: int,
) -> bool:
    """Verify DNS resolution and TCP connectivity."""

    try:
        addresses = socket.getaddrinfo(
            host,
            port,
            type=socket.SOCK_STREAM,
        )

        if not addresses:
            print(f"[FAIL] {service_name}: DNS returned no addresses")
            return False

        print(f"[PASS] {service_name}: DNS resolution")

        with socket.create_connection(
            (host, port),
            timeout=5,
        ):
            print(f"[PASS] {service_name}: TCP connection to {host}:{port}")

        return True

    except OSError as exc:
        print(f"[FAIL] {service_name}: {type(exc).__name__}")

        return False


def main() -> int:

    print("Starting Phase 1 Kubernetes infrastructure check")

    try:
        settings = get_phase1_settings()

    except ValidationError:
        print("[FAIL] Pydantic configuration validation")

        return 1

    print("[PASS] Pydantic configuration validation")

    print(f"[INFO] Environment: {settings.environment}")

    print(f"[INFO] Fetch concurrency: {settings.fetch_concurrency}")

    if settings.environment != "local":
        print("[FAIL] This diagnostic is restricted to the local Kubernetes cluster")

        return 1

    database_url = urlsplit(settings.database_url.get_secret_value())

    minio_url = urlsplit(settings.s3_endpoint_url)

    db_host = database_url.hostname

    db_port = database_url.port or 5432

    minio_host = minio_url.hostname

    minio_port = minio_url.port or 80

    allowed_postgres_hosts = {
        "postgres",
        "postgres.arm-data",
        "postgres.arm-data.svc",
        "postgres.arm-data.svc.cluster.local",
    }

    allowed_minio_hosts = {
        "minio",
        "minio.arm-data",
        "minio.arm-data.svc",
        "minio.arm-data.svc.cluster.local",
    }

    if db_host is None or db_host not in allowed_postgres_hosts or db_port != 5432:
        print("[FAIL] Incorrect PostgreSQL Kubernetes Service address")

        return 1

    if (
        minio_host is None
        or minio_host not in allowed_minio_hosts
        or minio_port != 9000
    ):
        print("[FAIL] Incorrect MinIO Kubernetes Service address")

        return 1

    postgres_ok = check_tcp_connection(
        "PostgreSQL",
        db_host,
        db_port,
    )

    minio_ok = check_tcp_connection(
        "MinIO",
        minio_host,
        minio_port,
    )

    if postgres_ok and minio_ok:
        print("[PASS] All infrastructure connectivity checks")

        print("[INFO] Authentication and storage operations have not yet been tested")

        return 0

    print("[FAIL] Infrastructure connectivity check failed")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
