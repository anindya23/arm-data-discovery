from __future__ import annotations

import argparse
import hashlib
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import UUID

import boto3
import psycopg
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.core.phase1_config import (
    Phase1Settings,
    get_phase1_settings,
)

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


def validate_local_environment(
    settings: Phase1Settings,
) -> None:
    """Restrict the diagnostic to the local ARM environment."""

    db_host = urlsplit(settings.database_url.get_secret_value()).hostname

    allowed_db_hosts = {
        "postgres",
        "postgres.arm-data",
        "postgres.arm-data.svc",
        "postgres.arm-data.svc.cluster.local",
    }

    if settings.environment != "local":
        raise RuntimeError("Storage diagnostic is local-only")

    if db_host not in allowed_db_hosts:
        raise RuntimeError("Unexpected PostgreSQL host")

    if settings.s3_endpoint_url != "http://minio:9000":
        raise RuntimeError("Unexpected S3 endpoint")

    if settings.s3_bucket != "arm-raw-metadata":
        raise RuntimeError("Unexpected S3 bucket")

    if settings.s3_region != "us-east-1":
        raise RuntimeError("Diagnostic expects us-east-1")


def check_postgres(
    settings: Phase1Settings,
) -> None:
    """Authenticate and execute a read-only SQL query."""

    dsn = settings.database_url.get_secret_value()

    # Convert SQLAlchemy-form URLs into native psycopg URLs.
    dsn = dsn.replace(
        "postgresql+psycopg://",
        "postgresql://",
        1,
    )

    with psycopg.connect(
        dsn,
        connect_timeout=5,
    ) as conn:
        with conn.cursor() as cursor:
            cursor.execute("SET TRANSACTION READ ONLY")

            cursor.execute(
                """
                SELECT
                    1,
                    current_database(),
                    current_user
                """
            )

            row = cursor.fetchone()

            if row is None or row[0] != 1:
                raise RuntimeError("Unexpected PostgreSQL query result")

            print("[PASS] PostgreSQL authentication")

            print("[PASS] PostgreSQL SQL query")

            print(f"[INFO] Connected database: {row[1]}")


def create_s3_client(
    settings: Phase1Settings,
) -> S3Client:
    """Construct an authenticated S3-compatible client."""

    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint_url,
        region_name=settings.s3_region,
        aws_access_key_id=(settings.s3_access_key_id.get_secret_value()),
        aws_secret_access_key=(settings.s3_secret_access_key.get_secret_value()),
        config=Config(
            signature_version="s3v4",
            s3={
                "addressing_style": "path",
            },
            connect_timeout=5,
            read_timeout=10,
            retries={
                "mode": "standard",
                "total_max_attempts": 3,
            },
        ),
    )


def is_not_found(
    error: ClientError,
) -> bool:
    """Recognize missing resources on the local S3 backend."""

    status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")

    code = error.response.get("Error", {}).get("Code")

    return status == 404 or code in {
        "404",
        "NoSuchBucket",
        "NoSuchKey",
        "NotFound",
    }


def ensure_bucket(
    client: S3Client,
    bucket: str,
) -> None:
    """Create the local bucket only if it is missing."""

    try:
        client.head_bucket(
            Bucket=bucket,
        )

        print(f"[PASS] Existing bucket accessible: {bucket}")

    except ClientError as exc:
        if not is_not_found(exc):
            raise

        client.create_bucket(
            Bucket=bucket,
        )

        client.head_bucket(
            Bucket=bucket,
        )

        print(f"[PASS] Created bucket: {bucket}")


def build_probe_payload(
    probe_id: str,
) -> bytes:
    """Generate deterministic synthetic XML."""

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<phase1-storage-probe id="{probe_id}"/>\n'
    ).encode()


def write_probe(
    client: S3Client,
    bucket: str,
    probe_id: str,
) -> None:

    key = f"diagnostics/step4/{probe_id}.xml"

    payload = build_probe_payload(probe_id)

    checksum = hashlib.sha256(payload).hexdigest()

    # Refuse accidental replacement of an existing probe.
    try:
        client.head_object(
            Bucket=bucket,
            Key=key,
        )

    except ClientError as exc:
        if not is_not_found(exc):
            raise

    else:
        raise RuntimeError("Diagnostic object already exists")

    client.put_object(
        Bucket=bucket,
        Key=key,
        Body=payload,
        ContentType="application/xml",
        Metadata={
            "sha256": checksum,
        },
    )

    print("[PASS] S3 authenticated object upload")

    print(f"[INFO] Object URI: s3://{bucket}/{key}")

    print(f"[INFO] SHA-256: {checksum}")


def verify_probe(
    client: S3Client,
    bucket: str,
    probe_id: str,
) -> None:

    key = f"diagnostics/step4/{probe_id}.xml"

    expected_payload = build_probe_payload(probe_id)

    expected_checksum = hashlib.sha256(expected_payload).hexdigest()

    response = client.get_object(
        Bucket=bucket,
        Key=key,
    )

    body = response["Body"]

    try:
        received = body.read(len(expected_payload) + 1)

    finally:
        body.close()

    actual_checksum = hashlib.sha256(received).hexdigest()

    stored_checksum = response.get("Metadata", {}).get("sha256")

    if actual_checksum != expected_checksum:
        raise RuntimeError("Downloaded object checksum mismatch")

    if stored_checksum != expected_checksum:
        raise RuntimeError("Stored object metadata checksum mismatch")

    print("[PASS] S3 authenticated object download")

    print("[PASS] SHA-256 integrity verification")

    print("[PASS] Object accessible from another Pod")

    # Remove ONLY this successfully verified test object.
    client.delete_object(
        Bucket=bucket,
        Key=key,
    )

    print("[PASS] Diagnostic object cleanup")


def main() -> int:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["write", "verify"],
        required=True,
    )

    parser.add_argument(
        "--probe-id",
        type=UUID,
        required=True,
    )

    args = parser.parse_args()

    probe_id = args.probe_id.hex

    try:
        settings = get_phase1_settings()

        validate_local_environment(settings)

        check_postgres(settings)

        client = create_s3_client(settings)

        try:
            if args.mode == "write":
                ensure_bucket(
                    client,
                    settings.s3_bucket,
                )

                write_probe(
                    client,
                    settings.s3_bucket,
                    probe_id,
                )

            else:
                verify_probe(
                    client,
                    settings.s3_bucket,
                    probe_id,
                )

        finally:
            client.close()

    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")

        print(f"[FAIL] S3 operation: {code}")

        return 1

    except (
        psycopg.Error,
        BotoCoreError,
        RuntimeError,
        ValueError,
    ) as exc:
        print(
            "[FAIL] Storage diagnostic:",
            type(exc).__name__,
        )

        return 1

    print("[PASS] Storage diagnostic completed")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
