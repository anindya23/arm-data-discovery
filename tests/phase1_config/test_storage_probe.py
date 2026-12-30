from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from scripts.check_phase1_storage import (
    build_probe_payload,
    ensure_bucket,
)

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


BUCKET = "arm-raw-metadata"


@pytest.fixture
def s3_client() -> Iterator[S3Client]:

    client = boto3.client(
        "s3",
        endpoint_url="http://127.0.0.1:19000",
        region_name="us-east-1",
        aws_access_key_id="fake-access-key",
        aws_secret_access_key="fake-secret-key",
    )

    try:
        yield client

    finally:
        client.close()


def test_existing_bucket(
    s3_client: S3Client,
) -> None:

    with Stubber(s3_client) as stubber:
        stubber.add_response(
            "head_bucket",
            {},
            {"Bucket": BUCKET},
        )

        ensure_bucket(
            s3_client,
            BUCKET,
        )

        stubber.assert_no_pending_responses()


def test_create_missing_bucket(
    s3_client: S3Client,
) -> None:

    with Stubber(s3_client) as stubber:
        stubber.add_client_error(
            "head_bucket",
            service_error_code="404",
            http_status_code=404,
            expected_params={
                "Bucket": BUCKET,
            },
        )

        stubber.add_response(
            "create_bucket",
            {},
            {"Bucket": BUCKET},
        )

        stubber.add_response(
            "head_bucket",
            {},
            {"Bucket": BUCKET},
        )

        ensure_bucket(
            s3_client,
            BUCKET,
        )

        stubber.assert_no_pending_responses()


def test_forbidden_bucket(
    s3_client: S3Client,
) -> None:

    with Stubber(s3_client) as stubber:
        stubber.add_client_error(
            "head_bucket",
            service_error_code="AccessDenied",
            http_status_code=403,
            expected_params={
                "Bucket": BUCKET,
            },
        )

        with pytest.raises(ClientError):
            ensure_bucket(
                s3_client,
                BUCKET,
            )

        stubber.assert_no_pending_responses()


def test_deterministic_probe_payload() -> None:

    first = build_probe_payload("example-probe")

    second = build_probe_payload("example-probe")

    assert first == second
    assert b"example-probe" in first
