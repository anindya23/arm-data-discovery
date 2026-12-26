import hashlib
import os

import boto3


class RawObjectStore:

    def __init__(self) -> None:
        self.bucket = os.environ["S3_BUCKET"]

        self.client = boto3.client(
            "s3",
            endpoint_url=os.environ["S3_ENDPOINT_URL"],
            region_name="us-east-1",
        )

    def put(
        self,
        payload: bytes,
        content_type: str,
    ) -> tuple[str, str]:

        digest = hashlib.sha256(payload).hexdigest()

        key = (
            f"raw/sha256/{digest[:2]}/{digest}"
        )

        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=payload,
            ContentType=content_type,
            Metadata={"sha256": digest},
        )

        return key, digest
