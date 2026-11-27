import httpx
import pytest

from app.core.config import Settings
from app.ingestion.metadata_loader import MetadataLoader


def test_url_validation():
    MetadataLoader.validate_url("https://adc.arm.gov/example.xml")

    with pytest.raises(ValueError):
        MetadataLoader.validate_url("http://adc.arm.gov/example.xml")

    with pytest.raises(ValueError):
        MetadataLoader.validate_url("https://arm.gov.example.com/data.xml")

    with pytest.raises(ValueError):
        MetadataLoader.validate_url("https://example.com/data.xml")


def test_fetch_with_mock_transport():
    content = b"<MD_Metadata/>"

    def handler(request):
        return httpx.Response(
            200,
            content=content,
            request=request,
        )

    settings = Settings(
        http_max_retries=1,
    )

    with MetadataLoader(settings) as loader:
        loader.client.close()

        loader.client = httpx.Client(transport=httpx.MockTransport(handler))

        result = loader.fetch("https://adc.arm.gov/test.xml")

    assert result == content


def test_response_size_limit():
    def handler(request):
        return httpx.Response(
            200,
            content=b"x" * 100,
            request=request,
        )

    settings = Settings(
        http_max_retries=1,
        http_max_response_bytes=10,
    )

    with MetadataLoader(settings) as loader:
        loader.client.close()

        loader.client = httpx.Client(transport=httpx.MockTransport(handler))

        with pytest.raises(ValueError):
            loader.fetch("https://adc.arm.gov/test.xml")
