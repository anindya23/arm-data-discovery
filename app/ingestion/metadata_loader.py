import time
from urllib.parse import urljoin, urlsplit

import httpx
from lxml import etree
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def safe_xml_root(content: bytes) -> etree._Element:
    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        recover=False,
        huge_tree=False,
    )

    root = etree.fromstring(content, parser=parser)

    if root.getroottree().docinfo.doctype:
        raise ValueError("XML documents containing DTDs are not accepted")

    return root


def is_retryable(error: BaseException) -> bool:
    if isinstance(error, httpx.TransportError):
        return True

    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in {
            429,
            500,
            502,
            503,
            504,
        }

    return False


class MetadataLoader:
    def __init__(self, settings: Settings):
        self.settings = settings

        self.client = httpx.Client(
            timeout=settings.http_timeout_seconds,
            follow_redirects=False,
            headers={
                "User-Agent": ("ARM-Data-Discovery-Educational/0.1"),
                "Accept": ("application/xml, text/xml, */*"),
            },
        )

        self.last_request_at = 0.0

    @staticmethod
    def validate_url(url: str) -> None:
        parsed = urlsplit(url)

        host = parsed.hostname or ""

        allowed_host = host == "arm.gov" or host.endswith(".arm.gov")

        if (
            parsed.scheme != "https"
            or not allowed_host
            or parsed.username
            or parsed.password
            or parsed.port not in (None, 443)
        ):
            raise ValueError(f"Unsupported metadata URL: {url}")

    def throttle(self) -> None:
        elapsed = time.monotonic() - self.last_request_at

        remaining = self.settings.http_request_delay_seconds - elapsed

        if remaining > 0:
            time.sleep(remaining)

        self.last_request_at = time.monotonic()

    def _request(self, url: str) -> bytes:
        current_url = url

        for _ in range(6):
            self.validate_url(current_url)
            self.throttle()

            with self.client.stream(
                "GET",
                current_url,
            ) as response:
                if response.is_redirect:
                    location = response.headers.get("location")

                    if not location:
                        raise ValueError("Redirect has no location")

                    current_url = urljoin(
                        current_url,
                        location,
                    )
                    continue

                response.raise_for_status()

                data = bytearray()

                for chunk in response.iter_bytes():
                    data.extend(chunk)

                    if len(data) > self.settings.http_max_response_bytes:
                        raise ValueError("Metadata response exceeds size limit")

                return bytes(data)

        raise ValueError("Too many redirects")

    def fetch(self, url: str) -> bytes:
        retryer = Retrying(
            stop=stop_after_attempt(self.settings.http_max_retries),
            wait=wait_exponential(
                multiplier=1,
                min=1,
                max=30,
            ),
            retry=retry_if_exception(is_retryable),
            reraise=True,
        )

        return retryer(self._request, url)

    def discover_urls(self) -> list[str]:
        sitemap_url = str(self.settings.arm_sitemap_url)

        sitemap_content = self.fetch(sitemap_url)

        root = safe_xml_root(sitemap_content)

        root_name = etree.QName(root).localname

        if root_name != "urlset":
            raise ValueError(f"Unsupported sitemap type: {root_name}")

        locations = root.xpath("./*[local-name()='url']/*[local-name()='loc']/text()")

        urls: list[str] = []

        for location in locations:
            candidate = str(location).strip()
            path = urlsplit(candidate).path

            if path.endswith(".xml"):
                xml_url = candidate

            elif "/metadata/guc/html/" in path and path.endswith(".html"):
                filename = path.rsplit("/", 1)[-1]
                xml_filename = filename[:-5] + ".xml"

                xml_url = urljoin(
                    str(self.settings.arm_xml_base_url),
                    xml_filename,
                )

            else:
                continue

            try:
                self.validate_url(xml_url)
            except ValueError:
                logger.warning(
                    "Skipping unsupported URL: %s",
                    xml_url,
                )
                continue

            urls.append(xml_url)

        urls = list(dict.fromkeys(urls))

        logger.info(
            "Discovered %d unique metadata URLs",
            len(urls),
        )

        if not urls:
            raise ValueError("Sitemap did not contain usable metadata URLs")

        return urls

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "MetadataLoader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
