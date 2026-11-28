import re

from lxml import etree

from app.core.xml_utils import (
    safe_xml_root,
    to_text,
    xpath_elements,
)


def clean_text(value: str) -> str:
    return " ".join(value.split())


def element_text(element: etree._Element) -> str:
    return clean_text(" ".join(to_text(value) for value in element.itertext()))


def extract_values(
    element: etree._Element,
    xpath: str,
) -> list[str]:

    values: list[str] = []

    result = element.xpath(xpath)

    if not isinstance(result, list):
        raise TypeError(f"Expected an XPath node list: {xpath}")

    for node in result:
        if isinstance(node, etree._Element):
            value = element_text(node)

        elif isinstance(node, (str, bytes)):
            value = clean_text(to_text(node))

        else:
            raise TypeError(f"Unsupported XPath result: {type(node)}")

        if value:
            values.append(value)

    return list(dict.fromkeys(values))


def first_value(
    element: etree._Element,
    xpath: str,
) -> str | None:

    values = extract_values(element, xpath)

    return values[0] if values else None


class MetadataParser:
    VERSION = "1.0.0"

    def parse(self, content: bytes) -> dict:

        root = safe_xml_root(content)

        root_name = etree.QName(root).localname

        if root_name not in {
            "MD_Metadata",
            "MI_Metadata",
        }:
            raise ValueError(f"Unsupported metadata root: {root_name}")

        identification = xpath_elements(
            root,
            "./*[local-name()='identificationInfo']/*",
        )

        if not identification:
            raise ValueError("Record has no identification information")

        info = identification[0]

        title = first_value(
            info,
            "./*[local-name()='citation']//*[local-name()='title']",
        )

        if not title:
            raise ValueError("Metadata record has no dataset title")

        description = first_value(
            info,
            "./*[local-name()='abstract']",
        )

        source_identifier = first_value(
            root,
            "./*[local-name()='fileIdentifier']",
        )

        if not source_identifier:
            source_identifier = first_value(
                root,
                "./*[local-name()='metadataIdentifier']//*[local-name()='code']",
            )

        keywords = extract_values(
            info,
            ".//*[local-name()='descriptiveKeywords']//*[local-name()='keyword']",
        )

        access_urls = extract_values(
            info,
            ".//*[local-name()='CI_OnlineResource']/*[local-name()='linkage']",
        )

        access_urls.extend(
            extract_values(
                root,
                "./*[local-name()='distributionInfo']"
                "//*[local-name()='CI_OnlineResource']"
                "/*[local-name()='linkage']",
            )
        )

        access_urls = list(dict.fromkeys(access_urls))

        formats = extract_values(
            root,
            "./*[local-name()='distributionInfo']"
            "//*[local-name()='MD_Format']"
            "/*[local-name()='name']",
        )

        temporal_extents: list[dict[str, str | None]] = []

        for extent in xpath_elements(
            info,
            ".//*[local-name()='TimePeriod']",
        ):
            start = first_value(
                extent,
                ".//*[local-name()='beginPosition']",
            )

            end = first_value(
                extent,
                ".//*[local-name()='endPosition']",
            )

            if start or end:
                temporal_extents.append(
                    {
                        "start": start,
                        "end": end,
                    }
                )

        warnings: list[str] = []

        geographic_extents: list[dict[str, float]] = []

        for bbox in xpath_elements(
            info,
            ".//*[local-name()='EX_GeographicBoundingBox']",
        ):
            result: dict[str, float] = {}

            fields = {
                "west": "westBoundLongitude",
                "east": "eastBoundLongitude",
                "south": "southBoundLatitude",
                "north": "northBoundLatitude",
            }

            try:
                for name, tag in fields.items():
                    value = first_value(
                        bbox,
                        f"./*[local-name()='{tag}']",
                    )

                    if value is None:
                        raise ValueError("Missing geographic coordinate")

                    result[name] = float(value)

                geographic_extents.append(result)

            except ValueError:
                warnings.append("Incomplete geographic bounding box")

        citation_codes = extract_values(
            info,
            "./*[local-name()='citation']"
            "//*[local-name()='identifier']"
            "//*[local-name()='code']",
        )

        doi_candidates = citation_codes + access_urls

        doi: str | None = None

        for value in doi_candidates:
            match = re.search(
                r"10\.\d{4,9}/[^\s<>]+",
                value,
            )

            if match:
                doi = match.group(0).rstrip(".,;")
                break

        return {
            "source_identifier": source_identifier,
            "title": title,
            "description": description or "",
            "keywords": keywords,
            "formats": formats,
            "doi": doi,
            "access_urls": access_urls,
            "temporal_extents": temporal_extents,
            "geographic_extents": geographic_extents,
            "warnings": warnings,
        }
