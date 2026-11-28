from typing import Protocol, cast

from lxml import etree


class DocumentInfo(Protocol):
    @property
    def doctype(self) -> str: ...


def safe_xml_root(content: bytes) -> etree._Element:
    """Parse XML with security restrictions."""

    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        recover=False,
        huge_tree=False,
    )

    root = etree.fromstring(
        content,
        parser=parser,
    )

    docinfo = cast(
        DocumentInfo,
        root.getroottree().docinfo,
    )

    if docinfo.doctype:
        raise ValueError("XML documents containing DTDs are not accepted")

    return root


def to_text(value: str | bytes) -> str:
    """Convert XML text values into Python strings."""

    if isinstance(value, bytes):
        return value.decode("utf-8")

    return value


def xpath_elements(
    element: etree._Element,
    expression: str,
) -> list[etree._Element]:
    """Execute an XPath expression returning XML elements."""

    result = element.xpath(expression)

    if not isinstance(result, list):
        raise TypeError(f"Expected an XPath node list: {expression}")

    elements: list[etree._Element] = []

    for node in result:
        if not isinstance(node, etree._Element):
            raise TypeError(f"Expected an XML element: {expression}")

        elements.append(node)

    return elements


def xpath_texts(
    element: etree._Element,
    expression: str,
) -> list[str]:
    """Execute an XPath expression returning text values."""

    result = element.xpath(expression)

    if not isinstance(result, list):
        raise TypeError(f"Expected an XPath text list: {expression}")

    texts: list[str] = []

    for node in result:
        if isinstance(node, (str, bytes)):
            texts.append(to_text(node))
        else:
            raise TypeError(f"Expected an XML text value: {expression}")

    return texts
