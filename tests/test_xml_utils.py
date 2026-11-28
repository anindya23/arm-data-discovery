import pytest

from app.core.xml_utils import (
    safe_xml_root,
    to_text,
    xpath_elements,
    xpath_texts,
)

XML_CONTENT = b"""
<dataset>
    <temperature>25</temperature>
    <humidity>60</humidity>
</dataset>
"""


def test_safe_xml_root():
    root = safe_xml_root(XML_CONTENT)

    assert root.tag == "dataset"


def test_to_text_string():
    assert to_text("temperature") == "temperature"


def test_to_text_bytes():
    assert to_text(b"temperature") == "temperature"


def test_xpath_elements():
    root = safe_xml_root(XML_CONTENT)

    elements = xpath_elements(
        root,
        "//temperature",
    )

    assert len(elements) == 1

    assert elements[0].tag == "temperature"

    assert elements[0].text == "25"


def test_xpath_texts():
    root = safe_xml_root(XML_CONTENT)

    texts = xpath_texts(
        root,
        "//temperature/text()",
    )

    assert texts == ["25"]


def test_xpath_elements_reject_scalar():
    root = safe_xml_root(XML_CONTENT)

    with pytest.raises(TypeError):
        xpath_elements(
            root,
            "count(//temperature)",
        )


def test_xpath_elements_reject_text():
    root = safe_xml_root(XML_CONTENT)

    with pytest.raises(TypeError):
        xpath_elements(
            root,
            "//temperature/text()",
        )


def test_xpath_texts_reject_elements():
    root = safe_xml_root(XML_CONTENT)

    with pytest.raises(TypeError):
        xpath_texts(
            root,
            "//temperature",
        )


def test_xpath_texts_reject_boolean():
    root = safe_xml_root(XML_CONTENT)

    with pytest.raises(TypeError):
        xpath_texts(
            root,
            "boolean(//temperature)",
        )


def test_reject_doctype():
    content = b"""
    <!DOCTYPE dataset [
        <!ENTITY external SYSTEM "file:///etc/passwd">
    ]>
    <dataset>&external;</dataset>
    """

    with pytest.raises(ValueError):
        safe_xml_root(content)
