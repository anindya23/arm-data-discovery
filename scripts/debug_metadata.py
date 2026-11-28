import argparse
from collections import Counter
from pathlib import Path

from lxml import etree

from app.core.config import get_settings
from app.core.xml_utils import (
    safe_xml_root,
    to_text,
    xpath_elements,
)
from app.ingestion.storage import load_jsonl


def local_name(element: etree._Element) -> str:
    return etree.QName(element).localname


def print_element_tree(
    element: etree._Element,
    depth: int = 0,
    max_depth: int = 5,
) -> None:
    if depth > max_depth:
        return

    indent = "  " * depth

    print(f"{indent}{local_name(element)}")

    for child in element:
        if isinstance(child.tag, str):
            print_element_tree(
                child,
                depth + 1,
                max_depth,
            )


def inspect_xml(path: Path) -> None:
    root = safe_xml_root(path.read_bytes())

    print("\n=== XML FILE ===")
    print(path)

    print("\n=== ROOT ELEMENT ===")
    print(root.tag)

    print("\n=== NAMESPACES ===")

    for prefix, namespace in root.nsmap.items():
        print(f"{prefix}: {namespace}")

    print("\n=== XML STRUCTURE ===")

    print_element_tree(root)

    print("\n=== ELEMENT FREQUENCY ===")

    counts = Counter(
        local_name(element) for element in root.iter() if isinstance(element.tag, str)
    )

    for name, count in counts.most_common(40):
        print(f"{name}: {count}")

    print("\n=== POTENTIAL DESCRIPTION FIELDS ===")

    candidates = [
        "abstract",
        "description",
        "purpose",
        "supplementalInformation",
        "summary",
        "longName",
    ]

    for name in candidates:
        elements = xpath_elements(
            root,
            f".//*[local-name()='{name}']",
        )

        print(f"\n{name}: {len(elements)}")

        for element in elements[:3]:
            value = " ".join(to_text(text) for text in element.itertext())

            value = " ".join(value.split())

            print(value[:1000])

    print("\n=== SPATIAL AND TEMPORAL ELEMENTS ===")

    candidates = [
        "extent",
        "geographicElement",
        "geographicIdentifier",
        "EX_GeographicDescription",
        "EX_GeographicBoundingBox",
        "temporalElement",
        "EX_TemporalExtent",
        "TimePeriod",
        "TimeInstant",
        "beginPosition",
        "endPosition",
    ]

    for name in candidates:
        print(f"{name}: {counts.get(name, 0)}")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--product",
        default="30ecor",
    )

    args = parser.parse_args()

    settings = get_settings()

    records = load_jsonl(settings.processed_data_dir / "metadata.jsonl")

    matches = [record for record in records if record.source_identifier == args.product]

    if not matches:
        raise RuntimeError(f"Product not found: {args.product}")

    print(f"Matching records: {len(matches)}")

    inspected: set[Path] = set()

    for record in matches:
        path = Path(record.provenance.raw_file)

        print("\nSource URL:", record.provenance.source_url)
        print("SHA-256:", record.provenance.content_sha256)

        if path in inspected:
            print("Identical raw file already inspected.")
            continue

        inspect_xml(path)

        inspected.add(path)


if __name__ == "__main__":
    main()
