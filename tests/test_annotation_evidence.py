from app.datasets.auto_annotation.evidence import (
    verify_quotes,
)


def test_valid_evidence() -> None:
    assert verify_quotes(
        ["air_temperature"],
        "Scientific variables: air_temperature",
    )


def test_hallucinated_evidence() -> None:
    assert not verify_quotes(
        ["relative_humidity"],
        "Scientific variables: air_temperature",
    )


def test_empty_evidence() -> None:
    assert not verify_quotes(
        [],
        "Scientific variables: air_temperature",
    )


def test_empty_quote() -> None:
    assert not verify_quotes(
        [""],
        "Scientific variables: air_temperature",
    )
