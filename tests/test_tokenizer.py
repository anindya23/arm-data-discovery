from app.retrieval.tokenizer import tokenize


def test_lowercase() -> None:
    assert tokenize("HEAT FLUX") == [
        "heat",
        "flux",
    ]


def test_product_identifier() -> None:
    assert tokenize("30ECOR") == ["30ecor"]


def test_scientific_variable() -> None:
    tokens = tokenize("sensible_heat_flux")

    assert "sensible_heat_flux" in tokens
    assert "sensible" in tokens
    assert "heat" in tokens
    assert "flux" in tokens


def test_empty_text() -> None:
    assert tokenize("") == []


def test_datastream_identifier() -> None:
    tokens = tokenize("nsa30ecorE10.b1")

    assert "nsa30ecore10.b1" in tokens
    assert "b1" in tokens
