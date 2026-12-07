from app.retrieval.bm25 import BM25Index


def make_index() -> BM25Index:
    return BM25Index(
        {
            "D1": "sensible latent heat flux",
            "D2": "temperature humidity",
            "D3": "radar precipitation",
            "D4": "lidar cloud detection",
        }
    )


def test_relevant_document() -> None:
    results = make_index().search("sensible heat flux")

    assert results[0].record_id == "D1"


def test_no_matching_terms() -> None:
    results = make_index().search("unrelatedword")

    assert results == []


def test_metadata_filter() -> None:
    results = make_index().search(
        "heat flux",
        eligible_ids={"D2", "D3"},
    )

    assert results == []


def test_empty_index() -> None:
    assert BM25Index({}).search("heat") == []


def test_top_k() -> None:
    results = make_index().search(
        "heat temperature radar lidar",
        top_k=2,
    )

    assert len(results) == 2
