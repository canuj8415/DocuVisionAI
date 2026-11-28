import hashlib
import json

import pytest

from config.settings import CATEGORIES, DATA, FIELDS

SYN = DATA / "synthetic"


def load(split):
    p = SYN / split / "ground_truth.json"
    if not p.exists():
        pytest.fail(f"{p} missing - run scripts/generate_synthetic_docs.py")
    return json.loads(p.read_text("utf-8"))


@pytest.mark.parametrize("split", ["train", "test"])
def test_ground_truth_valid(split):
    for rec in load(split):
        assert (SYN / split / rec["file"]).is_file()
        assert set(rec["fields"]) == set(FIELDS[rec["category"]])
        for it in rec["items"]:
            assert set(it) == {"description", "quantity", "price"}


def test_splits_disjoint_and_complete():
    train, test = load("train"), load("test")
    assert not {r["file"] for r in train} & {r["file"] for r in test}
    digest = lambda split, recs: {hashlib.sha256((SYN / split / r["file"]).read_bytes()).hexdigest() for r in recs}  # noqa: E731
    h_train, h_test = digest("train", train), digest("test", test)
    assert len(h_train) == len(train) and len(h_test) == len(test)  # no duplicates within a split
    assert not h_train & h_test
    for cat in CATEGORIES:
        assert any(r["category"] == cat for r in train) and any(r["category"] == cat for r in test)


def test_edge_cases_present():
    names = {r["file"] for r in load("edge_cases")}
    for f in names:
        assert (SYN / "edge_cases" / f).exists()
    assert (SYN / "edge_cases" / "empty.png").stat().st_size == 0
