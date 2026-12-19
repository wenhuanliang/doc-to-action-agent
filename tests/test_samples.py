from pathlib import Path

import pytest

from doc_to_action.schemas import Quote, Status
from doc_to_action.validate.rules import decide

SAMPLES = Path(__file__).parents[1] / "evals" / "samples"
LABELS = sorted(SAMPLES.glob("*.json"))


def _load(path: Path) -> Quote:
    return Quote.model_validate_json(path.read_text(encoding="utf-8"))


def test_samples_exist():
    assert LABELS


@pytest.mark.parametrize("path", LABELS, ids=lambda p: p.stem)
def test_label_is_a_quote_with_a_pdf(path):
    assert _load(path).line_items
    assert path.with_suffix(".pdf").exists()


def test_only_the_wrong_line_total_is_flagged():
    clean = decide(_load(SAMPLES / "clean_digital.json"), confidence=1, threshold=0.8)
    messy = decide(_load(SAMPLES / "messy.json"), confidence=1, threshold=0.8)
    assert clean.status == Status.accepted
    assert [i.field for i in messy.issues] == ["line_items[6].total_price"]
