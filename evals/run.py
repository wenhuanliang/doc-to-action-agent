"""Field-level accuracy of the PDF extraction against the labelled samples.

python evals/run.py                  # all samples
python evals/run.py clean_digital    # selected samples
"""

import sys
import time
from pathlib import Path

from doc_to_action.config import get_settings
from doc_to_action.extract.llm import extract_quote
from doc_to_action.schemas import LineItem, Quote

SAMPLES_DIR = Path(__file__).parent / "samples"
OUTPUT_DIR = Path("data/extractions")
HEADER_FIELDS = ("supplier", "document_number", "document_date", "net_total")
LINE_FIELDS = ("position", "quantity", "unit", "unit_price", "total_price")


def compare(expected: Quote, actual: Quote) -> tuple[int, int, list[str]]:
    """Return (correct fields, all fields, differences). Lines are matched by position number.

    A missing line counts as all of its fields wrong. Extra lines are listed as differences
    but do not change the score.
    """
    differences = []
    correct = total = 0

    def check(name: str, want: object, got: object) -> None:
        nonlocal correct, total
        total += 1
        if want == got:
            correct += 1
        else:
            differences.append(f"{name}: expected {want}, got {got}")

    for field in HEADER_FIELDS:
        check(field, getattr(expected, field), getattr(actual, field))
    remaining: dict[str, LineItem] = {}
    for line in actual.line_items:
        if line.position in remaining:
            differences.append(f"{line.position}: duplicate line")
        remaining.setdefault(line.position, line)
    for line in expected.line_items:
        found = remaining.pop(line.position, None)
        if found is None:
            total += len(LINE_FIELDS)
            differences.append(f"{line.position}: line missing")
            continue
        for field in LINE_FIELDS:
            check(f"{line.position}.{field}", getattr(line, field), getattr(found, field))
    differences += [f"{position}: unexpected line" for position in remaining]
    return correct, total, differences


def main() -> None:
    names = sys.argv[1:] or sorted(p.stem for p in SAMPLES_DIR.glob("*.json"))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"model: {get_settings().vision_model}", flush=True)
    for name in names:
        expected = Quote.model_validate_json((SAMPLES_DIR / f"{name}.json").read_text("utf-8"))
        start = time.perf_counter()
        try:
            result = extract_quote(SAMPLES_DIR / f"{name}.pdf")
        except Exception as error:  # one failing document must not stop the evaluation
            seconds = time.perf_counter() - start
            print(f"\n{name}: FAILED after {seconds:.0f} s: {error!r}", flush=True)
            continue
        seconds = time.perf_counter() - start
        (OUTPUT_DIR / f"{name}.json").write_text(
            result.quote.model_dump_json(indent=2), encoding="utf-8"
        )
        correct, total, differences = compare(expected, result.quote)
        print(
            f"\n{name}: {correct}/{total} fields correct ({correct / total:.1%}), {seconds:.0f} s, "
            f"confidence {result.confidence}, {result.retries} retries",
            flush=True,
        )
        for difference in differences:
            print(f"  - {difference}", flush=True)


if __name__ == "__main__":
    main()
