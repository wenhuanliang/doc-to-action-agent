# Evaluation

Put labelled samples in `samples/` as pairs: `xyz.pdf` + `xyz.json` (the expected `Quote`).
`python evals/run.py` reports field-level accuracy per document and overall.

## Samples

`make_samples.py` generates synthetic German quotes with fictional companies and prices
(`pip install -e ".[evals]"`, then `python evals/make_samples.py`):

| Sample | What it tests |
|---|---|
| `clean_digital` | One page, text layer, clear table |
| `scanned` | Image only, slightly rotated, blurred and noisy |
| `messy` | Two pages, unusual column order, section rows, one wrong line total (`02.02.0010`) |

The JSON holds the values as printed, including the wrong total.
