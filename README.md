# Liquefaction Tank Column Data: Cleaning Pipeline

A repeatable pipeline that cleans a messy engineering spreadsheet of tank support-column records, flags suspect values, and produces a quality report and a model-ready dataset.

The raw data is not included in this repository. See [`data/README.md`](data/README.md) for the expected layout.

## Problem

The source sheet had:
- title and header rows inside the data, and header text repeated partway down
- blank rows
- several spellings of the same column label (for example `MC 150 AT 300 APART`, `MC 200 AT 300APART`, `MC 400BOX`)
- a column type (BOX) that the sheet's own note says not to use
- seismic zone and wind speed filled for only a small share of rows
- values that look like unit or entry errors (for example elevation of 5,200 where other values are around 2 to 10)

## What the pipeline does

1. Reads the sheet by position, skipping the title and header rows.
2. Removes blank rows and repeated header text, and logs each removal.
3. Converts numeric fields and reports any that fail.
4. Parses column labels into a standard form and maps APART types to class letters.
5. Keeps seismic zone and wind speed as they are. It does not impute them.
6. Flags, but does not delete, elevation above 10 m and weight exactly 500 (a possible cap).
7. Removes exact duplicates on the measured fields, keeping the first copy.
8. Writes a model-ready subset that excludes BOX types, unparsed labels, flagged rows, and rows missing a numeric feature.

## Run

```bash
pip install -r requirements.txt
python3 clean_tanks.py path/to/workbook.xlsx
```

Outputs are written to `outputs/`:

| File | Contents |
|---|---|
| `cleaned_tanks_all.csv` | Every valid row, with quality flags |
| `model_ready.csv` | Rows safe for modelling |
| `rejected_rows.csv` | Removed rows and the reason for each |
| `cleaning_log.json` | Row counts after each step |
| `quality_report.md` | Tables for missingness, suspect values, tank families, and class profile |

## Baseline models

After cleaning, run:

```bash
pip install -r requirements.txt
python3 model_baseline.py
```

This compares several models with repeated cross-validation on real rows only, and shows how evaluation order changes the score. Results are written to `outputs/model_results.md`.

On the current dataset the honest accuracies are around 50 to 55%, against about 33% for always guessing the largest class. Evaluating with augmentation applied before the split gives about 70% on the same rows, which is the leakage this script demonstrates. The spread across models is within the noise of such a small dataset.

## Design choices

- **No imputation** of seismic zone or wind speed, because most rows are missing them and any fill value would mostly reflect the choice, not the data.
- **Flag, don't delete**, so a reviewer can check suspect values against the source.
- **Every removal is logged** with a reason and the source row number.
- **Model-ready subset is explicit.** The rules are in one place, so the exclusions can be questioned and changed.

## Limitations

- Small dataset. The model-ready subset is a few dozen rows across a handful of classes, so any model built on it is a baseline, not a production result.
- Several classes have too few rows to model reliably.
- Elevation and weight anomalies are flagged for review, not confirmed.
- Class letters follow a mapping from an earlier analysis and should be checked against the engineering standard before use.

## Project structure

```
clean_tanks.py        cleaning pipeline
model_baseline.py     baseline models and leaky-vs-honest evaluation
requirements.txt      dependencies
data/README.md        expected input layout (no data included)
outputs/              generated files (ignored by git)
```

## Next steps

- Add tests for the label parser and the flag rules.
- Confirm the elevation unit and the weight-500 rows with the data owner.
