"""
Cleaning pipeline for the liquefaction tank column dataset.

Input : an Excel workbook with the tank sheet (default: data/raw_tanks.xlsx, or pass a path).
Output: outputs/cleaned_tanks_all.csv   every valid data row, with quality flags
        outputs/model_ready.csv         rows safe to use for modelling
        outputs/rejected_rows.csv       rows removed, with the reason
        outputs/cleaning_log.json       row counts after each step
        outputs/quality_report.md       tables generated from the cleaned data

Run:  python3 clean_tanks.py [path/to/workbook.xlsx]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "raw_tanks.xlsx"
OUT = HERE / "outputs"
SHEET = "Sheet1"

# Column-size mapping taken from the EDA notebook: (MC value, APART value) -> class letter.
# Class letters only apply to APART columns; BOX columns have no letter.
CLASS_MAP = {
    (125, 0): "A", (150, 0): "B", (150, 300): "C", (150, 350): "D",
    (200, 350): "E", (200, 300): "F", (200, 400): "G", (200, 450): "H",
    (250, 350): "I", (250, 400): "J", (350, 0): "K", (400, 0): "L",
    (400, 400): "M", (250, 300): "N", (100, 0): "O",
}
ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}
ELEV_MAX_PLAUSIBLE_M = 10.0      # values above this are treated as a unit or entry error
WEIGHT_CAP_SUSPECT = 500.0        # the maximum weight appears exactly 500 in several rows

log = {}


def load_raw() -> pd.DataFrame:
    raw = pd.read_excel(RAW, sheet_name=SHEET, header=None)
    df = raw.iloc[2:, 1:11].copy()          # drop title/header rows and the empty first column
    df.columns = ["tank", "pcd", "weight", "elevation", "legs", "column_raw",
                  "seismic_raw", "wind_raw", "_blank", "note"]
    df = df.drop(columns=["_blank"]).reset_index(drop=True)
    df["source_row"] = df.index + 3          # Excel row number in Sheet1 (first data row is row 3)
    log["raw_rows"] = len(df)
    return df


def strip_text(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].where(df[c].isna(), df[c].astype(str).str.strip())
    return df


def main():
    OUT.mkdir(exist_ok=True)
    rejected = []

    df = load_raw()
    df = strip_text(df)

    # 1. Blank rows
    blank = df[["tank", "pcd", "weight", "elevation", "legs", "column_raw"]].isna().all(axis=1)
    for _, r in df[blank].iterrows():
        rejected.append({**r.to_dict(), "reason": "blank row"})
    df = df[~blank]
    log["blank_rows_removed"] = int(blank.sum())

    # 2. Header text echoed inside the data (e.g. a row whose tank tag is "TANK TAG")
    header_echo = df["tank"].fillna("").str.upper().isin(["TANK TAG"]) | \
        df["pcd"].fillna("").str.contains("(mm)", regex=False) | \
        df["weight"].fillna("").str.contains("(Ton)", regex=False)
    for _, r in df[header_echo].iterrows():
        rejected.append({**r.to_dict(), "reason": "header text inside data"})
    df = df[~header_echo]
    log["header_rows_removed"] = int(header_echo.sum())

    # 3. Numeric columns: coerce, and keep the failures visible
    for c in ["pcd", "weight", "elevation", "legs"]:
        before = df[c]
        df[c] = pd.to_numeric(df[c], errors="coerce")
        failed = before.notna() & df[c].isna()
        log[f"{c}_non_numeric"] = int(failed.sum())
        for _, r in df[failed].iterrows():
            rejected.append({**r.to_dict(), "reason": f"{c} not numeric"})
        df = df[~failed]

    # 4. Column type: parse "MC 150 AT 300 APART", "MC 125 BOX", "MC 200 AT 300APART" etc.
    def parse_column(text):
        if not isinstance(text, str):
            return pd.Series({"type": "missing", "mc": np.nan, "apart": np.nan, "letter": None})
        t = re.sub(r"\s+", " ", text.upper()).strip()
        m_box = re.match(r"MC\s*(\d+)\s*BOX", t)
        if m_box:
            return pd.Series({"type": "BOX", "mc": float(m_box.group(1)), "apart": np.nan, "letter": None})
        m_apart = re.match(r"MC\s*(\d+)\s*AT\s*(\d+)\s*APART", t)
        if m_apart:
            mc, ap = int(m_apart.group(1)), int(m_apart.group(2))
            return pd.Series({"type": "APART", "mc": mc, "apart": ap,
                              "letter": CLASS_MAP.get((mc, ap))})
        return pd.Series({"type": "unparsed", "mc": np.nan, "apart": np.nan, "letter": None})

    parsed = df["column_raw"].apply(parse_column)
    df = pd.concat([df, parsed], axis=1)
    df["column_clean"] = df.apply(
        lambda r: f"MC {int(r.mc)} BOX" if r.type == "BOX" else
        (f"MC {int(r.mc)} AT {int(r.apart)} APART" if r.type == "APART" else None), axis=1)
    log["column_type_counts"] = df["type"].value_counts(dropna=False).to_dict()
    unmapped_apart = df[(df["type"] == "APART") & df["letter"].isna()]
    log["apart_without_letter"] = int(len(unmapped_apart))

    # 5. Seismic zone and wind speed: keep valid values only, never impute
    def parse_seismic(v):
        if isinstance(v, str) and v.upper() in ROMAN:
            return ROMAN[v.upper()]
        return np.nan
    df["seismic_zone"] = df["seismic_raw"].apply(parse_seismic)
    df["wind_speed"] = pd.to_numeric(df["wind_raw"], errors="coerce")
    df.loc[~df["wind_speed"].between(20, 80), "wind_speed"] = np.nan
    log["seismic_present"] = int(df["seismic_zone"].notna().sum())
    log["wind_present"] = int(df["wind_speed"].notna().sum())
    log["seismic_invalid_text"] = int(
        (df["seismic_raw"].notna() & df["seismic_zone"].isna()).sum())

    # 6. Quality flags
    df["flag_elevation_suspect"] = df["elevation"] > ELEV_MAX_PLAUSIBLE_M
    df["flag_weight_capped"] = df["weight"] == WEIGHT_CAP_SUSPECT
    df["flag_missing_seismic"] = df["seismic_zone"].isna()

    # 7. Duplicates on all measured fields (keep the first occurrence)
    key = ["tank", "pcd", "weight", "elevation", "legs", "column_clean"]
    dup = df.duplicated(subset=key, keep="first")
    for _, r in df[dup].iterrows():
        rejected.append({**r.to_dict(), "reason": "exact duplicate of an earlier row"})
    df = df[~dup].copy()
    log["duplicates_removed"] = int(dup.sum())

    # 8. Tank family from the tag prefix (T-12xx, T-16xx, S-13xx ...)
    df["tank_family"] = df["tank"].str.extract(r"^([A-Z])-(\d{2})", expand=True).agg("-".join, axis=1)

    df = df.reset_index(drop=True)
    log["clean_rows_all"] = len(df)

    # 9. Model-ready subset
    model_mask = (
        df[["pcd", "weight", "elevation", "legs"]].notna().all(axis=1)
        & (df["type"] == "APART")
        & df["letter"].notna()
        & ~df["flag_elevation_suspect"]
        & ~df["flag_weight_capped"]
    )
    model = df[model_mask].copy()
    log["model_ready_rows"] = len(model)
    log["model_ready_classes"] = model["letter"].value_counts().sort_index().to_dict()

    out_cols = ["source_row", "tank", "tank_family", "pcd", "weight", "elevation", "legs",
                "column_raw", "column_clean", "type", "mc", "apart", "letter",
                "seismic_zone", "wind_speed", "flag_elevation_suspect", "flag_weight_capped",
                "flag_missing_seismic", "note"]
    df[out_cols].to_csv(OUT / "cleaned_tanks_all.csv", index=False)
    model[out_cols].to_csv(OUT / "model_ready.csv", index=False)
    pd.DataFrame(rejected).to_csv(OUT / "rejected_rows.csv", index=False)

    # Model-readiness exclusions, counted per reason
    excl = {
        "BOX column (note says do not use MC125 box)": int((df["type"] == "BOX").sum()),
        "unparsed column type": int((df["type"] == "unparsed").sum()),
        "missing column type": int((df["type"] == "missing").sum()),
        "suspect elevation (> 10 m)": int(df["flag_elevation_suspect"].sum()),
        "weight exactly 500 (possible cap)": int(df["flag_weight_capped"].sum()),
    }
    log["model_exclusions_overlap_counts"] = excl

    with open(OUT / "cleaning_log.json", "w") as f:
        json.dump(log, f, indent=2, default=str)

    write_report(df, model, log, rejected)
    print(json.dumps(log, indent=2, default=str))


def write_report(df, model, log, rejected):
    lines = []
    add = lines.append
    add("# Liquefaction Tank Column Data: Quality Report\n")
    add(f"Source: sheet `{SHEET}` of the input workbook. Other sheets in the workbook are ignored.\n")
    add("## 1. Row flow\n")
    add("| Step | Rows |")
    add("|---|---|")
    add(f"| Raw data rows | {log['raw_rows']} |")
    add(f"| Blank rows removed | {log['blank_rows_removed']} |")
    add(f"| Header text inside data removed | {log['header_rows_removed']} |")
    add(f"| Non-numeric PCD / weight / elevation / legs removed | {sum(log[k] for k in ['pcd_non_numeric','weight_non_numeric','elevation_non_numeric','legs_non_numeric'])} |")
    add(f"| Exact duplicates removed | {log['duplicates_removed']} |")
    add(f"| **Clean rows (all types)** | **{log['clean_rows_all']}** |")
    add(f"| **Model-ready rows** | **{log['model_ready_rows']}** |\n")

    add("## 2. Column types\n")
    add("| Type | Rows |")
    add("|---|---|")
    for k, v in log["column_type_counts"].items():
        add(f"| {k} | {v} |")
    add("")
    add("BOX columns are kept in `cleaned_tanks_all.csv` but excluded from modelling. The sheet's own note says not to use MC 125 BOX columns, and the notebook's class list has no BOX classes.\n")

    add("## 3. Missing values after cleaning\n")
    add("| Field | Missing | % of clean rows |")
    add("|---|---|---|")
    n = len(df)
    for c in ["pcd", "weight", "elevation", "legs", "column_clean", "seismic_zone", "wind_speed"]:
        miss = int(df[c].isna().sum())
        add(f"| {c} | {miss} | {miss / n:.0%} |")
    add("")
    add(f"Seismic zone and wind speed are present in only {log['seismic_present']} and {log['wind_present']} rows. They are not imputed in the cleaned data. Any model that uses them must say how it handles this gap.\n")

    add("## 4. Suspect values (flagged, not deleted)\n")
    sus = df[df["flag_elevation_suspect"] | df["flag_weight_capped"]]
    add("| Source row | Tank | PCD | Weight | Elevation | Legs | Column | Flag |")
    add("|---|---|---|---|---|---|---|---|")
    for _, r in sus.iterrows():
        flags = []
        if r.flag_elevation_suspect:
            flags.append("elevation > 10 m (unit or entry error?)")
        if r.flag_weight_capped:
            flags.append("weight = 500 (possible cap)")
        add(f"| {r.source_row} | {r.tank} | {r.pcd:g} | {r.weight:g} | {r.elevation:g} | {r.legs:g} | {r.column_clean if isinstance(r.column_clean, str) else "(blank)"} | {'; '.join(flags)} |")
    add("")
    add("Also review manually: weight 305 with elevation 2.75 (tank T-1602) may be a decimal slip. It is not flagged automatically because the rule would be too specific.\n")

    add("## 5. Tank families\n")
    fam = df.groupby("tank_family").agg(
        rows=("tank", "size"),
        median_pcd=("pcd", "median"),
        median_weight=("weight", "median"),
        median_legs=("legs", "median"),
    ).sort_values("rows", ascending=False)
    add("| Family | Rows | Median PCD | Median weight | Median legs |")
    add("|---|---|---|---|---|")
    for idx, r in fam.iterrows():
        add(f"| {idx} | {int(r.rows)} | {r.median_pcd:g} | {r.median_weight:g} | {r.median_legs:g} |")
    add("")

    add("## 6. Class profile (model-ready rows)\n")
    prof = model.groupby("letter").agg(
        rows=("letter", "size"),
        median_pcd=("pcd", "median"),
        median_weight=("weight", "median"),
        median_legs=("legs", "median"),
    )
    add("| Class | Rows | Median PCD | Median weight | Median legs |")
    add("|---|---|---|---|---|")
    for idx, r in prof.iterrows():
        add(f"| {idx} | {int(r.rows)} | {r.median_pcd:g} | {r.median_weight:g} | {r.median_legs:g} |")
    add("")
    add("Classes with fewer than 5 rows are unreliable for any model. Report them as limited rather than balancing them with synthetic copies.\n")

    add("## 7. Rejected rows\n")
    rej = pd.DataFrame(rejected)
    if len(rej):
        add(rej["reason"].value_counts().to_markdown() if hasattr(rej, "to_markdown") else
            rej["reason"].value_counts().to_string())
    add("\nFull list in `outputs/rejected_rows.csv`.\n")

    (OUT / "quality_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
