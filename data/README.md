# Input data

The raw workbook is **not included in this repository**. To run the pipeline, place your copy of the workbook at `data/raw_tanks.xlsx`, or pass its path as an argument:

    python3 clean_tanks.py path/to/workbook.xlsx

The pipeline reads sheet `Sheet1` and expects, after a title row and a header row, these columns (in order, starting from the second column):

| Column | Meaning | Notes |
|---|---|---|
| Tank tag | Tank identifier (e.g. T-1201) | Tags repeat across rows |
| PCD (mm) | Pitch circle diameter | Numeric |
| Weight (Ton) | Tank weight | Numeric |
| Elevation (m) | Support elevation | Expected in metres; values above 10 are flagged |
| No. of legs | Number of supporting legs | Numeric |
| Column | Column type label | Free text, parsed into MC / AT / APART or BOX |
| Seismic zone | Roman numeral I to V | Mostly blank |
| Basic wind speed (m/s) | Wind speed | Mostly blank |

Some rows are blank or repeat the header text. The pipeline removes them and logs the reason.
