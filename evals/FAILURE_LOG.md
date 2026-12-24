# D&O Risk Scorer eval failure log

Each row is a failure the evals or stress tests caught in the code as it was on main (dbb1f19), what proved it, and the fix.

| Id | Caught by | What was wrong | Proof on the old code | Fix | Now |
|---|---|---|---|---|---|
| F1 | bad_tower_settings_are_refused, stress | `build_tower` never finished for a layer size of 0 or below, or an infinite total, and silently built 10,000 layers for a $0.01M layer | A layer size of 0 ran until the machine ran out of memory | Sizes that cannot finish are refused with a plain error; at most 100 layers | Pass |
| F2 | quote_verdicts_including_exact_edges | A quote exactly 15% above the indication read In line, though the rule is 15% or more is push back | 1.15 / 1.00 - 1 = 0.1499999 in floating point | The gap is rounded to 9 places before the comparison | Pass |
| F3 | portfolio_rows_checked, stress | A book row with a blank name, a drop above 100% of the price, a volatility of 45 (meaning 45%) or 2.7 prior claims was scored as if fine | Blank name scored as a company; drop of 150% scored; 2.7 claims became 2 | Blank text, drops above 1, volatility above 3 (300%) and part claims are listed as skipped with the reason | Pass |
| F4 | stress | A market cap written $1,200 was skipped as unreadable | Row skipped: could not convert string to float | Commas and dollar signs are read | Pass |
| F5 | stress | Uploads saved by Excel as Windows Latin or UTF-16 could not be read | UnicodeDecodeError, app fell back to samples | `read_upload` tries the encodings spreadsheets save and tidies header case | Pass |
| F6 | stress | Scoring a large book was slow | 60,000 rows took 35 s | Score computed without building a table per row | 60,000 rows in about 6 s |
| F7 | review of app.py | A company name from an uploaded book went into the page as HTML, and into CSV downloads as a live formula | `<img onerror>` name rendered unescaped; `=HYPERLINK(...)` written as is | Name escaped; downloads go through `safe_csv` | Pass |
| F8 | review of app.py | A hot redeploy keeps old model code in memory, so new imports could fail live (this broke the live Valuation Engine for 35 minutes on Dec 24) | Same pattern as Valuation Engine | `app.py` reloads `risk.model` and `risk.export` before importing | Pass |

Controls: swapped answers fail 16/16, every numeric answer nudged fails, 12/12 planted bugs caught.

## Reviewer round

| Finding | Fix | Test |
|---|---|---|
| A decimal comma like 1,5 was read as 15 | Only thousands commas (1,200) are removed; 1,5 is refused with the reason; 45% reads as 0.45 | test_text_numbers_read_carefully |
| A one column upload was split on a letter | Separator guessed only among comma, semicolon, tab and bar, else comma | test_one_column_upload_and_spaced_formula |
| A cell like " =cmd" (space first) slipped past the formula guard | Leading spaces ignored in the check | test_one_column_upload_and_spaced_formula |
