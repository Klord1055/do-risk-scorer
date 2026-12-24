"""Stress inputs: random companies across every slider, bad tower settings, and hostile uploaded books."""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risk.export import read_upload, safe_csv
from risk.model import (DEFAULT_WEIGHTS, SECTOR_BASE_FREQ, Company, build_tower, exhaustion_probability,
                        improvement_paths, layer_metrics, limit_needed, recommended_tower_limit, risk_score,
                        score_portfolio, simulate_losses)

SAMPLE = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "sample_companies.csv")


def test_random_companies_across_every_slider_never_crash_or_go_infinite():
    rng = np.random.default_rng(11)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for i in range(150):
            c = Company("x", str(rng.choice(list(SECTOR_BASE_FREQ))), float(rng.choice([50, 5000, 500000])), 100.0,
                        rng.uniform(.1, 1.2), rng.uniform(0, .9), rng.uniform(0, 5), rng.uniform(0, 100),
                        bool(rng.integers(2)), bool(rng.integers(2)), bool(rng.integers(2)), int(rng.integers(0, 11)))
            w = {k: rng.uniform(0, .5) for k in DEFAULT_WEIGHTS} if i % 2 else None
            s, _ = risk_score(c, w)
            assert 0 <= s <= 100
            losses = simulate_losses(c, s, n=10_000, seed=i)
            for total in (recommended_tower_limit(c, s, losses), 500.0):
                t = build_tower(c, s, float(rng.choice([5, 10, 15, 25])), float(rng.choice([0, 5, 25])), total=total)
                m = layer_metrics(t, losses, rng.uniform(.3, .9), rng.uniform(.0025, .05))
                assert np.isfinite(m[["Expected loss ($M)", "Indicated premium ($M)", "Rate on line"]].to_numpy(float)).all()
                assert 0 <= exhaustion_probability(losses, t) <= 1
                assert np.isfinite(limit_needed(losses, t.retention, 250))
            improvement_paths(c, w)


@pytest.mark.parametrize("kw", [dict(layer_size=0), dict(layer_size=-5), dict(layer_size=float("nan")),
                                dict(total=float("inf")), dict(total=-10), dict(layer_size=0.01, total=100),
                                dict(side_a_limit=float("nan"))])
def test_tower_settings_that_could_never_finish_are_refused_quickly(kw):
    c = Company("x", "Technology", 1000, 100, .4, .2, .5, 5)
    start = time.time()
    with pytest.raises(ValueError):
        build_tower(c, 50, **{**dict(layer_size=10.0, side_a_limit=10.0, total=35.0), **kw})
    assert time.time() - start < 1


def test_zero_weights_give_zero_not_a_crash():
    assert risk_score(Company("x", "Technology", 1000, 100, .4, .2, .5, 5), {k: 0 for k in DEFAULT_WEIGHTS})[0] == 0


def hostile_book():
    rows = SAMPLE.astype(object).copy()
    rows.loc[0, "name"] = '=HYPERLINK("http://evil.example","x")'
    rows.loc[1, "name"] = "<img src=x onerror=alert(1)>"
    rows.loc[2, "sector"] = " Technology "
    rows.loc[3, "spac"] = "TRUE"
    rows.loc[4, "major_ma"] = "Yes"
    rows.loc[5, "market_cap_m"] = "$1,200"
    rows.loc[6, "prior_claims"] = 2.7
    rows.loc[7, "volatility"] = 45
    rows.loc[8, "revenue_m"] = -5
    rows.loc[9, "drawdown"] = 1.4
    rows.loc[10, "name"] = "   "
    return rows


def test_hostile_book_scores_what_it_can_and_names_the_rest():
    p = score_portfolio(hostile_book())
    skipped = p.attrs["skipped"]
    assert len(p) == 7 and len(skipped) == 5
    for word in ("prior_claims", "volatility", "revenue_m", "drawdown", "name is blank"):
        assert any(word in s for s in skipped), word
    assert p.set_index("Company").loc["Granite Freight Co", "Sector"] == "Technology"
    assert 1200.0 in set(p["Market cap ($M)"])


def test_downloads_never_carry_a_live_formula():
    out = pd.read_csv(pd.io.common.StringIO(safe_csv(score_portfolio(hostile_book()))), dtype=str)
    assert not out["Company"].str.startswith(("=", "+", "-", "@")).any()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_uploads_in_common_spreadsheet_encodings_read(encoding):
    book = SAMPLE.assign(name=SAMPLE["name"] + " Señor")
    data = book.to_csv(index=False).replace("name,sector", "Name, Sector").encode(encoding)
    df = read_upload(data)
    assert list(df.columns[:2]) == ["name", "sector"]
    assert df["name"].iloc[0].endswith("Señor")
    assert len(score_portfolio(df)) == len(SAMPLE)


def test_empty_upload_is_named():
    with pytest.raises(ValueError, match="empty"):
        read_upload(b"  \n")


def test_big_book_scores_in_seconds():
    big = pd.concat([SAMPLE] * 2000, ignore_index=True)
    start = time.time()
    assert len(score_portfolio(big)) == len(big)
    assert time.time() - start < 15


def test_simulation_repeats_exactly():
    c = Company("x", "Technology", 1000, 100, .4, .2, .5, 5)
    assert np.array_equal(simulate_losses(c, 50), simulate_losses(c, 50))


def test_text_numbers_read_carefully():
    from risk.model import _num
    assert _num("$1,200", "x") == 1200 and _num("45%", "x", hi=3) == 0.45 and _num("1,234,567.5", "x") == 1234567.5
    with pytest.raises(ValueError):
        _num("1,5", "debt_to_equity")


def test_one_column_upload_and_spaced_formula():
    assert list(read_upload(b"name\nA\nB\n").columns) == ["name"]
    out = safe_csv(pd.DataFrame({"Company": [" =cmd|' /C calc'!A0"]}))
    assert "' =cmd" in out
