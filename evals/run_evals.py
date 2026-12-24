"""D&O Risk Scorer known-answer evals: small cases with answers worked out by hand.

    python evals/run_evals.py            score every case, exit 1 if any check fails
    python evals/run_evals.py --swap     control: each case against the next case's answers must FAIL
    python evals/run_evals.py --mutants  control: each planted bug in model.py must be caught
    python evals/run_evals.py --perturb  control: every numeric answer nudged by 0.1% must FAIL
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import signal
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "risk" / "model.py"
CASES_FILE = ROOT / "evals" / "cases.json"
TOL = 1e-6
CASE_SECONDS = 5


def load_model(source: str | None = None) -> types.ModuleType:
    mod = types.ModuleType("risk_model_under_test")
    sys.modules[mod.__name__] = mod
    exec(compile(source or MODEL_FILE.read_text(), str(MODEL_FILE), "exec"), mod.__dict__)
    return mod


def num(v):
    return float(v) if isinstance(v, str) else v


def company(M, d: dict):
    return M.company_from_row(pd.Series(d))


def tower(M, case):
    c = company(M, case["company"])
    return M.build_tower(c, case["score"], num(case["layer_size"]), num(case["side_a"]), total=num(case["total"]))


def outputs(M, case: dict) -> dict:
    kind = case["kind"]
    if kind == "factors":
        return M.factor_scores(company(M, case["company"]))
    if kind == "score":
        c = company(M, case["company"])
        s, table = M.risk_score(c, case.get("weights"))
        return {"score": s, "tier": M.risk_tier(s), "claim_probability": M.claim_frequency(c, s),
                "breakdown_total": float(table["Contribution"].sum())}
    if kind == "tiers":
        return {"tiers": [M.risk_tier(s) for s in case["scores"]]}
    if kind == "severity":
        mu, sigma = M.severity_params(company(M, case["company"]))
        return {"median": math.exp(mu), "sigma": sigma}
    if kind == "sizing":
        c = company(M, case["company"])
        return {"limit": M.recommend_limit(c, case["score"]), "retention": M.recommend_retention(c)}
    if kind == "retentions":
        c = M.Company("x", "Technology", 1.0, 1.0, 0.3, 0.1, 0.5, 10)
        return {"retentions": [M.recommend_retention(replace(c, market_cap_m=m)) for m in case["caps"]]}
    if kind == "tower":
        t = tower(M, case)
        return {"names": [l.name for l in t.layers], "attachments": [l.attachment for l in t.layers],
                "limits": [l.limit for l in t.layers], "total_limit": t.total_limit}
    if kind == "layers":
        t, losses = tower(M, case), np.array(case["losses"], dtype=float)
        m = M.layer_metrics(t, losses, case["target_loss_ratio"], case["min_rol"])
        return {"expected_loss": m["Expected loss ($M)"].tolist(), "prob_hit": m["Prob. layer is hit"].tolist(),
                "premium": m["Indicated premium ($M)"].tolist(), "exhaustion": M.exhaustion_probability(losses, t)}
    if kind == "limit_needed":
        return {"limit": M.limit_needed(np.arange(case["losses_range"], dtype=float), case["retention"], case["return_period"])}
    if kind == "claim_chance":
        losses = M.simulate_losses(company(M, case["company"]), case["score"], n=case["n"])
        return {"any_claim": float((losses > 0).mean())}
    if kind == "quotes":
        ind = pd.DataFrame(case["indicated"], columns=["Layer", "Indicated premium ($M)", "Expected loss ($M)"])
        q = pd.DataFrame(case["quotes"], columns=["Layer", "Carrier", "Quoted premium ($M)"])
        b = M.benchmark_quotes(q, ind)
        return {"verdicts": b["Verdict"].tolist(), "best_carriers": sorted(M.best_quotes(b)["Carrier"].tolist())}
    if kind == "improve":
        p = M.improvement_paths(company(M, case["company"]))
        return {"first_change": p.iloc[0]["Change"], "points_saved": float(p.iloc[0]["Points saved"]),
                "new_score": float(p.iloc[0]["New score"])}
    if kind == "tower_errors":
        c, errors = company(M, case["company"]), []
        for s in case["settings"]:
            kw = dict(layer_size=10.0, side_a_limit=10.0, total=35.0)
            kw.update({k: num(v) for k, v in s.items()})
            try:
                M.build_tower(c, case["score"], **kw)
                errors.append(None)
            except Exception as exc:
                errors.append(type(exc).__name__)
        return {"errors": errors}
    if kind == "portfolio":
        p = M.score_portfolio(pd.DataFrame(case["rows"]))
        return {"scored": p["Company"].tolist(), "skipped": len(p.attrs["skipped"])}
    raise ValueError(f"unknown case kind {kind}")


def close(expected, actual) -> bool:
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(close(e, x) for e, x in zip(expected, actual))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return math.isfinite(float(actual)) and abs(float(actual) - expected) <= TOL * max(1.0, abs(expected))
        except (TypeError, ValueError):
            return False
    return expected == actual


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout(f"still running after {CASE_SECONDS} seconds")


def score(M, case: dict, expected: dict) -> list[tuple[str, bool, str]]:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CASE_SECONDS)
    try:
        out = outputs(M, case)
    except Exception as exc:
        return [("no_crash", False, f"{type(exc).__name__}: {exc}")]
    finally:
        signal.alarm(0)
    tol = case.get("tol")
    checks = []
    for k, v in expected.items():
        got = out.get(k, "no such field")
        passed = k in out and (abs(float(got) - v) <= tol if tol is not None else close(v, got))
        checks.append((k, passed, f"expected {v}, got {got}"))
    return checks


def cases() -> list[dict]:
    return json.loads(CASES_FILE.read_text())


def run_suite(M=None) -> list[tuple[str, list]]:
    M = M or load_model()
    return [(c["name"], score(M, c, c["expected"])) for c in cases()]


def run_swaps(M=None) -> list[tuple[str, list]]:
    M, cs = M or load_model(), cases()
    return [(f"{c['name']} vs {cs[(i + 1) % len(cs)]['name']}", score(M, c, cs[(i + 1) % len(cs)]["expected"]))
            for i, c in enumerate(cs)]


def ok(checks) -> bool:
    return bool(checks) and all(passed for _, passed, _ in checks)


def perturbations(case: dict):
    """Every numeric answer nudged one at a time: by 0.1%, or by the case tolerance plus 0.001 where a case sets one."""
    step = case.get("tol")

    def nudge(v):
        if step is not None:
            return v + step + 0.001
        return v + (abs(v) * 0.001 if v else 0.001)
    for k, v in case["expected"].items():
        if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            yield k, {**case["expected"], k: [nudge(v[0])] + v[1:]}
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield k, {**case["expected"], k: nudge(v)}


def run_perturbations(M=None) -> list[tuple[str, str]]:
    M = M or load_model()
    return [(c["name"], k) for c in cases() for k, wrong in perturbations(c) if ok(score(M, c, wrong))]


def fingerprint(results) -> str:
    return hashlib.sha256(json.dumps(results, default=str).encode()).hexdigest()


MUTANTS = {
    "sector score divides by the top rate, not the range": ("/ (hi - lo)", "/ hi"),
    "claim odds ignore the score": ("multiplier = 0.4 + 2.6 * (score / 100)", "multiplier = 1.0"),
    "second claim calibration dropped": ("p = (1.15 - np.sqrt(1.15 ** 2 - 4 * 0.15 * p)) / (2 * 0.15)", "p = p"),
    "Side A pays every loss above it": ("np.clip(losses - l.attachment, 0, l.limit) * 0.15", "np.clip(losses - l.attachment, 0, l.limit)"),
    "minimum rate on line ignored": ("premium = max(el / target_loss_ratio, min_rol * l.limit)", "premium = el / target_loss_ratio"),
    "tower starts at zero, not the retention": ("layers, att, i = [], retention, 0", "layers, att, i = [], 0.0, 0"),
    "best quote picks the highest": ('groupby("Layer")["Quoted premium ($M)"].idxmin()', 'groupby("Layer")["Quoted premium ($M)"].idxmax()'),
    "exhaustion forgets the retention": ("losses > tower.retention + tower.total_limit", "losses > tower.total_limit"),
    "needed limit rounds to nearest, not up": ("5 * np.ceil(need / 5)", "5 * round(need / 5)"),
    "push back needs more than 15%": ('m["Quote vs indicated"] >= 0.15', 'm["Quote vs indicated"] > 0.15'),
    "score weights not rescaled to one": ("sum(scores[k] * w[k] / total_w for k in w)", "sum(scores[k] * w[k] for k in w)"),
    "breakdown table weights not rescaled": ('"Contribution": scores[k] * w[k] / total_w', '"Contribution": scores[k] * w[k]'),
}


def run_mutants() -> dict[str, list[str]]:
    src = MODEL_FILE.read_text()
    caught = {}
    for name, (old, new) in MUTANTS.items():
        if src.count(old) != 1:
            caught[name] = []
            print(f"MUTANT NOT PLANTED (code changed): {name}")
            continue
        M = load_model(src.replace(old, new))
        caught[name] = [n for n, checks in run_suite(M) if not ok(checks)]
    return caught


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--perturb", action="store_true")
    args = ap.parse_args(argv)
    if args.perturb:
        total = sum(len(list(perturbations(c))) for c in cases())
        blind = run_perturbations()
        for name, k in blind:
            print(f"BLIND  {name}: {k} still passes when its answer is slightly off")
        print(f"Perturbed answers: {total - len(blind)}/{total} rejected")
        return 1 if blind else 0
    if args.mutants:
        caught = run_mutants()
        for m, hit in caught.items():
            print(f"{'CAUGHT' if hit else 'MISSED'}  {m}: {', '.join(hit) or 'no case failed'}")
        missed = sum(1 for v in caught.values() if not v)
        print(f"\nMutation score: {len(caught) - missed}/{len(caught)} planted bugs caught")
        return 1 if missed else 0
    results = run_swaps() if args.swap else run_suite()
    for name, checks in results:
        print(f"{'PASS' if ok(checks) else 'FAIL'}  {name}: {sum(p for _, p, _ in checks)}/{len(checks)} checks")
        if not args.swap:
            for n, p, d in checks:
                if not p:
                    print(f"      x {n}: {d}")
    if args.swap:
        vacuous = [n for n, c in results if ok(c)]
        print(f"\nSwap control: {len(results) - len(vacuous)}/{len(results)} swapped pairs failed as they must")
        return 1 if vacuous else 0
    total = sum(len(c) for _, c in results)
    passed = sum(p for _, c in results for _, p, _ in c)
    print(f"\nScore: {passed}/{total} checks, {sum(ok(c) for _, c in results)}/{len(results)} cases. "
          f"Fingerprint {fingerprint(results)[:12]}")
    return 0 if all(ok(c) for _, c in results) else 1


if __name__ == "__main__":
    sys.exit(main())
