# Known-answer evals

16 small cases in `cases.json`, each with its answer worked out by hand in `hand_calc`.

| Command | What it proves |
|---|---|
| `python evals/run_evals.py` | Every case matches its hand answer |
| `python evals/run_evals.py --swap` | Scoring each case against the next case's answers fails, so a pass is not automatic |
| `python evals/run_evals.py --perturb` | Each numeric answer nudged by 0.1% fails, so the checks are tight |
| `python evals/run_evals.py --mutants` | 12 planted bugs in `risk/model.py` are each caught by at least one case |

Each case stops after 5 seconds, so a loop that never ends fails instead of hanging. Failures found and fixed are in `FAILURE_LOG.md`.
