# free signals: https://194-242-56-10.sslip.io/m/gh
"""Benchmark the momentum signals alone and combined on the three published BeatSPY windows.

Local:  uv run --no-sync python examples/momentum_windows.py --output results/momentum-local
Kaggle: the same command inside the notebook, with /kaggle/working as the output parent.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import pandas as pd
from published_windows import benchmark

from beatspy.config import DECISION_MODELS, DecisionConfig, Settings
from beatspy.dcn.momentum import SIGNALS, MomentumClient
from beatspy.dcn.runner import read_run
from beatspy.dcn.verify import read_json

# The combined model and each signal on its own. The single-signal ids exist for
# this study only and are never published.
VARIANTS = {"momentum": SIGNALS, **{signal: (signal,) for signal in SIGNALS}}
NAMES = {
    "momentum": "Momentum (all seven)",
    "mom-01": "MOM-01 cross-sectional 12-1",
    "mom-02": "MOM-02 time-series 12-month",
    "mom-03": "MOM-03 52-week high",
    "mom-04": "MOM-04 risk-managed, inverse volatility",
    "mom-05": "MOM-05 industry momentum 6-1",
    "mom-06": "MOM-06 residual momentum",
    "mom-07": "MOM-07 200-day moving average",
}


def _register(variant: str) -> None:
    """A signal on its own runs under its own study id, cloned from the committed model entry."""
    DECISION_MODELS.setdefault(
        variant,
        {**DECISION_MODELS["momentum"], "model": variant, "label": f"Momentum study {variant}",
         "base_url": f"local://{variant}"},
    )


async def run(output: Path, variants: list[str]) -> pd.DataFrame:
    """Score the chosen variants, then report every variant already scored in `output`."""
    for variant in variants:
        signals = VARIANTS[variant]
        # mom-05 has no peer for four of the 25 names, so a signal on its own is scored
        # with its coverage stated. The combined model has to answer every question.
        full = variant == "momentum"
        _register(variant)
        settings = Settings(decision=DecisionConfig(decision_model=variant))
        runtime = {"model": variant, "device": "CPU", "signals": list(signals), "require_full_coverage": full}
        print(f"\n=== {NAMES[variant]} ===", flush=True)
        await benchmark(
            output / variant, settings, lambda data, s=signals: MomentumClient(data, s), runtime,
            require_full_coverage=full,
        )
    scored = [variant for variant in VARIANTS if (output / variant / "summary.json").is_file()]
    return collect(output, scored)


def collect(output: Path, variants: list[str]) -> pd.DataFrame:
    rows = []
    for variant in variants:
        model_output = output / variant
        for window in read_json(model_output / "summary.json")["windows"]:
            _, metrics, _ = read_run(model_output / window["run_id"])
            interval = metrics.get("excess_return_ci") or {}
            rows.append({
                "variant": variant,
                "name": NAMES[variant],
                "window": window["window"],
                "answer_coverage": window["answer_coverage"],
                "total_return": window["total_return"],
                "spy_total_return": window["spy_total_return"],
                "excess_return_vs_spy": window["excess_return_vs_spy"],
                "ci_lower": interval.get("lower"),
                "ci_upper": interval.get("upper"),
                "equal_weight_return": window["equal_weight_return"],
                "momentum_12_1_baseline": metrics["baselines"].get("momentum_12_1"),
                "brier": window["brier"],
                "brier_skill_score": window["brier_skill_score"],
                "auc": window["auc"],
            })
    report = pd.DataFrame(rows)
    report.to_csv(output / "momentum-report.csv", index=False)
    return report


def _points(value) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{100 * value:+.2f}"


def print_report(report: pd.DataFrame) -> None:
    print("\nRESULTS (pp = percentage points; interval = 95% block bootstrap on the gap to SPY)")
    print(f"{'variant':9s} {'window':11s} {'cov':>4s} {'return':>8s} {'SPY':>8s} {'vs SPY':>8s} {'95% interval':>20s} "
          f"{'vs pool':>8s} {'Brier':>7s} {'skill':>8s} {'AUC':>6s}")
    for row in report.itertuples():
        cells = (
            f"{row.variant:9s} {row.window:11s} {100 * row.answer_coverage:3.0f}%",
            f"{_points(row.total_return):>8s}",
            f"{_points(row.spy_total_return):>8s}",
            f"{_points(row.excess_return_vs_spy):>8s}",
            f"[{_points(row.ci_lower):>8s}, {_points(row.ci_upper):>8s}]",
            f"{_points(row.total_return - row.equal_weight_return):>8s}",
            f"{row.brier:7.4f} {row.brier_skill_score:+8.4f} {row.auc:6.3f}",
        )
        print(" ".join(cells))

    print("\nSUMMARY (three-window averages)")
    print(f"{'variant':9s} {'avg vs SPY':>11s} {'avg vs pool':>12s} {'Brier':>7s} {'skill':>8s} {'AUC':>6s}  name")
    for variant, group in report.groupby("variant", sort=False):
        vs_pool = (group.total_return - group.equal_weight_return).mean()
        head = f"{variant:9s} {_points(group.excess_return_vs_spy.mean()):>11s} {_points(vs_pool):>12s}"
        tail = f"{group.brier.mean():7.4f} {group.brier_skill_score.mean():+8.4f} {group.auc.mean():6.3f}"
        print(head, tail, NAMES[variant])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", help="comma-separated subset of the variants; default all")
    args = parser.parse_args()
    chosen = args.variants.split(",") if args.variants else list(VARIANTS)
    print_report(asyncio.run(run(args.output, chosen)))
