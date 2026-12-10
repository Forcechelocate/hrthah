# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""The coverage guard of the published-window runner."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from beatspy.config import Settings

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _decision(coverage: float, *, error: str | None = None) -> dict:
    answered = 25 if coverage == 1.0 else 21
    return {
        "coverage": coverage, "error": error, "validated": {"invalid": False},
        "questions": [{}] * 25, "answers": [{}] * answered, "observed": [{}] * answered,
    }


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """One real window of the real schedule, with every heavy step replaced by a stub."""
    monkeypatch.syspath_prepend(str(EXAMPLES))
    spec = importlib.util.spec_from_file_location("published_windows", EXAMPLES / "published_windows.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "WINDOWS", {"2026-6m": runner.WINDOWS["2026-6m"]})
    state = {"decisions": [_decision(1.0)], "replays": 0}

    async def run_dcn(scenario, settings, **options):
        return tmp_path / "run-1"

    def read_run(run_dir):
        meta = {
            "run_id": "run-1",
            "decision": {"question_form": "per_asset", "portfolio_method": "stub"},
            "data": {"snapshot_id": "0" * 64},
        }
        metrics = {
            "calibration": None, "decisions": len(state["decisions"]),
            "answer_coverage": state["decisions"][0]["coverage"],
            "total_return": 0.01, "spy_total_return": 0.02, "excess_return_vs_spy": -0.01,
            "baselines": {"equal_weight": 0.0}, "max_drawdown": 0.0, "avg_turnover": 0.0,
        }
        return meta, metrics, state["decisions"]

    async def replay_run(run_dir):
        state["replays"] += 1

    monkeypatch.setattr(runner, "run_dcn", run_dcn)
    monkeypatch.setattr(runner, "read_run", read_run)
    monkeypatch.setattr(runner, "replay_run", replay_run)
    monkeypatch.setattr(runner, "comparison_group", lambda meta: "group")
    monkeypatch.setattr(runner, "summary", lambda meta, metrics, prefix: {"window": meta})
    monkeypatch.setattr(runner, "decision_actions", lambda run_dir: None)
    return runner, state


def test_a_run_must_answer_every_question_by_default(harness, tmp_path):
    runner, state = harness
    state["decisions"] = [_decision(0.84)]

    with pytest.raises(RuntimeError, match="incomplete forecast or outcome coverage"):
        asyncio.run(runner.benchmark(tmp_path / "out", Settings(), None, {}))

    assert state["replays"] == 0


def test_a_study_may_score_a_signal_defined_for_part_of_the_pool(harness, tmp_path):
    runner, state = harness
    state["decisions"] = [_decision(0.84)]

    asyncio.run(runner.benchmark(tmp_path / "out", Settings(), None, {}, require_full_coverage=False))

    assert state["replays"] == 1
    windows = json.loads((tmp_path / "out" / "summary.json").read_text())["windows"]
    assert windows[0]["answer_coverage"] == 0.84


def test_a_study_still_refuses_a_failed_decision(harness, tmp_path):
    runner, state = harness
    state["decisions"] = [_decision(0.84, error="boom")]

    with pytest.raises(RuntimeError, match="incomplete forecast or outcome coverage"):
        asyncio.run(runner.benchmark(tmp_path / "out", Settings(), None, {}, require_full_coverage=False))

    assert state["replays"] == 0
