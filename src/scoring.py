"""Score the runs of the workbench against the ground truth.

Every run has change points; a run of a state detector also has states. Change
point metrics score every run, state metrics score the runs that have states
(a change point prediction says nothing about which segments share a state).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .metrics import CPD_METRICS, STATE_METRICS, compute_metrics, summarize_sms_errors
from .utils import change_points_to_states

logger = logging.getLogger(__name__)

# Column names of the runs table
SHORT_NAMES = {
    "F1 Score": "F1",
    "Covering": "Covering",
    "Bidirectional Covering": "Bi-covering",
    "Gaussian F1": "Gaussian F1",
    "Adjusted Rand Index": "ARI",
    "Normalized Mutual Information": "NMI",
    "Adjusted Mutual Information": "AMI",
    "Weighted ARI": "WARI",
    "Weighted NMI": "WNMI",
    "State Matching Score": "SMS",
}
DEFAULT_CPD_METRICS = [m for m in ("F1 Score", "Covering") if m in CPD_METRICS]
DEFAULT_SD_METRICS = ["Adjusted Rand Index", "Weighted ARI", "State Matching Score"]
CPD_METRIC_NAMES = list(CPD_METRICS)
SD_METRIC_NAMES = list(STATE_METRICS)

INFO_COLUMNS = ["#", "Detector", "Parameters", "Time (s)", "CPs", "States"]


def run_label(index: int, run: dict) -> str:
    """Name of a run on its track and in the table: its number and detector."""
    return f"{index + 1}. {run.get('name', '?')}"


def run_states(run: dict) -> np.ndarray | None:
    states = run.get("pred_states")
    return None if states is None else np.asarray(states, dtype=int)


def run_change_points(run: dict, length: int) -> list[int]:
    """Sorted, unique, interior change points of a run (online alarms may repeat a position)."""
    return sorted({int(c) for c in run.get("pred_cps") or [] if 0 < int(c) < length})


def format_params(params: dict, limit: int = 48) -> str:
    """``n_cps=6, model=rbf`` instead of a raw dict, truncated for the table."""
    if not params:
        return "–"
    text = ", ".join(f"{k}={str(v).strip(chr(39) + chr(34))}" for k, v in params.items())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def shown_params(run: dict) -> str:
    """Parameters of a run in the table: only the changed ones for a replay, which has many."""
    if "changed" not in run:
        return format_params(run.get("params", {}))
    return format_params(run["changed"]) if run["changed"] else "defaults of the demo"


def score_runs(
    data,
    runs: list[dict],
    cpd_metrics: list[str] | None = None,
    sd_metrics: list[str] | None = None,
    margin: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Score every run.

    Returns
    -------
    table : DataFrame
        One row per run: number, detector, parameters, time, counts, then one
        column per metric (short names); ``None`` where a metric does not apply.
    scores : DataFrame or None
        ``Algorithm`` and one column per metric (full names), for the chart;
        ``None`` without ground truth.
    sms : DataFrame or None
        The SMS error decomposition of the runs with states, or ``None``.
    """
    cpd_metrics = list(DEFAULT_CPD_METRICS if cpd_metrics is None else cpd_metrics)
    sd_metrics = list(DEFAULT_SD_METRICS if sd_metrics is None else sd_metrics)
    has_truth = data is not None and data.has_ground_truth
    if not has_truth:
        cpd_metrics, sd_metrics = [], []
    metric_params = {"F1 Score": {"margin": int(margin)}} if "F1 Score" in cpd_metrics else {}

    rows, score_rows, sms_rows = [], [], []
    length = data.length if data is not None else 0
    for i, run in enumerate(runs or []):
        label = run_label(i, run)
        states = run_states(run)
        cps = run_change_points(run, length)
        elapsed = run.get("elapsed")
        row = {
            "#": i + 1,
            "Detector": run.get("name", "?"),
            "Parameters": shown_params(run),
            "Time (s)": round(float(elapsed), 2) if elapsed is not None else None,
            "CPs": len(cps),
            "States": len(np.unique(states)) if states is not None else None,
        }
        scores: dict[str, float | None] = {}
        if cpd_metrics:
            got = compute_metrics(
                data.ground_truth,
                change_points_to_states(cps, length),
                "change_point_detection",
                selected_metrics=cpd_metrics,
                metric_params=metric_params,
            )
            scores.update({m: got.get(m) for m in cpd_metrics})
        if sd_metrics:
            if states is not None and len(states) == length:
                got = compute_metrics(data.ground_truth, states, "state_detection", selected_metrics=sd_metrics)
                scores.update({m: got.get(m) for m in sd_metrics})
                if "State Matching Score" in sd_metrics and isinstance(got.get("State Matching Score"), float):
                    try:
                        for part in summarize_sms_errors(data.ground_truth, states):
                            sms_rows.append({"Algorithm": label, **part})
                    except (ValueError, TypeError, IndexError) as exc:
                        logger.warning("Could not decompose SMS for %s: %s", label, exc)
            else:
                scores.update({m: None for m in sd_metrics})
        # A metric that failed returns its error message: show it as missing
        scores = {m: (v if isinstance(v, (int, float)) else None) for m, v in scores.items()}
        rows.append({**row, **{SHORT_NAMES.get(m, m): v for m, v in scores.items()}})
        if has_truth:
            score_rows.append({"Algorithm": label, **scores})

    columns = INFO_COLUMNS + [SHORT_NAMES.get(m, m) for m in cpd_metrics + sd_metrics]
    table = pd.DataFrame(rows, columns=columns)
    scores_df = pd.DataFrame(score_rows) if score_rows else None
    sms_df = pd.DataFrame(sms_rows) if sms_rows else None
    if sms_df is not None:
        sms_df = sms_df.round({"Time (%)": 2, "Penalty / n": 4, "SMS loss": 4})
    return table, scores_df, sms_df


def export_frame(data, runs: list[dict], table: pd.DataFrame) -> pd.DataFrame:
    """The runs table with the full parameters and the change points, for a CSV export."""
    out = table.copy()
    if out.empty:
        return out
    length = data.length if data is not None else 0
    out["Parameters"] = [", ".join(f"{k}={v}" for k, v in (r.get("params") or {}).items()) for r in runs]
    out["Change points"] = [" ".join(map(str, run_change_points(r, length))) for r in runs]
    return out
