"""Session-local streaming replay, independent of Gradio.

Only ``update`` receives data. Block boundaries do not change detector
timestamps or the event log (any split of a stream into blocks emits the same
events), so the server ingests the stream as fast as it
can and the browser plays it back: the player reveals each sample and raises
each alarm at its detection time. No batch finalization is used.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from .algorithms import DetectorInfo, instantiate_detector
from .data import TimeSeriesData
from .snippet import with_seed

EVENT_COLUMNS = ["position", "detection_time", "latency", "score"]
# Above this length the player gets a min/max envelope instead of every sample
DISPLAY_POINTS = 8000
ENVELOPE_BUCKETS = 4000
DEFAULT_DEADLINE = 50
# Online scores shown at the end of a replay: key of OnlineF1Score, label, unit
SCORE_ROWS = [
    ("score", "F1@D", ""),
    ("precision", "Precision", ""),
    ("recall", "Recall", ""),
    ("mean_delay", "Mean delay", "points"),
    ("false_alarms_per_10000", "False alarms", "per 10,000 points"),
    ("mean_localization_error", "Localization error", "points"),
]


@dataclass
class OnlineSession:
    """One user's detector and replay cursor; never shared between sessions."""

    data: TimeSeriesData
    info: DetectorInfo
    detector: Any
    params: dict
    channel: str
    signal: np.ndarray
    cursor: int = 0
    elapsed: float = 0.0
    error: str = ""
    token: int = 0
    changed: dict | None = None  # parameters that differ from what the demo starts with

    @classmethod
    def create(cls, data, info, params, channel="all"):
        if data is None:
            raise ValueError("Pick a series first.")
        if not info.is_online or not info.tags.get("fit_is_empty", False):
            raise ValueError("This detector does not support replay without a separate training series.")
        signal = data.signal
        if channel != "all":
            index = int(channel)
            if not 0 <= index < data.n_dims:
                raise ValueError("Choose a channel from the loaded series.")
            signal = signal[:, index : index + 1]
        if signal.shape[1] > 1 and not info.tags.get("capability:multivariate", False):
            raise ValueError("This detector is univariate. Select one channel.")
        if not len(signal) or not np.isfinite(signal).all():
            raise ValueError("Online replay requires a non-empty series of finite numeric values.")
        # A stream has no known final length. Never tune parameters using it.
        context = {"n_channels": signal.shape[1]}
        params = with_seed(info.cls, params)
        detector = instantiate_detector(info.cls, params)
        from tsseg.algorithms.param_schema import validate_params

        errors = validate_params(detector, data_ctx=context)
        if errors:
            raise ValueError("; ".join(errors))
        return cls(data, info, detector, params, str(channel), signal)

    @property
    def complete(self) -> bool:
        return self.cursor == self.data.length

    @property
    def events(self) -> np.ndarray:
        return self.detector.events_

    def advance(self, block_size: int) -> None:
        if self.error:
            raise ValueError("Reset the replay after an error.")
        if self.complete:
            return
        if isinstance(block_size, bool) or int(block_size) != block_size or not 1 <= block_size <= 1000:
            raise ValueError("Points per update must be an integer between 1 and 1000.")
        stop = min(self.cursor + int(block_size), self.data.length)
        start = perf_counter()
        try:
            block = self.signal[self.cursor : stop].astype(float, copy=True)
            self.detector.update(block, axis=0)
            self.cursor = stop
        except Exception as exc:
            self.error = str(exc)
            raise
        finally:
            self.elapsed += perf_counter() - start

    def advance_for(self, seconds: float, block_size: int = 256) -> None:
        """Ingest at least one block, then more until the stream ends or ``seconds`` have passed."""
        start = perf_counter()
        while not self.complete:
            self.advance(block_size)
            if perf_counter() - start >= seconds:
                break

    def event_frame(self) -> pd.DataFrame:
        events = self.events
        return pd.DataFrame(
            {
                "position": events["position"],
                "detection_time": events["detection_time"],
                "latency": events["detection_time"] - events["position"],
                "score": events["score"],
            },
            columns=EVENT_COLUMNS,
        )

    def evaluate(self, max_delay: int) -> dict[str, float]:
        if not self.complete:
            raise ValueError("Finish the replay before evaluating detection deadlines.")
        if not self.data.has_ground_truth:
            raise ValueError("This series has no ground truth labels.")
        from tsseg.metrics import OnlineF1Score

        return OnlineF1Score(max_delay=max_delay).compute(
            self.data.change_points or [], self.events, n_timepoints=self.cursor
        )

    def comparison_run(self) -> dict:
        if not self.complete or self.error:
            raise ValueError("Finish the replay before adding it to the runs.")
        changed = dict(self.changed or {})
        if self.channel != "all" and self.data.n_dims > 1:
            changed["channel"] = self.channel
        return {
            "name": f"{self.info.display_name or self.info.name} · online",
            "params": {
                **{k: str(v) for k, v in self.params.items()},
                "channel": self.channel,
            },
            "changed": changed,
            "pred_states": None,
            "pred_cps": self.events["position"].astype(int).tolist(),
            "task": "change_point_detection",
            "elapsed": self.elapsed,
            "online_events": self.event_frame().to_dict(orient="records"),
            "replay": self.replay(),
        }

    def replay(self) -> dict:
        """What identifies this replay among the runs."""
        return {"cls": self.info.cls.__name__, "params": self.params, "channel": self.channel}

    def threshold(self) -> float | None:
        """Threshold in use, when the detector sets it itself on the first points."""
        value = getattr(self.detector, "threshold_", None)
        return float(value) if value is not None and np.ndim(value) == 0 and np.isfinite(value) else None


# ============================================================================
# What the browser player receives
# ============================================================================


_tokens = itertools.count(int(time.time() * 1000))


def new_token() -> int:
    """Number of one replay. They increase: the player ignores what an earlier one still sends."""
    return next(_tokens)


def default_deadline(data: TimeSeriesData | None) -> int:
    """A fifth of the median true segment, in round points: a delay that is short for this series."""
    if data is None or not data.has_ground_truth or not data.change_points:
        return DEFAULT_DEADLINE
    segment = float(np.median(np.diff([0, *data.change_points, data.length])))
    return max(10, int(round(segment / 50)) * 10)


def same_replay(run: dict, replay: dict) -> bool:
    """Whether a run is this detector, on these channels, with these parameters."""
    return (run.get("replay") or {}) == replay


def same_alarms(events: np.ndarray, runs: list[dict], replay: dict) -> int | None:
    """Last run of this detector on these channels with other parameters, if it raised exactly these alarms."""
    now = [(int(e["position"]), int(e["detection_time"])) for e in events]
    for i in range(len(runs) - 1, -1, -1):
        other = runs[i].get("replay") or {}
        if (other.get("cls"), other.get("channel")) != (replay["cls"], replay["channel"]) or other == replay:
            continue
        rows = runs[i].get("online_events") or []
        return i if [(int(r["position"]), int(r["detection_time"])) for r in rows] == now else None
    return None


def _compact(values: np.ndarray) -> list:
    """About five significant digits at the scale of the series: small JSON, same picture."""
    scale = float(np.max(np.abs(values))) if values.size else 0.0
    decimals = int(min(8, max(0, 4 - math.floor(math.log10(scale))))) if scale > 0 else 0
    return np.round(values, decimals).tolist()


def selected_signal(data: TimeSeriesData, channel: str = "all") -> tuple[np.ndarray, list[str]]:
    """The channels a replay streams, with their labels."""
    if channel == "all":
        return data.signal, [f"Channel {i}" for i in range(data.n_dims)]
    index = int(channel)
    return data.signal[:, index : index + 1], [f"Channel {index}"]


def series_payload(data: TimeSeriesData | None, channel: str = "all") -> dict | None:
    """Raw values of the streamed channels (one envelope bucket per few points when long).

    ``lo`` and ``hi`` hold, per channel, the minimum and maximum of each bucket
    of ``step`` points; with ``step == 1`` they are the samples themselves and
    ``hi`` is omitted. ``truth`` lists the true change points, if any.
    """
    if data is None:
        return None
    try:
        signal, labels = selected_signal(data, channel)
    except (ValueError, TypeError):
        signal, labels = selected_signal(data, "0")
    n = len(signal)
    step = 1 if n <= DISPLAY_POINTS else math.ceil(n / ENVELOPE_BUCKETS)
    if step == 1:
        lo, hi = signal.T, None
    else:
        m = math.ceil(n / step)
        padded = np.concatenate([signal, np.repeat(signal[-1:], m * step - n, axis=0)])
        blocks = padded.reshape(m, step, -1)
        lo, hi = blocks.min(axis=1).T, blocks.max(axis=1).T
    return {
        "name": data.name,
        "n": n,
        "channels": labels,
        "step": step,
        "lo": [_compact(row) for row in lo],
        "hi": None if hi is None else [_compact(row) for row in hi],
        "truth": [int(c) for c in data.change_points or []] if data.has_ground_truth else None,
        "deadline": default_deadline(data),
    }


def evaluation_payload(session: OnlineSession, deadline: int) -> dict:
    """Online scores of a complete replay, or why there are none."""
    if not session.data.has_ground_truth:
        return {"deadline": deadline, "note": "This series has no ground truth labels: alarms cannot be scored."}
    try:
        scores = session.evaluate(deadline)
    except (ValueError, ImportError) as exc:
        return {"deadline": deadline, "note": str(exc)}
    rows = []
    for key, label, unit in SCORE_ROWS:
        value = scores.get(key, float("nan"))
        rows.append(
            {
                "label": label.replace("@D", f"@{deadline}"),
                "value": None if value is None or not np.isfinite(value) else round(float(value), 4),
                "unit": unit,
            }
        )
    return {"deadline": deadline, "rows": rows}


def stream_payload(
    session: OnlineSession | None,
    token: int,
    status: str,
    *,
    message: str = "",
    title: str = "",
    subtitle: str = "",
    params: str = "",
    note: str = "",
    autoplay: bool = False,
    evaluation: dict | None = None,
) -> dict:
    """State of a replay: ``idle`` (nothing computed), ``computing``, ``done``, ``stopped`` or ``error``.

    ``events`` holds ``[position, detection_time, score]`` for every alarm
    raised by the samples ingested so far (``frontier`` of them).
    """
    events = session.events if session is not None else np.empty(0)
    rows = []
    for event in events:
        score = float(event["score"])
        rows.append(
            [
                int(event["position"]),
                int(event["detection_time"]),
                float(f"{score:.4g}") if np.isfinite(score) else None,
            ]
        )
    return {
        "token": token,
        "status": status,
        "frontier": int(session.cursor) if session is not None else 0,
        "events": rows,
        "compute": round(session.elapsed, 3) if session is not None else 0.0,
        "message": message,
        "title": title,
        "subtitle": subtitle,
        "params": params,
        "note": note,
        "autoplay": autoplay,
        "evaluation": evaluation,
    }
