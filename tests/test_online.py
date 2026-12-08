"""Streaming guarantees, event semantics, and the app's replay lifecycle."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("tsseg.algorithms.base_online", reason="Online replay requires current tsseg main")

from tsseg.algorithms import FOCuSDetector  # noqa: E402
from tsseg.algorithms.base_online import BaseOnlineSegmenter, make_events  # noqa: E402

from src.algorithms import DetectorInfo, get_all_detectors  # noqa: E402
from src.data import TimeSeriesData  # noqa: E402
from src.online import CAUSAL, RAW, CausalNormalizer, OnlineSession  # noqa: E402
from src.plotting import make_online_figure  # noqa: E402


def info_for(cls):
    return DetectorInfo(cls.__name__, cls, "change_point_detection", tags=cls.get_class_tags())


@pytest.fixture
def data():
    rng = np.random.default_rng(10)
    labels = np.repeat([0, 1, 2], [100, 100, 100])
    signal = labels[:, None] * 5 + rng.normal(0, 0.2, (300, 1))
    return TimeSeriesData(signal, ground_truth=labels, name="Mean shifts")


class RecordingDetector(BaseOnlineSegmenter):
    _tags = {"capability:univariate": True, "capability:multivariate": True}
    _stream_attributes = ("blocks",)

    def __init__(self, axis=0):
        super().__init__(axis=axis)

    def _init_stream(self):
        self.blocks = []

    def _update(self, X):
        self.blocks.append(X.copy())
        return make_events([], [])

    def _finish_stream(self):
        raise AssertionError("Replay must never use batch finalization")


@pytest.mark.parametrize("normalization", [RAW, CAUSAL])
def test_replay_is_invariant_to_chunks_and_pause(data, normalization):
    logs = []
    for size in [1, 17, 250]:
        session = OnlineSession.create(data, info_for(FOCuSDetector), {}, normalization=normalization)
        session.running = True
        session.advance(size)
        session.running = False  # pause: no reset or data ingestion
        assert session.cursor == size
        session.running = True
        while not session.complete:
            session.advance(size)
        assert not session.running
        assert session.detector.n_seen_ == data.length
        assert len(session.events) >= 2
        logs.append(session.events.copy())
    for log in logs[1:]:
        np.testing.assert_array_equal(log, logs[0])


def test_updates_see_only_observed_samples_without_finalization(data):
    session = OnlineSession.create(data, info_for(RecordingDetector), {})
    session.advance(7)
    np.testing.assert_array_equal(np.concatenate(session.detector.blocks), data.signal[:7])
    session.advance(1000)
    assert session.cursor == data.length
    np.testing.assert_array_equal(np.concatenate(session.detector.blocks), data.signal)
    session.advance(1000)
    assert len(session.detector.blocks) == 2


def test_normalization_uses_only_prefix_and_is_chunk_independent():
    X = np.array([[2, 10], [4, 10], [8, 10], [10000, -4000]], dtype=float)
    full = CausalNormalizer().transform(X)
    normalizer = CausalNormalizer()
    split = np.concatenate([normalizer.transform(X[:2]), normalizer.transform(X[2:])])
    np.testing.assert_array_equal(full, split)
    for i in range(len(X)):
        prefix = X[: i + 1]
        scale = prefix.std(axis=0)
        expected = (X[i] - prefix.mean(axis=0)) / np.where(scale > 1e-12, scale, 1)
        np.testing.assert_allclose(full[i], expected)


def test_sessions_and_reset_do_not_share_detector_state(data):
    first = OnlineSession.create(data, info_for(FOCuSDetector), {})
    first.advance(200)
    second = OnlineSession.create(data, info_for(FOCuSDetector), {})
    assert second.cursor == 0 and len(second.events) == 0
    assert first.detector is not second.detector
    second.advance(10)
    assert first.cursor == 200


def test_channel_selection_and_capability_checks():
    data = TimeSeriesData(np.arange(60, dtype=float).reshape(20, 3))
    info = info_for(FOCuSDetector)
    with pytest.raises(ValueError, match="univariate"):
        OnlineSession.create(data, info, {})
    session = OnlineSession.create(data, info, {}, channel="2")
    np.testing.assert_array_equal(session.signal, data.signal[:, 2:3])
    with pytest.raises(ValueError, match="channel"):
        OnlineSession.create(data, info, {}, channel="3")


def test_parameters_are_validated_without_silent_clamping(data):
    with pytest.raises(ValueError, match="sigma"):
        OnlineSession.create(data, info_for(FOCuSDetector), {"sigma": -1})
    with pytest.raises(ValueError, match="Pick a series"):
        OnlineSession.create(None, info_for(FOCuSDetector), {})


def test_failed_update_stops_playback_and_requires_reset(data):
    class Broken(RecordingDetector):
        def _update(self, X):
            raise ValueError("bad update")

    session = OnlineSession.create(data, info_for(Broken), {})
    session.running = True
    with pytest.raises(ValueError, match="bad update"):
        session.advance(10)
    assert not session.running and session.error
    with pytest.raises(ValueError, match="Reset"):
        session.advance(10)


def test_evaluation_uses_alarm_time_and_keeps_localization_separate(data):
    session = OnlineSession.create(data, info_for(FOCuSDetector), {})
    with pytest.raises(ValueError, match="Finish"):
        session.evaluate(10)
    session.advance(1000)
    session.detector.events_ = make_events([98, 199], [105, 230], [2, 3])
    scores = session.evaluate(10)
    assert scores["score"] == 0.5
    assert scores["mean_delay"] == 5  # true change at 100
    assert scores["mean_localization_error"] == 2
    assert session.event_frame()["latency"].tolist() == [7, 31]
    assert session.comparison_run()["pred_cps"] == [98, 199]
    assert session.comparison_run()["online_events"][0]["detection_time"] == 105


def test_plot_contains_only_observed_signal_and_events(data):
    session = OnlineSession.create(data, info_for(FOCuSDetector), {})
    session.advance(117)
    figure = make_online_figure(session.signal[: session.cursor], session.events, [100])
    for trace in figure.data:
        assert all(x < session.cursor for x in trace.x if x is not None)
    assert max(figure.data[0].x) == 116
    assert any(trace.name == "Alarm time" for trace in figure.data)
    empty = make_online_figure(data.signal[:0], make_events([], []))
    assert len(empty.data[0].x) == 0


def test_online_discovery_inherits_tags_and_stays_out_of_batch_menu():
    from app import _get_detector_choices

    detectors = get_all_detectors()
    online = {name: info for name, info in detectors.items() if info.is_online}
    assert {"FOCuS", "BOCDOnline", "ChangeFinderOnline", "ClaSS", "FLOSS"} <= set(online)
    assert all(info.detector_type == "change_point_detection" for info in online.values())
    assert not set(online) & {name for _, name in _get_detector_choices("Change Point Detection")}


@pytest.mark.parametrize(
    "name,params",
    [
        ("BOCDOnline", {}),
        ("ChangeFinderOnline", {}),
        ("ClaSS", {"window_size": 8, "n_warmup": 120, "sliding_window_size": 200}),
        ("FLOSS", {"window_size": 5, "sliding_window_size": 80}),
    ],
)
def test_available_online_detectors_complete_replay(data, name, params):
    info = get_all_detectors().get(name)
    if info is None or not info.is_available:
        pytest.skip(f"{name} optional dependency not installed")
    session = OnlineSession.create(data, info, params, channel="0")
    session.advance(127)
    session.advance(1000)
    assert session.complete
    assert all(0 < e["position"] <= e["detection_time"] < data.length for e in session.events)
    assert session.comparison_run()["pred_cps"] == session.events["position"].tolist()
