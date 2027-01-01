"""Streaming guarantees, event semantics, and the app's replay lifecycle."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("tsseg.algorithms.base_online", reason="Online replay requires current tsseg main")

from tsseg.algorithms import FOCuSDetector  # noqa: E402
from tsseg.algorithms.base_online import BaseOnlineSegmenter, make_events  # noqa: E402

from src.algorithms import DetectorInfo, get_all_detectors  # noqa: E402
from src.data import TimeSeriesData  # noqa: E402
from src.online import (  # noqa: E402
    OnlineSession,
    default_deadline,
    evaluation_payload,
    new_token,
    same_alarms,
    same_replay,
    series_payload,
    stream_payload,
)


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


def test_replay_is_invariant_to_chunks(data):
    # FOCuS calibrates its threshold on the first 300 points by default, the whole
    # fixture: the fixed threshold lets it alarm at the changes (100 and 200)
    params = {"n_calibration": 0}
    logs = []
    for size in [1, 17, 250]:
        session = OnlineSession.create(data, info_for(FOCuSDetector), params)
        session.advance(size)
        assert session.cursor == size
        while not session.complete:
            session.advance(size)
        assert session.detector.n_seen_ == data.length
        assert len(session.events) >= 2
        logs.append(session.events.copy())
    # the app ingests the stream in time slices: same alarms, same detection times
    sliced = OnlineSession.create(data, info_for(FOCuSDetector), params)
    while not sliced.complete:
        sliced.advance_for(0.0, block_size=40)  # one block per call
    logs.append(sliced.events.copy())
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


def test_sessions_and_reset_do_not_share_detector_state(data):
    first = OnlineSession.create(data, info_for(FOCuSDetector), {})
    first.advance(200)
    second = OnlineSession.create(data, info_for(FOCuSDetector), {})
    assert second.cursor == 0 and len(second.events) == 0
    assert first.detector is not second.detector
    second.advance(10)
    assert first.cursor == 200


class UnivariateRecorder(RecordingDetector):
    _tags = {"capability:univariate": True, "capability:multivariate": False}


def test_channel_selection_and_capability_checks():
    # FOCuS takes several channels since tsseg 0.5.1 (MD-FOCuS): a test detector stays univariate
    data = TimeSeriesData(np.arange(60, dtype=float).reshape(20, 3))
    info = info_for(UnivariateRecorder)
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
    with pytest.raises(ValueError, match="bad update"):
        session.advance_for(1.0)
    assert session.error and session.cursor == 0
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


def test_player_series_is_compact_and_envelopes_long_series(data):
    payload = series_payload(data, "all")
    assert payload["n"] == 300 and payload["step"] == 1 and payload["hi"] is None
    assert payload["truth"] == [100, 200]
    np.testing.assert_allclose(payload["lo"][0], data.signal[:, 0], atol=1e-3)
    assert series_payload(None) is None

    rng = np.random.default_rng(0)
    long = TimeSeriesData(rng.normal(size=(20_003, 2)), name="Long")
    payload = series_payload(long, "1")
    step = payload["step"]
    assert step > 1 and payload["channels"] == ["Channel 1"] and payload["truth"] is None
    lo, hi = np.array(payload["lo"][0]), np.array(payload["hi"][0])
    assert len(lo) == len(hi) == -(-long.length // step)
    # each bucket holds the minimum and maximum of its points (rounded for JSON)
    first = long.signal[:step, 1]
    assert lo[0] == pytest.approx(first.min(), abs=1e-3) and hi[0] == pytest.approx(first.max(), abs=1e-3)
    assert (lo <= hi).all()


def test_player_stream_reports_alarms_and_scores(data):
    idle = stream_payload(None, 1, "idle", title="FOCuS")
    assert idle["events"] == [] and idle["frontier"] == 0 and idle["title"] == "FOCuS"
    session = OnlineSession.create(data, info_for(FOCuSDetector), {})
    session.advance(150)
    payload = stream_payload(session, 2, "computing")
    assert payload["frontier"] == 150 and payload["token"] == 2
    assert all(p <= d < 150 for p, d, _ in payload["events"])
    session.advance(1000)
    session.detector.events_ = make_events([98, 199], [105, 230], [2.0, np.nan])
    payload = stream_payload(session, 2, "done", evaluation=evaluation_payload(session, 10))
    assert payload["events"] == [[98, 105, 2.0], [199, 230, None]]
    rows = {row["label"]: row["value"] for row in payload["evaluation"]["rows"]}
    assert rows["F1@10"] == 0.5 and rows["Mean delay"] == 5
    unlabelled = OnlineSession.create(TimeSeriesData(data.signal), info_for(FOCuSDetector), {})
    unlabelled.advance(1000)
    assert "no ground truth" in evaluation_payload(unlabelled, 10)["note"]


def test_player_template_is_static_and_script_parses():
    import shutil
    import subprocess

    from src.online_ui import PLAYER_HTML, PLAYER_JS

    # gr.HTML fills ${...} and {{...}} from props: the player template must hold none
    assert "${" not in PLAYER_HTML and "{{" not in PLAYER_HTML
    for selector in [
        "tsp-play",
        "tsp-end",
        "tsp-scrub",
        "tsp-rows-body",
        "tsp-kpis",
        "tsp-params",
        "tsp-note",
        "tsp-deadline",
    ]:
        assert selector in PLAYER_HTML and selector in PLAYER_JS
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    body = "new Function('element', 'trigger', 'props', require('fs').readFileSync(0, 'utf8'))"
    subprocess.run([node, "-e", body], input=PLAYER_JS, text=True, check=True)


def test_a_stream_uses_every_channel_by_default(data):
    from src.online_ui import channel_choices, describe

    info = info_for(FOCuSDetector)
    assert channel_choices(data, info) == ([("Channel 0", "0")], "0")
    assert describe(info, data, "all")["subtitle"].endswith("1 channel")
    wide = TimeSeriesData(np.zeros((50, 3)), name="Wide")
    choices, value = channel_choices(wide, info)
    assert value == "all" and choices[0] == ("All 3 channels", "all") and len(choices) == 4
    assert describe(info, wide, "all")["subtitle"].endswith("all 3 channels")
    wide.signal[:, 2] = np.arange(50)  # a detector of one channel starts on the most active one
    choices, value = channel_choices(wide, info_for(UnivariateRecorder))
    assert value == "2" and "all" not in dict(choices).values()


def test_deadline_follows_the_length_of_the_segments(data):
    assert default_deadline(data) == 20  # segments of 100
    assert default_deadline(TimeSeriesData(data.signal)) == 50
    long = TimeSeriesData(np.zeros((4000, 1)), ground_truth=np.repeat([0, 1, 2, 3], 1000))
    assert series_payload(long)["deadline"] == default_deadline(long) == 200


def test_replays_are_numbered_in_order():
    first, second = new_token(), new_token()
    assert first < second < 2**53  # exact in the browser


def test_a_run_shows_what_was_changed_and_what_it_did(data):
    from src.online_presets import apply_preset
    from src.online_ui import changed_params, outcome_note
    from src.params import get_param_info
    from src.scoring import score_runs

    info = info_for(FOCuSDetector)
    first, others = apply_preset("no preset", get_param_info(FOCuSDetector, data_ctx={"n_channels": 1}))
    start = {p["name"]: p["default"] for p in first + others}
    assert changed_params(first + others, start) == {}
    assert changed_params(first + others, {**start, "threshold": 3.0}) == {"threshold": 3.0}

    runs = []
    for changed in ({}, {"threshold": 21.0}):
        session = OnlineSession.create(data, info, {"n_calibration": 0, **changed})
        session.changed = changed
        session.advance(1000)
        session.detector.events_ = make_events([98, 199], [105, 230], [2, 3])
        if runs:
            assert "Exactly the alarms of run 1" in outcome_note(session, data, runs)
            assert "deadline D = 5" in outcome_note(session, data, runs, deadline=5)  # latencies 7 and 31
            assert "deadline" not in outcome_note(session, data, runs, deadline=100)
            assert same_alarms(session.events, runs, {**session.replay(), "channel": "0"}) is None  # other channels
            again = runs[0]["replay"]
            assert same_replay(runs[0], again) and same_alarms(session.events, runs, again) is None  # nothing changed
        runs.append(session.comparison_run())
    table, _, _ = score_runs(data, runs, ["Covering"], [])
    assert table["Parameters"].tolist() == ["defaults of the demo", "threshold=21.0"]


def test_presets_name_real_parameters():
    from src.online_presets import ONLINE_PRESETS, apply_preset, start_values
    from src.params import get_param_info, validate_params_for_detector

    detectors = get_all_detectors()
    for name, own in ONLINE_PRESETS.items():
        assert name in detectors and detectors[name].is_online, name
        if not detectors[name].is_available:
            continue
        cls = detectors[name].cls
        known = {p["name"] for p in get_param_info(cls, data_ctx={"n_channels": 4})}
        assert set(own) <= {"values", "mocap", "show", "help", "note"}, name
        named = [own.get(key, {}) for key in ("values", "mocap", "show", "help")]
        assert {param for part in named for param in part} <= known, name
        for mocap in (False, True):
            values = start_values(name, mocap)
            _, _, errors = validate_params_for_detector(cls, values, data_ctx={"n_channels": 4})
            assert not errors, (name, errors)
            fields = sum(apply_preset(name, get_param_info(cls, data_ctx={"n_channels": 4}), mocap), [])
            assert {p["name"] for p in fields} == known
            start = {p["name"]: p["default"] for p in fields}
            assert start.items() >= values.items()
            assert start.get("random_state", 0) == 0  # two runs differ by their parameters only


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
