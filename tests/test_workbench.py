"""The Workbench: series from the rail, the runs on the canvas and in the table."""

from __future__ import annotations

import numpy as np
import pytest

from src.data import TimeSeriesData, load_mocap_dataset

TRUTH = np.array([0] * 40 + [1] * 30 + [0] * 30)
HMM = {"name": "HMM", "pred_states": TRUTH.tolist(), "pred_cps": [40, 70], "task": "state_detection", "elapsed": 0.5}
PELT = {"name": "PELT", "pred_states": None, "pred_cps": [38], "task": "change_point_detection", "elapsed": 0.01}


def synthetic(**overrides):
    controls = dict(
        source="Synthetic",
        length=200,
        segments=4,
        dims=1,
        pattern="constant",
        recurring=False,
        min_seg=20,
        noise=0.1,
        continuous=False,
        seed=0,
        trial=0,
        file=None,
        sep=",",
        header=True,
        label="",
    )
    controls.update(overrides)
    return list(controls.values())


@pytest.fixture(scope="module")
def ui():
    from app import create_app

    return create_app()


def fn(ui, name):
    return next(item.fn for item in ui.fns.values() if item.fn and item.fn.__name__ == name)


def test_series_of_the_rail(tmp_path):
    from src.workbench_ui import make_series

    data, min_seg = make_series(*synthetic(segments=12, min_seg=50))
    assert data.length == 200 and data.n_dims == 1
    assert min_seg == 16  # 200 points cannot hold 12 segments of 50
    assert make_series(*synthetic(source="Upload CSV")) == (None, 20)

    path = tmp_path / "series.csv"
    path.write_text("a;b;state\n" + "".join(f"{i};{-i};{int(i >= 5)}\n" for i in range(10)))
    data, _ = make_series(*synthetic(source="Upload CSV", file=str(path), sep=";"))
    assert data.signal.shape == (10, 2) and data.change_points == [5]

    mocap, _ = make_series(*synthetic(source="Sample dataset", trial=3))
    assert "trial 3" in mocap.name and mocap.has_ground_truth


def test_menu_above_the_canvas_follows_the_runs():
    from src.workbench_ui import NONE, _valid_band, band_choices
    from src.workbench_ui import TRUTH as GT

    data = TimeSeriesData(signal=np.zeros((100, 1)), ground_truth=TRUTH)
    assert [v for _, v in band_choices(data, [HMM, PELT])] == [GT, "0", "1", NONE]
    assert _valid_band("1", data, [HMM, PELT]) == "1"
    assert _valid_band("1", data, [HMM]) == GT  # that run was removed
    unlabelled = TimeSeriesData(signal=np.zeros((100, 1)))
    assert [v for _, v in band_choices(unlabelled, [])] == [NONE]
    assert _valid_band(GT, unlabelled, []) == NONE


def test_table_as_shown():
    from src.scoring import score_runs
    from src.workbench_ui import display_table

    data = TimeSeriesData(signal=np.zeros((100, 1)), ground_truth=TRUTH)
    table, _, _ = score_runs(data, [HMM, PELT], ["Covering"], ["Adjusted Rand Index"])
    shown = display_table(table)
    assert shown["ARI"].tolist() == ["1.000", "–"]
    assert shown["States"].tolist() == ["2", "–"]
    assert shown["Time (s)"].tolist() == ["0.50", "0.01"]


def test_runs_reach_the_canvas_and_the_table(ui):
    data = TimeSeriesData(signal=np.random.default_rng(0).normal(size=(100, 2)), ground_truth=TRUTH)
    refresh = fn(ui, "refresh")
    head, band, fig, runs_head, table, chart, sms, sms_chart, export, script = refresh(
        data, [HMM, PELT], "1", ["F1 Score"], ["State Matching Score"], 5
    )
    assert "100 points" in head and "2 channels" in head
    assert band["value"] == "1" and len(band["choices"]) == 4
    assert list(fig.layout.yaxis2.ticktext[2].split(">")[1].split("<")[:1]) == ["2. PELT"]
    assert "<b" in fig.layout.yaxis2.ticktext[2]  # the run colouring the series
    assert table["visible"] and table["value"]["SMS"].tolist() == ["1.000", "–"]
    assert chart is not None and sms is not None and not export["visible"] and not script["visible"]

    empty = refresh(data, [], "1", ["F1 Score"], [], 5)
    assert empty[1]["value"] == "truth" and not empty[4]["visible"]


def test_removing_and_loading_reset_the_runs(ui):
    remove_run = fn(ui, "remove_run")
    runs, band = remove_run([HMM, PELT], "0")
    assert runs == [PELT] and band == "truth"

    load_series = fn(ui, "load_series")
    data, ctx, runs, message, min_seg = load_series(*synthetic(segments=12, min_seg=50), [HMM])
    assert data.length == 200 and ctx["n_samples"] == 200
    assert runs == [] and message == ""
    assert min_seg["value"] == 16 and min_seg["maximum"] == 16
    # a CSV source without a file keeps the current series
    kept = load_series(*synthetic(source="Upload CSV"), [HMM])
    assert "Upload a CSV" in kept[3]


def test_python_script_of_the_selected_run(ui):
    data = TimeSeriesData(signal=np.random.default_rng(0).normal(size=(100, 2)), ground_truth=TRUTH)
    replay = {"cls": "PeltDetector", "params": {"penalty": 2.0}, "numpy_seed": None}
    runs = [{**PELT, "replay": replay}, {**PELT, "replay": {**replay, "params": {"penalty": 9.0}}}]
    scripts = [item.fn for item in ui.fns.values() if item.fn and item.fn.__name__ == "export_script"]
    export_script = next(f for f in scripts if "workbench" in f.__module__)
    assert not export_script(data, [], "truth", [], [], 5)["visible"]
    for band, label in (("0", "1. PELT"), ("truth", "2. PELT")):  # no selection: the last run
        update = export_script(data, runs, band, ["Covering"], [], 5)
        assert update["visible"] and update["label"].endswith(label) and update["value"].endswith(".zip")


def test_online_parameters_do_not_read_the_channel_menu(ui):
    """A new series updates the menu while the fields render: its previous value would be refused."""
    renders = [item for item in ui.fns.values() if item.fn and item.fn.__name__ == "apply"]
    assert renders
    assert "Channels" not in {getattr(component, "label", None) for item in renders for component in item.inputs}


def test_form_of_the_online_parameters():
    from src.online_ui import stream_form

    series = TimeSeriesData(signal=np.zeros((10, 4)))
    assert stream_form(series, "MSSA", "all") == ("MSSA", 4, False)
    assert stream_form(series, "MSSA", "2") == ("MSSA", 1, False)
    assert stream_form(None, "MSSA", None) == ("MSSA", 1, False)
    # the values chosen on MoCap are only for these trials
    assert stream_form(load_mocap_dataset(0), "MSSA", "all") == ("MSSA", 4, True)


def test_online_is_a_mode_of_the_workbench(ui):
    from src.workbench_ui import ONLINE, show_mode

    # hidden, not removed: a replay is still there when one comes back to it
    assert ["ts-off" in u["elem_classes"] for u in show_mode(ONLINE)] == [True, True, False, False]
    assert ["ts-off" in u["elem_classes"] for u in show_mode("State Detection")] == [False, False, True, True]
    labels = [getattr(block, "label", None) for block in ui.blocks.values() if type(block).__name__ == "Tab"]
    assert "Workbench" in labels and "Online" not in labels
    buttons = [block.value for block in ui.blocks.values() if type(block).__name__ == "Button"]
    assert any(str(value).startswith("Stop") for value in buttons)


def test_parameter_panels_render_one_at_a_time(ui):
    # Two overlapping renders would each keep their listeners: one click on Run, two runs
    renders = [fn for fn in ui.fns.values() if fn.renderable is not None]
    assert len(renders) == 2
    assert {fn.concurrency_limit for fn in renders} == {1}
