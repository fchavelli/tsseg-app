"""The exported scripts repeat the runs of the demo, results and scores."""

from __future__ import annotations

import contextlib
import io
import re
import zipfile

import numpy as np
import pytest

from src.algorithms import get_all_detectors
from src.data import TimeSeriesData, generate_synthetic_series, load_csv, load_mocap_dataset
from src.online import CAUSAL, RAW, OnlineSession
from src.scoring import score_runs
from src.snippet import python_script, with_seed, write_download
from src.workbench_ui import make_run

CPD = ["F1 Score", "Covering", "Bidirectional Covering", "Gaussian F1"]
SD = ["Adjusted Rand Index", "Weighted ARI", "State Matching Score"]


@pytest.fixture(scope="module")
def detectors():
    return get_all_detectors()


@pytest.fixture(scope="module")
def series():
    return generate_synthetic_series(length=300, n_segments=3, n_dims=2, pattern="constant", random_state=4)


def execute(data, script, tmp_path):
    """Run the downloaded file, away from the app."""
    download = write_download(data, script)
    if download.endswith(".zip"):
        zipfile.ZipFile(download).extractall(tmp_path)
        download = tmp_path / "tsseg_run" / "tsseg_run.py"
    source = open(download, encoding="utf-8").read()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(source, str(download), "exec"), {"__file__": str(download)})
    return printed.getvalue()


def printed_scores(text):
    return {name: float(value) for name, value in re.findall(r"^([\w ]+): (-?[\d.]+|nan)$", text, re.M)}


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("Pelt", {"model": "l2", "penalty": 5.0, "pen_scale": "bic", "min_size": 5, "jump": 1}),
        ("GaussianHMM", {"n_states": 3, "n_init": 2}),  # its seed is not a field of the demo
        ("ICID", {}),  # draws from NumPy's global generator
    ],
)
def test_script_repeats_a_workbench_run(name, params, detectors, series, tmp_path):
    run = make_run(detectors[name], params, series)
    text = execute(series, python_script(series, run, cpd_metrics=CPD, sd_metrics=SD, margin=7), tmp_path)
    assert "Same change points as in the demo: True" in text
    _, scores, _ = score_runs(series, [run], CPD, SD, margin=7)
    shown = {k: v for k, v in scores.iloc[0].items() if k != "Algorithm" and v is not None}
    assert len(shown) == (7 if name == "GaussianHMM" else 4)
    assert {k: printed_scores(text)[k] for k in shown} == pytest.approx(shown, abs=1e-4)


@pytest.mark.parametrize("normalization", [RAW, CAUSAL])
def test_script_repeats_a_replay(normalization, detectors, series, tmp_path):
    params = {"n_calibration": 0, "sigma": 0.1 if normalization == RAW else 1.0}
    session = OnlineSession.create(series, detectors["FOCuS"], params, "1", normalization)
    while not session.complete:
        session.advance(37)
    assert len(session.events)
    text = execute(series, python_script(series, session.comparison_run(), max_delay=40), tmp_path)
    assert "Same alarms as in the demo: True" in text
    expected = {k: v for k, v in session.evaluate(40).items() if np.isfinite(v)}
    assert {k: printed_scores(text)[k] for k in expected} == pytest.approx(expected, abs=1e-4)


def test_script_of_an_unlabelled_upload(detectors, tmp_path):
    path = tmp_path / "upload.csv"
    path.write_text("a,b\n" + "".join(f"{(i >= 50) + 0.1 * (i % 3)},{1 / (i + 3)}\n" for i in range(100)))
    data = load_csv(str(path))
    run = make_run(detectors["Pelt"], {"model": "l2", "penalty": 3.0}, data)
    script = python_script(data, run, cpd_metrics=CPD)
    assert "tsseg.metrics" not in script and "Scores" not in script
    assert "Same change points as in the demo: True" in execute(data, script, tmp_path)
    values = np.loadtxt(tmp_path / "tsseg_run" / "series.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(values, data.signal)  # full precision


def test_script_pins_its_environment(detectors):
    data = load_mocap_dataset(3)
    run = make_run(detectors["Pelt"], {"model": "l2", "penalty": 50.0}, data)
    script = python_script(data, run, cpd_metrics=["F1 Score"])
    assert "load_mocap(trial=3" in script and write_download(data, script).endswith("tsseg_run.py")
    header = script[script.index("# dependencies = [") : script.index("# ///\n\n")]
    pinned = re.findall(r'^#     "(.+)",$', header, re.M)
    assert re.fullmatch(r"tsseg(==[\w.]+| @ git\+https://\S+@[0-9a-f]{40})", pinned[0])
    names = [pin.split("==")[0] for pin in pinned[1:]]
    assert names[:5] == ["numpy", "scipy", "scikit-learn", "pandas", "statsmodels"]
    assert all("+" not in pin for pin in pinned[1:])


def test_git_installation_pins_the_commit(monkeypatch):
    import importlib.metadata

    from src import snippet

    class Installed:
        def read_text(self, name):
            return '{"url": "https://github.com/fchavelli/tsseg.git", "vcs_info": {"commit_id": "abc123"}}'

    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: Installed())
    assert snippet.tsseg_requirement(["torch"]) == "tsseg[torch] @ git+https://github.com/fchavelli/tsseg.git@abc123"


def test_seed_is_drawn_only_when_missing(detectors):
    hmm = detectors["GaussianHMM"].cls
    assert with_seed(hmm, {}, 7) == {"random_state": 7}
    assert with_seed(hmm, {"random_state": 0}, 7) == {"random_state": 0}
    assert with_seed(detectors["Beast"].cls, {"mcmc_seed": 0}, 7) == {"mcmc_seed": 7}
    assert with_seed(detectors["Pelt"].cls, {"penalty": 1.0}, 7) == {"penalty": 1.0}


def test_text_of_the_user_stays_a_value(detectors, series):
    """A parameter field holds free text: it must not become code."""
    text = 'l2")\nimport os  # "'
    run = {
        "name": "PELT",
        "task": "change_point_detection",
        "pred_cps": [],
        "replay": {"cls": "PeltDetector", "params": {"model": text, "penalty": float("nan")}, "numpy_seed": None},
    }
    script = python_script(series, run)
    assert f"model={text!r}" in script and 'penalty=float("nan")' in script
    assert not re.search(r"^import os", script, re.M)
    compile(script, "script", "exec")


def test_long_results_are_only_counted(series):
    replay = {"cls": "PeltDetector", "params": {}, "numpy_seed": None}
    data = TimeSeriesData(np.zeros((1000, 1)))
    run = {"name": "PELT", "task": "change_point_detection", "pred_cps": list(range(1, 900)), "replay": replay}
    assert "len(changes) == 899" in python_script(data, run)
