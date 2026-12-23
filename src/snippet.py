"""Python scripts that repeat a run of the demo outside the app.

The script loads the same series, prepares it as the app does, builds the
detector with the parameters and the seed of the run, calls the same metrics,
and says whether it finds the result shown in the demo. Its header (PEP 723)
pins the installed tsseg and its numerical dependencies: ``uv run`` recreates
the environment from the file alone.

A run holds what the script needs under ``"replay"``: the class, the typed
parameters, and either the seed of NumPy's generator (``numpy_seed``) or the
settings of the stream (``channel``, ``normalization``).
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import math
import platform
import random
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .data import TimeSeriesData
from .metrics import CPD_METRICS, STATE_METRICS

SCRIPT_NAME = "tsseg_run.py"
SERIES_NAME = "series.csv"
# Longer results are only counted in the script
MAX_EXPECTED = 200
SEED_PARAMETERS = ("random_state", "seed", "mcmc_seed")
# Modules that can change the numbers, whatever the detector (numba when installed)
NUMERICAL_MODULES = ("numpy", "scipy", "sklearn", "pandas", "statsmodels", "numba")
PACKAGES = {"sklearn": "scikit-learn"}  # where the package is not named as its module

CAUSAL_FUNCTION = '''def causal_zscore(X):
    """Standardise each point with the mean and spread of the points up to it."""
    out, mean, m2 = np.empty_like(X), np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for i, x in enumerate(X):
        delta = x - mean
        mean = mean + delta / (i + 1)
        m2 = m2 + delta * (x - mean)
        scale = np.sqrt(np.maximum(m2 / (i + 1), 0))
        out[i] = (x - mean) / np.where(scale > 1e-12, scale, 1.0)
    return out'''


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------


def with_seed(cls: type, params: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    """Give a seed to a detector that would draw one, so that the run can be repeated."""
    accepted = inspect.signature(cls.__init__).parameters
    name = next((n for n in SEED_PARAMETERS if n in accepted), None)
    # Rbeast reads 0 as "draw a seed"
    if name is None or not (params.get(name) is None or (name == "mcmc_seed" and params[name] == 0)):
        return params
    return {**params, name: new_seed() if seed is None else seed}


def new_seed() -> int:
    return random.randint(1, 99_999)


def run_with_numpy_seed(fn: Callable[[], Any], seed: int) -> tuple[Any, bool]:
    """Call ``fn`` with NumPy's global generator seeded; tell whether ``fn`` used it.

    A few detectors (HDP-HSMM, iCID) draw from this generator and have no seed
    of their own.
    """
    np.random.seed(seed)
    before = np.random.get_state()
    result = fn()
    after = np.random.get_state()
    return result, before[2:] != after[2:] or not np.array_equal(before[1], after[1])


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def tsseg_requirement(extras: Sequence[str] = ()) -> str:
    """The installed tsseg: its commit when it was installed from Git, else its version."""
    import tsseg

    name = "tsseg" + (f"[{','.join(extras)}]" if extras else "")
    try:
        origin = json.loads(importlib.metadata.distribution("tsseg").read_text("direct_url.json") or "{}")
    except importlib.metadata.PackageNotFoundError:
        origin = {}
    commit = origin.get("vcs_info", {}).get("commit_id")
    return f"{name} @ git+{origin['url']}@{commit}" if commit else f"{name}=={tsseg.__version__}"


def requirements(cls: type) -> list[str]:
    """What the script needs, with the versions installed here."""
    from tsseg.algorithms._dependencies import EXTRAS

    from .taxonomy import _extras_of

    modules = cls.get_class_tag("python_dependencies", None) or []
    modules = [modules] if isinstance(modules, str) else list(modules)
    pins = []
    for module in dict.fromkeys([*NUMERICAL_MODULES, *modules]):
        name = PACKAGES.get(module, module)
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:  # numba is optional
            continue
        pins.append(f"{name}=={version.split('+')[0]}")  # "2.9.1+cpu" is not on PyPI
    return [tsseg_requirement(_extras_of(modules, EXTRAS)), *pins]


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------


def _literal(value: Any) -> str:
    """Python source of a parameter value."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return f'float("{value}")'
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return repr(value)


def _call(name: str, params: dict[str, Any]) -> str:
    """``name(a=1, b=2)``, one argument per line when it is long."""
    arguments = [f"{key}={_literal(value)}" for key, value in params.items()]
    line = f"{name}({', '.join(arguments)})"
    return line if len(line) <= 76 else f"{name}(\n    " + ",\n    ".join(arguments) + ",\n)"


def _compare(name: str, items: Sequence, what: str) -> str:
    """Compare the variable ``name`` with the result of the demo."""
    if len(items) > MAX_EXPECTED:
        return f'print("As many {what} as in the demo:", len({name}) == {len(items)})'
    lines = [""]
    for item in items:
        if len(lines[-1]) + len(str(item)) > 80:
            lines.append("")
        lines[-1] += f"{item}, "
    if len(lines) == 1:
        values = f"[{lines[0].removesuffix(', ')}]"
    else:
        values = "[\n" + "".join(f"    {line.rstrip()}\n" for line in lines) + "]"
    return f'demo = {values}\nprint("Same {what} as in the demo:", {name} == demo)'


def _metric_lines(registry: dict, names: Sequence[str], margin: int, call: str) -> list[str]:
    lines = []
    for name in names:
        params = {k: v for k, v in registry[name]["default_params"].items() if k != "convert_labels_to_segments"}
        if name == "F1 Score":
            params["margin"] = int(margin)
        metric = _call(registry[name]["class"].__name__, params)
        lines.append(f"print(f\"{name}: {{{metric}.compute({call})['score']:.4f}}\")")
    return lines


def python_script(
    data: TimeSeriesData,
    run: dict,
    *,
    cpd_metrics: Sequence[str] = (),
    sd_metrics: Sequence[str] = (),
    margin: int = 5,
    max_delay: int | None = None,
) -> str:
    """Source of the script that repeats ``run`` on ``data``.

    ``max_delay`` scores the alarms of a stream with ``OnlineF1Score``. Without
    ground truth, the script computes no score.
    """
    import tsseg.algorithms as algorithms

    from .online import CAUSAL

    replay = run["replay"]
    cls_name = replay["cls"]
    stream = "channel" in replay
    states = run["task"] == "state_detection"
    if not data.has_ground_truth:
        cpd_metrics, sd_metrics, max_delay = [], [], None
    sd_metrics = sd_metrics if states else []
    causal = stream and replay["normalization"] == CAUSAL

    metrics = {CPD_METRICS[m]["class"].__name__ for m in cpd_metrics}
    metrics |= {STATE_METRICS[m]["class"].__name__ for m in sd_metrics}
    if max_delay is not None:
        metrics.add("OnlineF1Score")

    pins = "\n".join(f'#     "{pin}",' for pin in requirements(getattr(algorithms, cls_name)))
    python = ".".join(platform.python_version_tuple()[:2])
    out = [
        f"# {run['name']} on: {data.name}. A run of the tsseg demo.\n"
        "#\n"
        f"# uv run {SCRIPT_NAME}    installs the versions below in a separate environment\n"
        f"# python {SCRIPT_NAME}    uses the packages already installed\n"
        "#\n"
        "# /// script\n"
        f'# requires-python = "=={python}.*"\n'
        f"# dependencies = [\n{pins}\n# ]\n"
        "# ///"
    ]

    mocap = data.mocap_trial is not None
    imports = ["import numpy as np", "", f"from tsseg.algorithms import {cls_name}"]
    if not mocap:
        imports[:0] = ["from pathlib import Path", ""]
    else:
        imports.append("from tsseg.data.datasets import load_mocap")
    if metrics:
        names = ", ".join(sorted(metrics))
        if len(names) > 60:
            names = "(\n    " + names.replace(", ", ",\n    ") + ",\n)"
        imports.append(f"from tsseg.metrics import {names}")
    out.append("\n".join(imports))
    if causal:
        out.append(f"\n{CAUSAL_FUNCTION}\n")

    if mocap:
        out.append(f"X, y = load_mocap(trial={data.mocap_trial}, return_X_y=True)\nX = np.asarray(X, dtype=float)")
    else:
        split = "X, y = table[:, :-1], table[:, -1].astype(int)" if data.has_ground_truth else "X = table"
        out.append(
            f'path = Path(__file__).with_name("{SERIES_NAME}")\n'
            f'table = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)\n{split}'
        )
    if stream and replay["channel"] != "all":
        out[-1] += f"\nX = X[:, [{int(replay['channel'])}]]  # the channel of the stream"
    if causal:
        out[-1] += "\nX = causal_zscore(X)"
    elif not stream:
        out.append(
            "# Each channel is standardised over the whole series, as in the demo\n"
            "spread = X.std(axis=0)\n"
            "X = (X - X.mean(axis=0)) / np.where(spread == 0, 1.0, spread)"
        )

    seed = replay.get("numpy_seed")
    detector = "detector = " + _call(cls_name, replay["params"])
    if seed is not None:
        detector = f"np.random.seed({seed})  # this detector draws from NumPy's global generator\n{detector}"
    n = "n = len(X)\n"
    if stream:
        rows = [[int(e["position"]), int(e["detection_time"])] for e in run["online_events"]]
        out.append(
            f"{detector}\n"
            "for start in range(0, len(X), 256):  # the size of the blocks does not matter\n"
            "    detector.update(X[start : start + 256])\n"
            "events = detector.events_"
        )
        out.append(
            'alarms = [[int(e["position"]), int(e["detection_time"])] for e in events]\n'
            'print("[estimated change, alarm]:", alarms)\n' + _compare("alarms", rows, "alarms")
        )
        changes = 'changes = sorted({int(p) for p in events["position"] if 0 < p < n})\n'
    else:
        kept = sorted({int(c) for c in run["pred_cps"] if 0 < c < data.length})
        if states:
            body = (
                "states = detector.fit_predict(X)\n"
                "changes = (np.flatnonzero(np.diff(states)) + 1).tolist()\n"
                'print("States:", len(np.unique(states)))\n'
            )
        else:
            body = "changes = sorted({int(c) for c in detector.fit_predict(X) if 0 < c < len(X)})\n"
        out.append(f'{detector}\n{body}print("Change points:", changes)\n' + _compare("changes", kept, "change points"))
        changes = ""

    scores = []
    if cpd_metrics:
        scores += _metric_lines(CPD_METRICS, cpd_metrics, margin, "true_changes, changes, n_timepoints=n")
    if sd_metrics:
        scores += _metric_lines(STATE_METRICS, sd_metrics, margin, "y, states")
    if scores or max_delay is not None:
        head = "# Scores against the ground truth\n"
        if cpd_metrics or max_delay is not None:
            head += n + "true_changes = np.flatnonzero(np.diff(y)) + 1\n"
        if cpd_metrics:
            head += changes
        if max_delay is not None:
            scores.append(
                f"scores = OnlineF1Score(max_delay={int(max_delay)}).compute(true_changes, events, n_timepoints=n)\n"
                "for name, value in scores.items():\n"
                '    print(f"{name}: {value:.4f}")'
            )
        out.append(head + "\n".join(scores))
    return "\n\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def series_csv(data: TimeSeriesData) -> str:
    """The series at full precision, with the ground truth in the last column."""
    names = [f"channel_{i}" for i in range(data.n_dims)] + (["label"] if data.has_ground_truth else [])
    lines = [",".join(names)]
    labels = data.ground_truth.tolist() if data.has_ground_truth else None
    for i, row in enumerate(data.signal.tolist()):
        lines.append(",".join(map(repr, row)) + (f",{labels[i]}" if labels is not None else ""))
    return "\n".join(lines) + "\n"


def write_download(data: TimeSeriesData, script: str) -> str:
    """Path of the file to download: the script, zipped with the series unless tsseg ships it."""
    folder = Path(tempfile.mkdtemp(prefix="tsseg_run_"))
    if data.mocap_trial is not None:
        path = folder / SCRIPT_NAME
        path.write_text(script, encoding="utf-8")
        return str(path)
    path = folder / "tsseg_run.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr(f"tsseg_run/{SCRIPT_NAME}", script)
        bundle.writestr(f"tsseg_run/{SERIES_NAME}", series_csv(data))
    return str(path)
