"""The Workbench tab: pick a series, run detectors on it, compare and score the runs.

The series stays on screen. A rail on the left holds the controls (the series,
then the detector and its parameters); the canvas on the right shows the
series with one segmentation track per run under it, and the runs table
scores each run against the ground truth as soon as it finishes. The Online
mode keeps the series and the runs, and replaces the canvas by a player that
replays the series as a stream (``src/online_ui.py``).
"""

from __future__ import annotations

import logging
import random
import tempfile
import time
import traceback
from html import escape
from types import SimpleNamespace
from typing import Any

import gradio as gr
import numpy as np

from .algorithms import DetectorInfo, get_detectors_by_type, instantiate_detector
from .data import TimeSeriesData, generate_synthetic_series, load_csv, load_mocap_dataset
from .params import (
    apply_sentinel_translations,
    build_data_context,
    get_param_info,
    validate_params_for_detector,
)
from .plotting import make_metrics_bar_chart, make_sms_breakdown_chart, make_workbench_figure
from .scoring import (
    CPD_METRIC_NAMES,
    DEFAULT_CPD_METRICS,
    DEFAULT_SD_METRICS,
    INFO_COLUMNS,
    SD_METRIC_NAMES,
    export_frame,
    run_change_points,
    run_label,
    run_states,
    score_runs,
)
from .snippet import new_seed, python_script, run_with_numpy_seed, with_seed, write_download
from .utils import (
    align_states_via_hungarian,
    interpret_predictions,
    normalize_zscore,
    parse_user_value,
    run_with_timeout,
    states_to_change_points,
)

logger = logging.getLogger(__name__)

TASK_LABELS = {
    "Change Point Detection": "change_point_detection",
    "State Detection": "state_detection",
}
ONLINE = "Online"  # third mode of the detector step, next to the two tasks
MAX_EXECUTION_TIME = 300  # seconds
MAX_RUNS = 20
SCRIPT_LABEL = "Python script that repeats the run"
SOURCES = ["Sample dataset", "Synthetic", "Upload CSV"]
SD_TAG_TITLE = (
    "State detector: each point gets a state, and a state can come back later. "
    "Its change points, marked [SD] in the change point menu, are its changes of state."
)

# Parameters giving the number of change points, states or segments: first in
# the list, with a "Use GT" button that fills them from the ground truth.
GT_PARAM_NAMES = {
    "n_cps",
    "n_bkps",
    "n_components",
    "n_states",
    "n_clusters",
    "n_segments",
    "n_regimes",
    "k_max",
    "n_change_points",
}
_STATE_LIKE = {"n_states", "n_clusters", "n_regimes", "k_max"}
_SEG_LIKE = {"n_segments"}

TRUTH, NONE = "truth", "none"

# Parameter panels, batch and online. One render at a time: Gradio keeps the components of a
# session in one dictionary, and two renders at once fail with "dictionary changed size during
# iteration" or DuplicateBlockError, or both keep their listeners, and Run starts twice.
# A render takes milliseconds.
RENDER_OPTIONS = dict(show_progress="hidden", concurrency_limit=1, concurrency_id="param-panels")


# ============================================================================
# Detectors
# ============================================================================


def detector_choices(task_label: str) -> list[tuple[str, str]]:
    """Display labels and detector names of the menu of a task.

    The change point menu also lists the state detectors, marked ``[SD]``:
    a change of state is a change point. Online detectors have their own mode.
    """
    task = TASK_LABELS.get(task_label, "change_point_detection")
    detectors = get_detectors_by_type(task)
    if task == "change_point_detection":
        detectors.update(get_detectors_by_type("state_detection"))
    choices = []
    for name, info in sorted(detectors.items(), key=lambda item: item[1].display_name.lower()):
        if info.is_online:
            continue
        label = info.display_name or name
        if task == "change_point_detection" and info.detector_type == "state_detection":
            label = f"{label} [SD]"
        choices.append((label, name))
    return choices


def rail_step_html(number: int, title: str, hint: str = "", count: int | None = None) -> str:
    """Numbered step of the rail: number, title, then an optional count and hint."""
    chip = f"<em>{count}</em>" if count is not None else ""
    note = f"<span>{escape(hint)}</span>" if hint else ""
    return f'<div class="ts-rail-step"><i>{number}</i><b>{escape(title)}</b>{chip}{note}</div>'


def detector_meta_html(info: DetectorInfo | None) -> str:
    """Task, place in the taxonomy of the documentation, complexity and docs of a detector.

    Shown under the menu, which already names the detector.
    """
    if info is None:
        return ""
    from . import taxonomy
    from .about_data import COMPLEXITY_HELP_HTML

    cls_name = info.cls.__name__
    is_sd = info.detector_type == "state_detection"
    # The task switch above the menu says the rest: only a state detector, which
    # the change point menu lists too, is tagged
    parts = [f'<span class="ts-tag is-sd" title="{escape(SD_TAG_TITLE)}">States</span>'] if is_sd else []
    place = taxonomy.placement(cls_name)
    if place:
        parts.append(
            f'<a class="ts-tag is-place" href="{taxonomy.taxonomy_link(cls_name)}" target="_blank" rel="noopener" '
            f'title="Search procedure · homogeneity criterion, in the taxonomy of the documentation">'
            f"{escape(place[0])} · {escape(place[1])}</a>"
        )
    if info.complexity:
        parts.append(
            f'<span class="ts-nowrap"><span class="ts-cx">{info.complexity}</span>{COMPLEXITY_HELP_HTML}</span>'
        )
    m = taxonomy.method(cls_name)
    if m:
        parts.append(f'<a href="{taxonomy.doc_url(m["page"])}" target="_blank" rel="noopener">Docs ↗</a>')
    return f'<div class="ts-meta">{"".join(parts)}</div>'


def run_button_label(info: DetectorInfo | None) -> str:
    """Label of the Run button: it names the detector it runs."""
    return f"Run {info.display_name or info.name}  ▶" if info is not None else "Run  ▶"


def run_detector(detector_info: DetectorInfo, params: dict[str, Any], signal: np.ndarray) -> Any:
    """Run a detector on the z-normalised series and return its raw output (with a timeout)."""
    instance = instantiate_detector(detector_info.cls, params)
    signal_norm = normalize_zscore(signal)

    def _execute():
        try:
            return instance.fit_predict(signal_norm, axis=0)
        except Exception as exc:
            raise RuntimeError(f"Execution failed: {exc}") from exc

    return run_with_timeout(_execute, timeout=MAX_EXECUTION_TIME)


def make_run(info: DetectorInfo, params: dict[str, Any], data: TimeSeriesData) -> dict:
    """Run a detector on the series: its result, and what repeats it (``src/snippet.py``).

    A seed is drawn for each run and kept with it, so two runs of a random
    detector differ as before, and each one can be repeated.
    """
    seed = new_seed()
    params = with_seed(info.cls, params, seed)
    expect_states = info.detector_type == "state_detection"
    start = time.time()
    output, numpy_seed_used = run_with_numpy_seed(lambda: run_detector(info, params, data.signal), seed)
    elapsed = time.time() - start
    pred_states, pred_cps = interpret_predictions(output, data.length, expect_states)
    if expect_states and pred_states is not None and data.has_ground_truth:
        pred_states = align_states_via_hungarian(data.ground_truth, pred_states)
        pred_cps = states_to_change_points(pred_states)
    shown = {**params, "numpy seed": seed} if numpy_seed_used else params
    return {
        "name": info.display_name or info.name,
        "params": {k: str(v) for k, v in shown.items()},
        "pred_states": pred_states.tolist() if pred_states is not None else None,
        "pred_cps": list(pred_cps or []),
        "task": info.detector_type,
        "elapsed": elapsed,
        "replay": {
            "cls": info.cls.__name__,
            "params": params,
            "numpy_seed": seed if numpy_seed_used else None,
        },
    }


def _parse_params(param_infos: list[dict], values) -> dict[str, Any]:
    params = {}
    for i, p in enumerate(param_infos):
        val = values[i] if i < len(values) else p["default"]
        if p["type"] == "text" and isinstance(val, str):
            val = parse_user_value(val, p["default"])
        if p["type"] in ("int", "float") and val is not None:
            try:
                val = int(val) if p["type"] == "int" else float(val)
            except (ValueError, TypeError):
                pass
        params[p["name"]] = val
    return params


# ============================================================================
# Series
# ============================================================================


def series_summary_html(data: TimeSeriesData | None) -> str:
    """Line above the canvas: name, size and ground truth of the series."""
    if data is None:
        return '<div class="ts-canvas-title"><b>No series</b><span>Pick one in the rail.</span></div>'
    unit = "channel" if data.n_dims == 1 else "channels"
    facts = [f"{data.length:,} points", f"{data.n_dims} {unit}"]
    if data.has_ground_truth:
        n_seg = len(data.change_points or []) + 1
        k = len(np.unique(data.ground_truth))
        facts.append(f"ground truth: {n_seg} segments, {k} state{'s' if k != 1 else ''}")
    else:
        facts.append("no ground truth")
    return (
        f'<div class="ts-canvas-title"><b>{escape(data.name)}</b>'
        f"<span>{' · '.join(escape(f) for f in facts)}</span></div>"
    )


def min_segment_limit(length, segments) -> int:
    """Largest minimum segment length of the generator for this length and number of segments."""
    return min(200, max(5, int(length) // max(1, int(segments))))


def make_series(
    source,
    length,
    segments,
    dims,
    pattern,
    recurring,
    min_seg,
    noise,
    continuous,
    seed,
    trial,
    file,
    sep,
    header,
    label,
) -> tuple[TimeSeriesData | None, int]:
    """Build the series of the rail's controls; ``None`` while a CSV is awaited.

    Also returns the minimum segment length of the generator, clamped to what
    the length and the number of segments allow.
    """
    min_seg = min(int(min_seg), min_segment_limit(length, segments))
    if source == "Synthetic":
        data = generate_synthetic_series(
            length=int(length),
            n_segments=int(segments),
            n_dims=int(dims),
            pattern=pattern,
            noise_level=noise,
            recurring_states=recurring,
            min_segment_length=min_seg,
            continuous=continuous,
            random_state=int(seed) if seed is not None else None,
        )
        return data, min_seg
    if source == "Upload CSV":
        if file is None:
            return None, min_seg
        data = load_csv(
            file_path=file.name if hasattr(file, "name") else file,
            separator="\t" if sep == "\\t" else sep,
            has_header=header,
            label_column=label.strip() or None,
        )
        return data, min_seg
    return load_mocap_dataset(trial=int(trial)), min_seg


# ============================================================================
# Views
# ============================================================================


def band_choices(data, runs) -> list[tuple[str, str]]:
    choices = [("Ground truth", TRUTH)] if data is not None and data.has_ground_truth else []
    choices += [(run_label(i, r), str(i)) for i, r in enumerate(runs or [])]
    return choices + [("Nothing (series only)", NONE)]


def _valid_band(band, data, runs) -> str:
    values = [v for _, v in band_choices(data, runs)]
    if band in values:
        return band
    return TRUTH if TRUTH in values else NONE


def canvas_figure(data, runs, band):
    if data is None:
        return None
    tracks = []
    if data.has_ground_truth:
        tracks.append({"label": "Ground truth", "states": data.ground_truth, "cps": data.change_points or []})
    offset = len(tracks)
    for i, run in enumerate(runs or []):
        states = run_states(run)
        if states is not None and len(states) != data.length:
            states = None
        tracks.append({"label": run_label(i, run), "states": states, "cps": run_change_points(run, data.length)})
    band = _valid_band(band, data, runs)
    highlight = 0 if band == TRUTH else None if band == NONE else offset + int(band)
    return make_workbench_figure(data.signal, tracks, highlight=highlight, truth_cps=data.change_points)


def display_table(table):
    """The runs table as shown: three decimals, a dash where a value does not apply."""
    if table is None or table.empty:
        return table
    out = table.astype(object)
    for col in out.columns[len(INFO_COLUMNS) :]:
        out[col] = [f"{v:.3f}" if isinstance(v, (int, float)) and v == v else "–" for v in table[col]]
    out["States"] = [str(int(v)) if v == v and v is not None else "–" for v in table["States"]]
    out["Time (s)"] = [f"{v:.2f}" if v == v and v is not None else "–" for v in table["Time (s)"]]
    return out


def runs_head_html(data, runs) -> str:
    n = len(runs or [])
    if not n:
        scored = (
            "scored against the ground truth"
            if data is not None and data.has_ground_truth
            else "not scored: this series has no ground truth"
        )
        return (
            '<div class="ts-runs-head"><b>Runs</b>'
            f"<span>Run a detector: each run becomes a track under the series and a row here, {scored}.</span></div>"
        )
    hint = "Click a row to colour the series by that run."
    if data is not None and not data.has_ground_truth:
        hint += " No ground truth: no scores."
    return f'<div class="ts-runs-head"><b>Runs</b><i>{n}</i><span>{hint}</span></div>'


# ============================================================================
# Tab
# ============================================================================


def mode_classes(shown: bool) -> list[str]:
    return ["ts-mode"] if shown else ["ts-mode", "ts-off"]


def show_mode(mode):
    """Batch controls and canvas, or online controls and player.

    The other half is only hidden by its class: a replay is still there when one comes back to it.
    """
    batch, online = (gr.update(elem_classes=mode_classes(shown)) for shown in (mode != ONLINE, mode == ONLINE))
    return batch, batch, online, online


def mount_workbench_tab(data_state, data_ctx_state, runs_state, detectors) -> SimpleNamespace:
    """Mount the Workbench inside the app's Tabs; return what the rest of the app wires to."""
    from .online_ui import online_player, online_rail, wire_online

    with gr.Tab("Workbench", id="tab_workbench"):
        with gr.Row(equal_height=False, elem_classes="ts-wb"):
            # ------------------------------------------------------------ rail
            with gr.Column(scale=0, min_width=340, elem_classes="ts-rail"):
                # Each step header carries its segmented control, and the detector's
                # description sits in the card of its menu: the parameters come
                # right after the Run button, on the first screen of a laptop.
                with gr.Row(elem_classes="ts-rail-head"):
                    gr.HTML(rail_step_html(1, "Series"), apply_default_css=False, elem_classes="ts-html")
                    source = gr.Radio(
                        choices=[("MoCap", SOURCES[0]), ("Synthetic", SOURCES[1]), ("CSV", SOURCES[2])],
                        value="Sample dataset",
                        show_label=False,
                        container=False,
                        elem_classes="ts-seg",
                    )
                with gr.Group(elem_classes="ts-rail-card"):
                    with gr.Column(visible=True) as mocap_controls:
                        trial = gr.Slider(0, 8, value=0, step=1, label="Trial of CMU MoCap subject 86")
                    with gr.Column(visible=False) as synth_controls:
                        synth_length = gr.Slider(200, 10000, value=1000, step=50, label="Length")
                        synth_segments = gr.Slider(2, 12, value=3, step=1, label="Segments")
                        synth_dims = gr.Slider(1, 8, value=2, step=1, label="Channels")
                        synth_pattern = gr.Dropdown(
                            choices=[
                                ("Gaussian processes", "gp"),
                                ("Sinusoidal", "sinusoidal"),
                                ("Constant", "constant"),
                                ("Step", "step"),
                                ("Stairs", "stairs"),
                                ("Linear", "linear"),
                                ("Mixed", "mixed"),
                            ],
                            value="gp",
                            label="Pattern",
                            info="Shape of the signal within a segment",
                        )
                        synth_noise = gr.Slider(0.0, 2.0, value=0.5, step=0.05, label="Noise level")
                        synth_recurring = gr.Checkbox(
                            value=False, label="Recurring states", info="Later segments may repeat an earlier state"
                        )
                        with gr.Accordion("More options", open=False):
                            synth_min_seg = gr.Slider(
                                5, 200, value=20, step=5, label="Min segment length", info="In points"
                            )
                            synth_continuous = gr.Checkbox(
                                value=False,
                                label="Match levels at boundaries",
                                info="Removes jumps, but can hide state changes and distort recurring states",
                            )
                            synth_seed = gr.Number(value=42, label="Random seed", precision=0)
                        redraw = gr.Button("New random draw", size="sm")
                    with gr.Column(visible=False) as csv_controls:
                        csv_file = gr.File(label="CSV file", file_types=[".csv", ".tsv", ".txt"], height=110)
                        with gr.Row():
                            csv_separator = gr.Dropdown(
                                choices=[",", ";", "\\t", " "], value=",", label="Separator", min_width=90
                            )
                            csv_header = gr.Checkbox(value=True, label="Header row", min_width=90)
                        csv_label_col = gr.Textbox(
                            value="",
                            label="Ground truth column (optional)",
                            placeholder="e.g. label, state, ground_truth",
                            info="Integer state labels; common names are found automatically",
                        )
                    series_msg = gr.Markdown("", elem_classes="ts-rail-msg")

                with gr.Row(elem_classes="ts-rail-head"):
                    gr.HTML(rail_step_html(2, "Detector"), apply_default_css=False, elem_classes="ts-html")
                    task_selector = gr.Radio(
                        choices=[
                            ("Changes", "Change Point Detection"),
                            ("States", "State Detection"),
                            ("Online", ONLINE),
                        ],
                        value="Change Point Detection",
                        show_label=False,
                        container=False,
                        elem_classes="ts-seg",
                    )
                first = detector_choices("Change Point Detection")
                first_info = detectors.get(first[0][1]) if first else None
                with gr.Column(elem_classes=mode_classes(True)) as batch_controls:
                    with gr.Group(elem_classes="ts-rail-card"):
                        detector_dropdown = gr.Dropdown(
                            choices=first,
                            value=first[0][1] if first else None,
                            label="Detector",
                            show_label=False,
                            interactive=True,
                        )
                        detector_meta = gr.HTML(
                            detector_meta_html(first_info),
                            apply_default_css=False,
                            elem_classes=["detector-meta", "ts-html"],
                        )
                    # Outside the parameters, right under the menu: the button is on screen
                    # as soon as a detector is picked, and stays at the top of the rail
                    # while the parameters scroll under it.
                    with gr.Column(elem_classes="ts-run-bar"):
                        run_btn = gr.Button(
                            run_button_label(first_info),
                            variant="primary",
                            elem_classes="run-btn",
                        )
                        feedback = gr.Markdown("", elem_classes="ts-rail-msg")
                    params_area = gr.Column(elem_classes="ts-params")
                with gr.Column(elem_classes=mode_classes(False)) as online_controls:
                    online = online_rail(detectors)

            # ------------------------------------------------------------ canvas
            with gr.Column(scale=1, min_width=480, elem_classes="ts-main"):
                with gr.Column(elem_classes=mode_classes(True)) as batch_canvas:
                    with gr.Row(equal_height=True, elem_classes="ts-canvas-bar"):
                        canvas_head = gr.HTML(
                            series_summary_html(None), apply_default_css=False, elem_classes="ts-html"
                        )
                        band = gr.Dropdown(
                            choices=[("Ground truth", TRUTH)],
                            value=TRUTH,
                            label="Series coloured by",
                            scale=0,
                            min_width=230,
                            interactive=True,
                            elem_classes="ts-band",
                        )
                    canvas = gr.Plot(show_label=False, elem_classes="ts-canvas")
                with gr.Column(elem_classes=mode_classes(False)) as online_canvas:
                    replay = online_player()

                with gr.Row(equal_height=True, elem_classes="ts-runs-bar"):
                    runs_head = gr.HTML(runs_head_html(None, []), apply_default_css=False, elem_classes="ts-html")
                    remove_btn = gr.Button("Remove selected run", size="sm", scale=0, min_width=160)
                    clear_btn = gr.Button("Clear runs", size="sm", scale=0, min_width=100)
                    export_btn = gr.Button("Export CSV", size="sm", scale=0, min_width=100)
                    script_btn = gr.Button("Python script", size="sm", scale=0, min_width=110)
                runs_table = gr.Dataframe(
                    interactive=False, wrap=False, visible=False, elem_classes="ts-runs-table", show_label=False
                )
                export_file = gr.File(label="Runs and scores (CSV)", visible=False)
                script_file = gr.File(label=SCRIPT_LABEL, visible=False)
                with gr.Accordion("Metrics", open=False, elem_classes="ts-fold"):
                    gr.Markdown(
                        "Change point metrics score every run on its boundaries. State metrics score the runs that "
                        "have states, up to a renaming of the states. The table updates as you change them.",
                        elem_classes="ts-fold-lead",
                    )
                    cpd_metrics_cb = gr.CheckboxGroup(
                        choices=CPD_METRIC_NAMES, value=DEFAULT_CPD_METRICS, label="Change point metrics"
                    )
                    f1_margin = gr.Slider(
                        1,
                        50,
                        value=5,
                        step=1,
                        label="F1 margin",
                        info="A predicted change point within this many points of a true one is a hit",
                    )
                    sd_metrics_cb = gr.CheckboxGroup(
                        choices=SD_METRIC_NAMES, value=DEFAULT_SD_METRICS, label="State metrics"
                    )
                with gr.Accordion("Score chart", open=False, elem_classes="ts-fold"):
                    chart = gr.Plot(show_label=False)
                with gr.Accordion("SMS error decomposition", open=False, elem_classes="ts-fold"):
                    gr.Markdown(
                        "Delay: a boundary off by some points; transition: a short wrong state at one true boundary; "
                        "isolation: an isolated wrong state; missing: a state that covers several true boundaries. "
                        "The four losses add up to 1 − SMS.",
                        elem_classes="ts-fold-lead",
                    )
                    sms_table = gr.Dataframe(interactive=False, show_label=False)
                    sms_chart = gr.Plot(show_label=False)

        # ------------------------------------------------------------ views
        view_inputs = [data_state, runs_state, band, cpd_metrics_cb, sd_metrics_cb, f1_margin]
        view_outputs = [canvas_head, band, canvas, runs_head, runs_table, chart, sms_table, sms_chart]
        view_outputs += [export_file, script_file]

        def refresh(data, runs, band_value, cpd_m, sd_m, margin):
            runs = runs or []
            choices = band_choices(data, runs)
            band_value = _valid_band(band_value, data, runs)
            table, scores, sms = score_runs(data, runs, cpd_m, sd_m, margin) if data is not None else (None,) * 3
            return (
                series_summary_html(data),
                gr.update(choices=choices, value=band_value),
                canvas_figure(data, runs, band_value),
                runs_head_html(data, runs),
                gr.update(value=display_table(table), visible=bool(runs)),
                make_metrics_bar_chart(scores) if scores is not None else None,
                sms,
                make_sms_breakdown_chart(sms) if sms is not None else None,
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
            )

        def redraw_canvas(data, runs, band_value):
            return canvas_figure(data, runs, band_value)

        def select_run(evt: gr.SelectData, data, runs):
            row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            if row is None or not 0 <= int(row) < len(runs or []):
                return gr.skip(), gr.skip()
            value = str(int(row))
            return gr.update(value=value), canvas_figure(data, runs, value)

        band.input(redraw_canvas, inputs=[data_state, runs_state, band], outputs=canvas)
        runs_table.select(select_run, inputs=[data_state, runs_state], outputs=[band, canvas])
        for control in (cpd_metrics_cb, sd_metrics_cb, f1_margin):
            control.input(refresh, inputs=view_inputs, outputs=view_outputs)

        def remove_run(runs, band_value):
            runs = list(runs or [])
            if band_value in (TRUTH, NONE) or not str(band_value).isdigit() or int(band_value) >= len(runs):
                gr.Info("Select a run first: click its row, or pick it in the menu above the series.")
                return gr.skip(), gr.skip()
            del runs[int(band_value)]
            return runs, TRUTH

        remove_btn.click(remove_run, inputs=[runs_state, band], outputs=[runs_state, band]).then(
            refresh, inputs=view_inputs, outputs=view_outputs
        )
        clear_btn.click(lambda: ([], TRUTH), outputs=[runs_state, band]).then(
            refresh, inputs=view_inputs, outputs=view_outputs
        )

        def export_runs(data, runs, cpd_m, sd_m, margin):
            if not runs:
                gr.Info("No runs to export yet.")
                return gr.update(value=None, visible=False)
            table, _, _ = score_runs(data, runs, cpd_m, sd_m, margin)
            with tempfile.NamedTemporaryFile(prefix="tsseg_runs_", suffix=".csv", delete=False) as out:
                export_frame(data, runs, table).to_csv(out.name, index=False)
            return gr.update(value=out.name, visible=True)

        export_btn.click(
            export_runs, inputs=[data_state, runs_state, cpd_metrics_cb, sd_metrics_cb, f1_margin], outputs=export_file
        )

        def export_script(data, runs, band_value, cpd_m, sd_m, margin):
            """Script of the selected run, or of the last one."""
            if not runs:
                gr.Info("Run a detector first: the script repeats a run.")
                return gr.update(value=None, visible=False)
            index = int(band_value) if str(band_value).isdigit() and int(band_value) < len(runs) else len(runs) - 1
            script = python_script(data, runs[index], cpd_metrics=cpd_m, sd_metrics=sd_m, margin=margin)
            label = f"{SCRIPT_LABEL} {run_label(index, runs[index])}"
            return gr.update(value=write_download(data, script), label=label, visible=True)

        script_btn.click(
            export_script,
            inputs=[data_state, runs_state, band, cpd_metrics_cb, sd_metrics_cb, f1_margin],
            outputs=script_file,
        )

        # ------------------------------------------------------------ series
        series_inputs = [
            source,
            synth_length,
            synth_segments,
            synth_dims,
            synth_pattern,
            synth_recurring,
            synth_min_seg,
            synth_noise,
            synth_continuous,
            synth_seed,
            trial,
            csv_file,
            csv_separator,
            csv_header,
            csv_label_col,
            runs_state,
        ]
        series_outputs = [data_state, data_ctx_state, runs_state, series_msg, synth_min_seg]

        def load_series(*args):
            *controls, runs = args
            try:
                data, min_seg = make_series(*controls)
            except Exception as exc:
                logger.warning("Could not load the series: %s", exc)
                return gr.skip(), gr.skip(), gr.skip(), f"**Could not load the series:** {exc}", gr.skip()
            if data is None:
                return gr.skip(), gr.skip(), gr.skip(), "Upload a CSV file: one column per channel.", gr.skip()
            if runs:
                gr.Info(f"New series: {len(runs)} run{'s' if len(runs) != 1 else ''} of the previous one cleared.")
            ctx = build_data_context(data.signal, n_channels=data.n_dims)
            return (
                data,
                ctx,
                [],
                "",
                gr.update(value=min_seg, maximum=min_segment_limit(controls[1], controls[2])),
            )

        load = dict(fn=load_series, inputs=series_inputs, outputs=series_outputs, trigger_mode="always_last")
        after = dict(fn=refresh, inputs=view_inputs, outputs=view_outputs)

        def toggle_source(value):
            return (
                gr.update(visible=value == "Sample dataset"),
                gr.update(visible=value == "Synthetic"),
                gr.update(visible=value == "Upload CSV"),
            )

        source.input(toggle_source, inputs=source, outputs=[mocap_controls, synth_controls, csv_controls]).then(
            **load
        ).then(**after)
        for control in (
            trial,
            synth_length,
            synth_segments,
            synth_dims,
            synth_pattern,
            synth_recurring,
            synth_min_seg,
            synth_noise,
            synth_continuous,
            synth_seed,
            csv_separator,
            csv_header,
        ):
            control.input(**load).then(**after)
        csv_file.upload(**load).then(**after)
        csv_label_col.submit(**load).then(**after)
        csv_label_col.blur(**load).then(**after)
        redraw.click(lambda: random.randint(0, 99_999), outputs=synth_seed).then(**load).then(**after)

        # ------------------------------------------------------------ detector
        def update_detectors(task_label):
            if task_label == ONLINE:
                return gr.skip()
            choices = detector_choices(task_label)
            return gr.update(choices=choices, value=choices[0][1] if choices else None)

        mode_outputs = [batch_controls, batch_canvas, online_controls, online_canvas]
        task_selector.input(update_detectors, inputs=[task_selector], outputs=[detector_dropdown])
        task_selector.change(show_mode, inputs=task_selector, outputs=mode_outputs, show_progress="hidden")
        wire_online(online, replay, data_state, runs_state, after, MAX_RUNS)
        detector_dropdown.change(
            lambda name: (run_button_label(detectors.get(name)), "", detector_meta_html(detectors.get(name))),
            inputs=[detector_dropdown],
            outputs=[run_btn, feedback, detector_meta],
        )

        with params_area:
            # Not at page load: this tab is hidden then, and Gradio 6.6 never shows a panel
            # whose first content came before the series. The series renders it when it arrives.
            @gr.render(
                inputs=[detector_dropdown, data_ctx_state],
                triggers=[detector_dropdown.change, data_ctx_state.change],
                **RENDER_OPTIONS,
            )
            def render_params(detector_name, data_ctx):
                if not detector_name or detector_name not in detectors:
                    gr.Markdown("*Pick a detector.*")
                    return
                info = detectors[detector_name]
                param_infos = get_param_info(info.cls, data_ctx=data_ctx)
                param_infos = [p for p in param_infos if p["name"] in GT_PARAM_NAMES] + [
                    p for p in param_infos if p["name"] not in GT_PARAM_NAMES
                ]
                gr.HTML(
                    rail_step_html(3, "Parameters", "Defaults fit this series", count=len(param_infos)),
                    apply_default_css=False,
                    elem_classes="ts-html",
                )
                adjustments = [p["adjust_reason"] for p in param_infos if p.get("adjusted")]
                if adjustments:
                    gr.Markdown("Adjusted to this series: " + "; ".join(adjustments), elem_classes="ts-rail-msg")

                components = {}
                with gr.Group(elem_classes="ts-rail-card ts-param-card"):
                    if not param_infos:
                        gr.Markdown("*No parameters to set.*", elem_classes="ts-rail-msg")
                    current_group = ""
                    for p in param_infos:
                        grp = p.get("group", "")
                        if grp and grp != current_group:
                            current_group = grp
                            gr.Markdown(f"**{grp.replace('_', ' ').title()}**", elem_classes="ts-param-group")
                        key = f"p_{detector_name}_{p['name']}"
                        desc = p.get("description", "") or None
                        bounds = ""
                        if p.get("min") is not None or p.get("max") is not None:
                            bounds = f" [{p.get('min', '')}–{p.get('max', '')}]"
                        info_text = (desc + bounds) if desc else (bounds.strip() or None)
                        common = dict(label=p["name"], key=key, interactive=True)
                        if p["type"] == "bool":
                            components[p["name"]] = gr.Checkbox(value=p["default"], info=desc, **common)
                        elif p["type"] == "int" and p["name"] in GT_PARAM_NAMES:
                            with gr.Row(equal_height=True, elem_classes="ts-gt-row"):
                                num = gr.Number(value=p["default"], info=info_text, precision=0, scale=3, **common)
                                gt_btn = gr.Button(
                                    "Use GT",
                                    size="sm",
                                    scale=1,
                                    min_width=70,
                                    key=f"gt_{detector_name}_{p['name']}",
                                )

                            def set_gt(data, _name=p["name"]):
                                if data is None or not data.has_ground_truth:
                                    gr.Info("This series has no ground truth.")
                                    return gr.update()
                                n_cps = len(data.change_points or [])
                                if _name in _STATE_LIKE:
                                    return gr.update(value=len(np.unique(data.ground_truth)))
                                return gr.update(value=n_cps + 1 if _name in _SEG_LIKE else n_cps)

                            gt_btn.click(set_gt, inputs=[data_state], outputs=[num])
                            components[p["name"]] = num
                        elif p["type"] == "int":
                            components[p["name"]] = gr.Number(value=p["default"], info=info_text, precision=0, **common)
                        elif p["type"] == "float":
                            components[p["name"]] = gr.Number(value=p["default"], info=info_text, **common)
                        elif p["type"] == "choice":
                            components[p["name"]] = gr.Dropdown(
                                choices=p["choices"], value=p["default"], info=desc, **common
                            )
                        elif p["type"] == "str":
                            components[p["name"]] = gr.Textbox(
                                value=str(p["default"]) if p["default"] is not None else "", info=desc, **common
                            )
                        else:
                            components[p["name"]] = gr.Textbox(
                                value=str(p["default"]) if p["default"] is not None else "None",
                                info=desc or "Python literal (e.g. [1, 2, 3] or None)",
                                **common,
                            )

                def run_segmentation(data, ctx, runs, *values):
                    runs = list(runs or [])
                    if data is None:
                        return "Pick a series first.", gr.skip()
                    if len(runs) >= MAX_RUNS:
                        return f"Up to {MAX_RUNS} runs: remove or clear some first.", gr.skip()
                    params = apply_sentinel_translations(info.cls.__name__, _parse_params(param_infos, values))
                    params, warnings, errors = validate_params_for_detector(info.cls, params, data_ctx=ctx)
                    if errors:
                        msg = "**Invalid parameters:** " + "; ".join(errors)
                        if warnings:
                            msg += "  \nAdjusted: " + "; ".join(warnings)
                        return msg, gr.skip()
                    try:
                        run = make_run(info, params, data)
                    except Exception as exc:
                        logger.error("Detector failed: %s", traceback.format_exc())
                        return f"**Error:** {exc}", gr.skip()
                    pred_states, elapsed = run_states(run), run["elapsed"]
                    n_cps = len(run["pred_cps"])
                    found = f"{n_cps} change point{'s' if n_cps != 1 else ''}"
                    if pred_states is not None:
                        k = len(np.unique(pred_states))
                        found += f", {k} state{'s' if k != 1 else ''}"
                    msg = f"Run {len(runs) + 1} · {elapsed:.2f} s · {found}"
                    if warnings:
                        msg += "  \nAdjusted: " + "; ".join(warnings)
                    return msg, runs + [run]

                # The button sits outside this render: its listener is replaced at each
                # render. Enter in a number or text field runs the detector too.
                run = dict(
                    fn=run_segmentation,
                    inputs=[data_state, data_ctx_state, runs_state] + list(components.values()),
                    outputs=[feedback, runs_state],
                    concurrency_limit=1,
                    concurrency_id="batch-run",
                )
                run_btn.click(**run).then(**after)
                for component in components.values():
                    if isinstance(component, (gr.Number, gr.Textbox)):
                        component.submit(**run).then(**after)

    def load_sample(trial_index: int = 0):
        data = load_mocap_dataset(trial=trial_index)
        return data, build_data_context(data.signal, n_channels=data.n_dims), []

    return SimpleNamespace(
        refresh=after,
        load_sample=load_sample,
        sample_outputs=[data_state, data_ctx_state, runs_state],
        controls=SimpleNamespace(
            source=source,
            mocap=mocap_controls,
            synth=synth_controls,
            csv=csv_controls,
            trial=trial,
            synth_length=synth_length,
            synth_segments=synth_segments,
            synth_dims=synth_dims,
            synth_pattern=synth_pattern,
            synth_noise=synth_noise,
            synth_recurring=synth_recurring,
            synth_seed=synth_seed,
            mode=task_selector,
        ),
    )
