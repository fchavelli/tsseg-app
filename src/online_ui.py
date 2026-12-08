"""Online replay controls and callbacks for the Gradio app."""

from __future__ import annotations

import logging
import tempfile
from html import escape
from types import SimpleNamespace

import gradio as gr
import pandas as pd

from .home import tab_head_html
from .online import CAUSAL, EVENT_COLUMNS, RAW, OnlineSession
from .params import get_param_info
from .plotting import make_online_figure
from .utils import parse_user_value

logger = logging.getLogger(__name__)


def status_html(session: OnlineSession | None, message: str = "", total: int = 0) -> str:
    seen = session.cursor if session else 0
    total = session.data.length if session else total
    label = "Ready"
    if session:
        label = (
            "Error" if session.error else "Complete" if session.complete else "Playing" if session.running else "Paused"
        )
    percent = round(100 * seen / total, 1) if total else 0
    count = len(session.events) if session else 0
    elapsed = session.elapsed if session else 0
    return (
        '<div class="ts-stream-status" aria-live="polite">'
        f"<div><b>{label}</b><span>{seen:,} / {total:,} samples · {count} alarms · {elapsed:.2f} s compute</span></div>"
        f'<div class="ts-stream-progress" role="progressbar" aria-label="Replay progress" '
        f'aria-valuenow="{percent}" aria-valuemin="0" aria-valuemax="100">'
        f'<i style="width:{percent}%"></i></div><p>{escape(message)}</p></div>'
    )


def mount_online_tab(data_state, runs_state, detectors):
    """Mount a separate streaming workflow inside the app's existing Tabs."""
    online = {name: info for name, info in detectors.items() if info.is_online and info.is_available}
    choices = [(info.display_name or name, name) for name, info in sorted(online.items())]
    default = "FOCuS" if "FOCuS" in online else choices[0][1] if choices else None
    # Every mutating callback shares a queue: a tick cannot race Pause, Reset,
    # configuration changes, or source replacement. State itself is per user.
    event_options = {"concurrency_id": "online-replay", "concurrency_limit": 1, "show_progress": "hidden"}

    with gr.Tab("Online", id="tab_online"):
        session_state = gr.State(None)
        timer = gr.Timer(0.5, active=False)
        gr.HTML(
            tab_head_html(
                "Streaming · Change point detection",
                "Watch changes arrive",
                "Replay the series of the Workbench in order. Each detector sees only arriving samples. "
                "An estimated change can precede its alarm: the timeline shows both, with zero-based sample indices.",
            ),
            apply_default_css=False,
            elem_classes="ts-html",
        )
        if not choices:
            gr.Markdown(
                "**Online detectors are unavailable in this installation.** Install the current tsseg main branch "
                "with this app's requirements, then restart the app. Batch segmentation is still available."
            )
        status = gr.HTML(status_html(None), apply_default_css=False, elem_classes="ts-html")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=300):
                source_info = gr.Markdown(
                    "Pick a series in the **Workbench**, or choose **Try online detection** on Home."
                )
                detector = gr.Dropdown(
                    choices=choices, value=default, label="Online detector", interactive=bool(choices)
                )
                channel = gr.Dropdown(choices=[], label="Channels", interactive=True)
                normalization = gr.Radio(
                    choices=[RAW, CAUSAL],
                    value=RAW,
                    label="Preprocessing",
                    info="The expanding z-score uses samples up to the current point; it can "
                    "attenuate sustained changes. The plot always shows raw values.",
                )
                with gr.Row():
                    play = gr.Button("Play", variant="primary", interactive=bool(choices), min_width=0)
                    pause = gr.Button("Pause", min_width=0)
                with gr.Row():
                    step = gr.Button("Step", interactive=bool(choices), min_width=0)
                    reset_btn = gr.Button("Reset", min_width=0)
                with gr.Accordion("Playback speed", open=False):
                    block_size = gr.Slider(
                        1,
                        250,
                        value=25,
                        step=1,
                        label="Points per update",
                        info="Step ingests this many points. Events retain their actual detection times.",
                    )
                    interval = gr.Slider(0.2, 2, value=0.5, step=0.1, label="Seconds between updates")
                with gr.Accordion("Detector parameters", open=False):

                    @gr.render(inputs=[detector, data_state, channel])
                    def render_online_params(name, data, selected_channel):
                        if name not in online:
                            return
                        info = online[name]
                        channels = data.n_dims if data is not None and selected_channel == "all" else 1
                        params = get_param_info(info.cls, data_ctx={"n_channels": channels})
                        memory = info.tags.get("online:memory", "unknown")
                        gr.Markdown(f"Stream memory: **{memory}**. Changes to these controls reset the replay.")
                        components = []
                        for p in params:
                            kwargs = dict(
                                label=p["name"],
                                info=p.get("description") or None,
                                key=f"online_{name}_{p['name']}",
                                interactive=True,
                            )
                            value = p["default"]
                            # Nullable and union-valued parameters need a literal input (None, 'suss', 20, ...).
                            if p.get("nullable") or p["type"] not in ("bool", "int", "float", "choice"):
                                component = gr.Textbox(value=str(value), **kwargs)
                            elif p["type"] == "bool":
                                component = gr.Checkbox(value=value, **kwargs)
                            elif p["type"] == "choice":
                                component = gr.Dropdown(
                                    choices=p["choices"], value=value, allow_custom_value=True, **kwargs
                                )
                            else:
                                component = gr.Number(
                                    value=value, precision=0 if p["type"] == "int" else None, **kwargs
                                )
                            components.append(component)
                            component.input(reset, inputs=data_state, outputs=replay_outputs, **event_options)

                        def get_session(session, data, selected_channel, preprocessing, values):
                            if session is not None:
                                if session.data is not data:
                                    raise ValueError("The source changed. Reset the replay.")
                                if session.error:
                                    raise ValueError("Reset the replay after an error.")
                                return session
                            parsed = {
                                p["name"]: parse_user_value(v, p["default"]) if isinstance(v, str) else v
                                for p, v in zip(params, values)
                            }
                            return OnlineSession.create(data, info, parsed, selected_channel, preprocessing)

                        def play_online(session, data, selected_channel, preprocessing, *values):
                            try:
                                session = get_session(session, data, selected_channel, preprocessing, values)
                                if session.complete:
                                    return view(session, "Replay complete. Reset to start again.")
                                session.running = True
                                return view(session, "Playing. Playback speed changes only the display cadence.")
                            except Exception as exc:
                                return view(session, str(exc), data)

                        def step_online(session, data, selected_channel, preprocessing, size, *values):
                            try:
                                session = get_session(session, data, selected_channel, preprocessing, values)
                                session.running = False
                                session.advance(size)
                                return view(session)
                            except Exception as exc:
                                logger.exception("Online step failed")
                                return view(session, str(exc), data)

                        common_inputs = [session_state, data_state, channel, normalization]
                        play.click(
                            play_online,
                            inputs=common_inputs + components,
                            outputs=replay_outputs,
                            key=f"play_{name}",
                            **event_options,
                        )
                        step.click(
                            step_online,
                            inputs=common_inputs + [block_size] + components,
                            outputs=replay_outputs,
                            key=f"step_{name}",
                            **event_options,
                        )

                method_note = gr.Markdown("Warm-up is part of the stream. Playback stops at the last sample.")
            with gr.Column(scale=3, min_width=320):
                plot = gr.Plot(label="Observed signal and alarm timing")
                gr.Markdown(
                    "Blue: estimated changes · orange diamonds: alarm times · dotted: observed true changes. "
                    "The chart shows up to 3,000 signal samples and the latest 200 events."
                )
                events = gr.Dataframe(headers=EVENT_COLUMNS, label="Alarm log", interactive=False)
                gr.Markdown(
                    "`latency = detection_time − position` measures lag from the estimated change. "
                    "The evaluation below measures delay from the **true** change."
                )
                with gr.Row():
                    export = gr.Button("Export alarm log")
                    add = gr.Button("Add completed replay to the Workbench runs")
                download = gr.File(label="Download alarm log", visible=False)
                with gr.Accordion("Online evaluation", open=True):
                    deadline = gr.Number(value=50, precision=0, minimum=1, label="Detection deadline D (points)")
                    evaluate = gr.Button("Evaluate completed replay")
                    evaluation = gr.Markdown("Finish a labelled replay to evaluate it.")
                    gr.Markdown(
                        "F1@D matches alarms by detection time in **[true change, true change + D)**, "
                        "before the next true change. Repeated or late alarms count as false alarms. "
                        "No matches gives undefined delay and localization error (—)."
                    )

        replay_outputs = [session_state, timer, status, plot, events, download, evaluation]

        def view(session, message="", data=None):
            if session is None:
                return (
                    None,
                    gr.Timer(active=False),
                    status_html(None, message, total=data.length if data is not None else 0),
                    None,
                    pd.DataFrame(columns=EVENT_COLUMNS),
                    gr.update(value=None, visible=False),
                    "Finish a labelled replay to evaluate it.",
                )
            figure = make_online_figure(
                session.signal[: session.cursor],
                session.events,
                [c for c in session.data.change_points or [] if c < session.cursor],
                channel_labels=[int(session.channel)] if session.channel != "all" else None,
            )
            if session.error:
                message = f"Replay stopped: {session.error}. Reset to restart."
            elif session.complete and not message:
                message = "End of series. Evaluate, export the alarm log, or add this replay to the Workbench runs."
            return (
                session,
                gr.Timer(active=session.running),
                status_html(session, message),
                figure,
                session.event_frame(),
                gr.update(value=None, visible=False),
                "Replay complete. Choose a deadline and evaluate."
                if session.complete
                else "Finish a labelled replay to evaluate it.",
            )

        def reset(data):
            return view(None, "Play or Step starts a fresh detector.", data)

        def pause_online(session):
            if session:
                session.running = False
            return view(session)

        def tick_online(session, data, size):
            if session is None or not session.running:
                return tuple(gr.skip() for _ in replay_outputs)
            if session.data is not data:
                return reset(data)
            try:
                session.advance(size)
            except Exception as exc:
                session.running = False
                session.error = str(exc)
                logger.exception("Online update failed")
            return view(session)

        def update_source(data, name):
            notes = {
                "FOCuS": "FOCuS detects changes in mean. Set `sigma` to the noise standard deviation "
                "on the chosen input scale.",
                "BOCDOnline": "BOCD models independent Gaussian channels. Its memory grows with the stream length.",
                "ChangeFinderOnline": "ChangeFinder initializes two autoregressive models before alarm scoring begins.",
                "ClaSS": "ClaSS waits for `n_warmup` samples (default: 10,000). Reduce it for short replays. "
                "The first update can take longer while compiled code initializes.",
                "FLOSS": "FLOSS waits for a full `sliding_window_size` (default: 10,000). Reduce it for short replays. "
                "The first full window can take longer while compiled code initializes.",
            }
            note = notes.get(name, "Warm-up is part of the stream. Playback stops at the last sample.")
            if data is None:
                return (
                    "Pick a series in the **Workbench**, or choose **Try online detection** on Home.",
                    gr.update(choices=[], value=None),
                    note,
                )
            info = online.get(name)
            supports_all = info is not None and info.tags.get("capability:multivariate", False)
            channels = [(f"Channel {i}", str(i)) for i in range(data.n_dims)]
            if supports_all:
                channels.insert(0, (f"All {data.n_dims} channels", "all"))
            unit = "channel" if data.n_dims == 1 else "channels"
            return (
                f"**{escape(data.name)}** · {data.length:,} samples · {data.n_dims} {unit}",
                gr.update(choices=channels, value="all" if supports_all else "0"),
                note,
            )

        def export_online(session):
            if session is None or not session.cursor:
                gr.Info("Ingest some samples before exporting the alarm log.")
                return gr.update(value=None, visible=False)
            with tempfile.NamedTemporaryFile(prefix="tsseg_online_events_", suffix=".csv", delete=False) as file:
                session.event_frame().to_csv(file.name, index=False)
            return gr.update(value=file.name, visible=True)

        def add_online(session, data, runs):
            if session is None or session.data is not data:
                gr.Info("Complete a replay on the current series first.")
                return gr.skip(), gr.skip()
            try:
                run = session.comparison_run()
            except ValueError as exc:
                return gr.skip(), status_html(session, str(exc))
            return (runs or []) + [run], status_html(
                session,
                "Replay added: it is now a track and a scored row in the Workbench. "
                "Those scores ignore alarm delays, evaluated here.",
            )

        def evaluate_online(session, delay):
            try:
                if session is None:
                    raise ValueError("Complete a labelled replay first.")
                if delay is None or int(delay) != delay or delay < 1:
                    raise ValueError("D must be a positive integer.")
                scores = session.evaluate(int(delay))
                names = {
                    "score": f"F1@{int(delay)}",
                    "precision": "Precision",
                    "recall": "Recall",
                    "mean_delay": "Mean delay (points)",
                    "median_delay": "Median delay (points)",
                    "false_alarms_per_10000": "False alarms / 10,000 points",
                    "mean_localization_error": "Mean localization error (points)",
                }
                rows = ["| Metric | Value |", "|:--|--:|"]
                for key, label in names.items():
                    value = scores[key]
                    rows.append(f"| {label} | {'—' if pd.isna(value) else f'{value:.4g}'} |")
                return "\n".join(rows)
            except (ValueError, ImportError) as exc:
                return str(exc)

        timer.tick(
            tick_online,
            inputs=[session_state, data_state, block_size],
            outputs=replay_outputs,
            trigger_mode="once",
            **event_options,
        )
        pause.click(pause_online, inputs=session_state, outputs=replay_outputs, **event_options)
        reset_btn.click(reset, inputs=data_state, outputs=replay_outputs, **event_options)
        interval.change(lambda seconds: gr.Timer(value=seconds), inputs=interval, outputs=timer, **event_options)
        for component in (detector, channel, normalization, data_state):
            component.change(reset, inputs=data_state, outputs=replay_outputs, **event_options)
        for component in (data_state, detector):
            component.change(
                update_source,
                inputs=[data_state, detector],
                outputs=[source_info, channel, method_note],
                **event_options,
            )
        export.click(export_online, inputs=session_state, outputs=download, **event_options)
        add_event = add.click(
            add_online, inputs=[session_state, data_state, runs_state], outputs=[runs_state, status], **event_options
        )
        evaluate.click(evaluate_online, inputs=[session_state, deadline], outputs=evaluation, **event_options)
        deadline.input(lambda: "Deadline changed. Evaluate again to refresh the scores.", outputs=evaluation)
        return SimpleNamespace(add_event=add_event)
