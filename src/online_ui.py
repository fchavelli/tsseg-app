"""The Online mode of the Workbench: replay the series as a stream, alarm by alarm.

``online_rail`` puts the controls in the rail of the Workbench (detector,
channels, Run and Stop, parameters), ``online_player`` the player on its canvas,
and ``wire_online`` connects them. The player is a gr.HTML driven by
``assets/online_player.js``: the server runs the detector over the stream, block
after block, each block holding only arriving samples; the browser plays the
replay back, revealing each sample and raising each alarm once the stream
reaches its detection time. Pause, seek and speed stay in the browser, so
playback is smooth and never waits for the server. A finished replay joins the
runs, like any other run of the Workbench.
"""

from __future__ import annotations

import logging
from html import escape
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import numpy as np

from .online import (
    DEFAULT_DEADLINE,
    OnlineSession,
    default_deadline,
    evaluation_payload,
    new_token,
    same_alarms,
    same_replay,
    series_payload,
    stream_payload,
)
from .online_presets import apply_preset, preset
from .params import get_param_info
from .scoring import format_params
from .snippet import python_script, write_download
from .utils import parse_user_value

logger = logging.getLogger(__name__)

PLAYER_JS = (Path(__file__).resolve().parent.parent / "assets" / "online_player.js").read_text(encoding="utf-8")
COMPUTE_SLICE = 0.25  # seconds of detector work between two updates of the player
# First available detector of this list is selected on arrival
PREFERRED_DETECTORS = ["GridCP", "FOCuS"]
MEMORY_HELP = {
    "constant": "The detector keeps a fixed amount of state.",
    "window": "The state is bounded by a sliding window.",
    "growing": "The state grows with the number of samples seen.",
}
SCRIPT_LABEL = "Python script that repeats the replay"
CHANGED = "Parameters changed: **run again** to apply them. The replay on screen used the former ones."

PLAYER_HTML = """
<div class="tsp" tabindex="-1">
  <div class="tsp-head">
    <div class="tsp-title"><b class="tsp-name">Online replay</b><span class="tsp-sub"></span></div>
    <div class="tsp-legend" aria-hidden="true">
      <span><i class="lg-signal"></i>observed signal</span>
      <span><i class="lg-truth"></i>true change</span>
      <span><i class="lg-change"></i>estimated change</span>
      <span><i class="lg-alarm"></i>alarm</span>
    </div>
  </div>
  <div class="tsp-stage">
    <canvas role="img" aria-label="Replay of the stream: observed samples, true changes and alarms"></canvas>
    <button class="tsp-start" type="button" hidden>
      <i aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M8 5.2v13.6L18.6 12z"/></svg></i>
      <b>Start the replay</b><small></small>
    </button>
    <div class="tsp-tip" hidden></div>
  </div>
  <div class="tsp-bar">
    <button class="tsp-btn tsp-play" type="button" aria-label="Play" title="Play (space)"></button>
    <button class="tsp-btn tsp-next" type="button" aria-label="Next alarm" title="Jump to the next alarm (n)">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5.5 5.5v13L14 12zM16 5.5h2.6v13H16z"/></svg>
    </button>
    <button class="tsp-btn tsp-end" type="button" aria-label="Show the end" title="Show all the alarms (e)">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M4 5.5v13L11 12zM11.5 5.5v13l7-6.5zM18.6 5.5h2v13h-2z"/></svg>
    </button>
    <button class="tsp-btn tsp-restart" type="button" aria-label="Back to the start" title="Back to the start">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M12 5a7 7 0 1 1-6.6 9.3l1.9-.6A5 5 0 1 0 12 7v2.6L7.6 6 12 2.4z"/></svg>
    </button>
    <div class="tsp-track"><div class="tsp-buffer"></div>
      <input class="tsp-scrub" type="range" min="0" max="1" step="1" value="0" aria-label="Position in the stream">
    </div>
    <span class="tsp-time">0 / 0</span>
    <select class="tsp-speed" aria-label="Playback speed" title="At 1×, the whole series plays in about 12 seconds">
      <option value="0.25">¼×</option><option value="0.5">½×</option><option value="1" selected>1×</option>
      <option value="2">2×</option><option value="4">4×</option>
    </select>
  </div>
  <div class="tsp-used" hidden><b>Parameters used</b><span class="tsp-params"></span></div>
  <div class="tsp-note" hidden></div>
  <div class="tsp-status" aria-live="polite"><b class="tsp-state">Ready</b><span class="tsp-msg"></span></div>
  <div class="tsp-lower">
    <section class="tsp-card tsp-log">
      <div class="tsp-card-head"><b>Alarms</b><i class="tsp-count">0</i>
        <button class="tsp-link tsp-script" type="button" disabled>Python script</button>
        <button class="tsp-link tsp-csv" type="button" disabled>Download CSV</button></div>
      <div class="tsp-rows" role="table" aria-label="Alarms raised so far, newest first">
        <div class="tsp-row tsp-row-head" role="row">
          <span>#</span><span>Change at</span><span>Raised at</span><span>Latency</span><span>Score</span>
        </div>
        <div class="tsp-rows-body"></div>
      </div>
      <p class="tsp-empty"></p>
    </section>
    <section class="tsp-card tsp-score">
      <div class="tsp-card-head"><b>Online scores</b>
        <label>Deadline D <input class="tsp-deadline" type="number" min="1" step="1" value="50"> points</label></div>
      <div class="tsp-kpis"></div>
      <p class="tsp-score-note"></p>
    </section>
  </div>
</div>
""".replace('value="50"', f'value="{DEFAULT_DEADLINE}"')


def online_meta_html(info) -> str:
    """Online tag, memory and documentation of an online detector, under its menu."""
    from . import taxonomy

    if info is None:
        return ""
    memory = info.tags.get("online:memory", "unknown")
    parts = [
        '<span class="ts-tag is-online">Online</span>',
        f'<span class="ts-tag" title="{escape(MEMORY_HELP.get(memory, ""))}">memory: {escape(memory)}</span>',
    ]
    method = taxonomy.method(info.cls.__name__)
    if method:
        parts.append(f'<a href="{taxonomy.doc_url(method["page"])}" target="_blank" rel="noopener">Docs ↗</a>')
    return f'<div class="ts-meta">{"".join(parts)}</div>'


def channel_name(data, channel) -> str:
    if data is None:
        return ""
    if channel == "all":
        return "1 channel" if data.n_dims == 1 else f"all {data.n_dims} channels"
    return f"channel {channel}"


def describe(info, data, channel) -> dict:
    """Title and subtitle of the player for one configuration."""
    title = "Online replay" if info is None else info.display_name or info.name
    if data is None:
        return {"title": title, "subtitle": ""}
    return {"title": title, "subtitle": f"{data.name} · {channel_name(data, channel)}"}


def channel_choices(data, info) -> tuple[list[tuple[str, str]], str | None]:
    """Channels a detector can stream from a series, and the default choice: all of them.

    A detector of one channel starts on the one that moves most at the start of the stream.
    """
    if data is None:
        return [], None
    choices = [(f"Channel {i}", str(i)) for i in range(data.n_dims)]
    if data.n_dims > 1 and info is not None and info.tags.get("capability:multivariate", False):
        choices.insert(0, (f"All {data.n_dims} channels", "all"))
        return choices, "all"
    return choices, str(int(np.argmax(data.signal[:300].std(axis=0))))


def stream_form(data, name, channel) -> tuple[str | None, int, bool]:
    """What the parameter fields depend on: the detector, its number of channels, and whether the series is MoCap."""
    channels = data.n_dims if data is not None and channel == "all" else 1
    return name, channels, data is not None and "MoCap" in data.name


def changed_params(params: list[dict], values: dict) -> dict:
    """Parameters that differ from the values the fields start with."""
    return {p["name"]: values[p["name"]] for p in params if values[p["name"]] != p["default"]}


def used_text(changed: dict | None) -> str:
    return format_params(changed, limit=400) if changed else "all as the demo starts them"


def outcome_note(session, data, runs, deadline=None) -> str:
    """What the parameters did: the threshold in use, whether anything changed since the last run, how late it is."""
    notes = []
    threshold, asked = session.threshold(), session.params.get("threshold")
    if threshold is not None:
        text = f"Threshold in use: {threshold:.4g}"
        if isinstance(asked, (int, float)) and asked < threshold * (1 - 1e-9):
            text += f", set on the first points of this stream and above the {asked:g} asked for"
        notes.append(text + ".")
    twin = same_alarms(session.events, runs or [], session.replay())
    if twin is not None and len(session.events):
        notes.append(f"Exactly the alarms of run {twin + 1}: the change of parameters had no effect on this series.")
    elif not len(session.events):
        notes.append("No alarm on this series: try a lower threshold or threshold_factor, or shorter windows.")
    if deadline is not None and len(session.events):
        latency = float(np.median(session.events["detection_time"] - session.events["position"]))
        if latency > deadline:
            notes.append(
                f"Half of the alarms come {latency:,.0f} points or more after the change they report, past the "
                f"deadline D = {deadline:,}: raise D to score where the changes are placed."
            )
    return " ".join(notes)


def run_text(info) -> str:
    return f"Run {info.display_name or info.name}  ▶" if info is not None else "Run  ▶"


def _deadline(value) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return DEFAULT_DEADLINE


def _request(evt) -> dict:
    data = getattr(evt, "_data", None)
    return data if isinstance(data, dict) else {}


def _field(name: str, p: dict):
    """The input of one parameter."""
    text = (p.get("description") or "").strip()
    if "library_default" in p:
        text = f"{text} The default of tsseg is {p['library_default']}.".strip()
    common = dict(label=p["name"], info=text or None, key=f"online_{name}_{p['name']}", interactive=True)
    value = p["default"]
    # Nullable and union-valued parameters need a literal input (None, 'suss', 20, ...)
    if p.get("nullable") or p["type"] not in ("bool", "int", "float", "choice"):
        return gr.Textbox(value=str(value), **common)
    if p["type"] == "bool":
        return gr.Checkbox(value=value, **common)
    if p["type"] == "choice":
        return gr.Dropdown(choices=p["choices"], value=value, filterable=False, **common)
    return gr.Number(value=value, precision=0 if p["type"] == "int" else None, **common)


def online_rail(detectors) -> SimpleNamespace:
    """The controls of the Online mode, inside the rail of the Workbench."""
    online = {name: info for name, info in detectors.items() if info.is_online and info.is_available}
    choices = [(info.display_name or name, name) for name, info in sorted(online.items())]
    default = next((name for name in PREFERRED_DETECTORS if name in online), choices[0][1] if choices else None)
    if not choices:
        gr.Markdown(
            "**Online detectors are unavailable in this installation.** Install the current tsseg main branch "
            "with this app's requirements, then restart the app.",
            elem_classes="ts-rail-msg",
        )
    with gr.Group(elem_classes="ts-rail-card"):
        detector = gr.Dropdown(
            choices=choices, value=default, label="Online detector", show_label=False, interactive=bool(choices)
        )
        meta = gr.HTML(
            online_meta_html(online.get(default)),
            apply_default_css=False,
            elem_classes=["detector-meta", "ts-html"],
        )
        channel = gr.Dropdown(choices=[], label="Channels", interactive=True, filterable=False)
    with gr.Column(elem_classes="ts-run-bar"):
        with gr.Row(elem_classes="ts-run-row"):
            run = gr.Button(run_text(online.get(default)), variant="primary", elem_classes="run-btn", min_width=0)
            stop = gr.Button("Stop  ■", variant="stop", elem_classes="ts-stop-btn", scale=0, min_width=92)
        feedback = gr.Markdown("", elem_classes="ts-rail-msg")
    params_area = gr.Column(elem_classes="ts-params")
    return SimpleNamespace(
        online=online,
        detector=detector,
        meta=meta,
        channel=channel,
        run=run,
        stop=stop,
        feedback=feedback,
        params_area=params_area,
    )


def online_player() -> SimpleNamespace:
    """The player, on the canvas of the Workbench."""
    player = gr.HTML(
        None,
        html_template=PLAYER_HTML,
        js_on_load=PLAYER_JS,
        apply_default_css=False,
        elem_classes="ts-player",
        series=None,
        stream=None,
        evaluation=None,
    )
    return SimpleNamespace(player=player, script_file=gr.File(label=SCRIPT_LABEL, visible=False))


def wire_online(rail, view, data_state, runs_state, after, max_runs) -> None:
    """Connect the controls, the player and the runs. ``after`` refreshes the views of the Workbench."""
    from .workbench_ui import rail_step_html

    online, player, script_file = rail.online, view.player, view.script_file
    detector, channel, run_btn, stop_btn, feedback = rail.detector, rail.channel, rail.run, rail.stop, rail.feedback
    quiet = {"show_progress": "hidden"}
    session_state = gr.State(None)
    form = gr.State((None, 1, False))  # what the parameter fields show: see stream_form
    picked = gr.State(None)  # channel chosen by hand on this series: kept when the detector changes

    # ---------------------------------------------------------------- a new series, detector or channel
    def reset(data, name, selected, with_series=True):
        """A new configuration: nothing computed, the player goes back to the start."""
        stream = stream_payload(None, new_token(), "idle", **describe(online.get(name), data, selected))
        hidden = gr.update(value=None, visible=False)  # the script repeats the previous replay
        if with_series:
            return None, gr.HTML(series=series_payload(data, selected or "0"), stream=stream), hidden, ""
        return None, gr.HTML(stream=stream), hidden, ""

    def update_source(data, name, by_hand):
        options, value = channel_choices(data, online.get(name))
        if by_hand in [v for _, v in options]:
            value = by_hand
        return gr.update(choices=options, value=value), stream_form(data, name, value)

    config = [data_state, detector, channel]
    after_reset = [session_state, player, script_file, feedback]
    data_state.change(lambda: None, outputs=picked, **quiet).then(
        update_source, inputs=[data_state, detector, picked], outputs=[channel, form], **quiet
    ).then(reset, inputs=config, outputs=after_reset, **quiet)
    detector.change(update_source, inputs=[data_state, detector, picked], outputs=[channel, form], **quiet).then(
        reset, inputs=config, outputs=after_reset, **quiet
    )
    detector.change(
        lambda name: (online_meta_html(online.get(name)), run_text(online.get(name))),
        inputs=detector,
        outputs=[rail.meta, run_btn],
        **quiet,
    )
    channel.input(lambda value: value, inputs=channel, outputs=picked, **quiet).then(
        reset, inputs=config, outputs=after_reset, **quiet
    )
    channel.input(stream_form, inputs=config[:2] + [channel], outputs=form, **quiet)

    # ---------------------------------------------------------------- parameters and replay
    with rail.params_area:
        # Not from the channel menu: a new series would send its previous value, which the
        # updated menu refuses ("all" for a single channel), and leave the player stuck
        # One at a time: two overlapping renders would each keep their listeners, and Run would start twice
        @gr.render(inputs=form, show_progress="hidden", concurrency_limit=1)
        def render_online_params(current):
            name, channels, mocap = current
            if name not in online:
                return
            info = online[name]
            first, others = apply_preset(name, get_param_info(info.cls, data_ctx={"n_channels": channels}), mocap)
            params = first + others
            gr.HTML(
                rail_step_html(3, "Parameters", "Applied at the next run", count=len(params)),
                apply_default_css=False,
                elem_classes="ts-html",
            )
            if preset(name).get("note"):
                gr.Markdown(preset(name)["note"], elem_classes="ts-rail-msg")
            components = []
            with gr.Group(elem_classes="ts-rail-card ts-param-card"):
                if not params:
                    gr.Markdown("*No parameters to set.*", elem_classes="ts-rail-msg")
                components += [_field(name, p) for p in first]
            if others:
                with gr.Accordion(f"{len(others)} more parameters", open=False, elem_classes="ts-fold ts-more-params"):
                    components += [_field(name, p) for p in others]

            def compute(evt: gr.EventData, data, selected, runs, *values):
                """Run the detector over the whole stream; send the alarms as they come."""
                deadline = _deadline(_request(evt).get("deadline") or default_deadline(data))
                token = new_token()
                about = describe(info, data, selected)
                try:
                    parsed = {
                        p["name"]: parse_user_value(v, p["default"]) if isinstance(v, str) else v
                        for p, v in zip(params, values)
                    }
                    changed = changed_params(params, parsed)
                    about["params"] = used_text(changed)
                    session = OnlineSession.create(data, info, parsed, selected or "0")
                    session.token, session.changed = token, changed
                except Exception as exc:
                    yield None, gr.HTML(stream=stream_payload(None, token, "error", message=str(exc), **about)), ""
                    return
                message = "Running. **Stop** interrupts it; change a parameter and run again to compare."
                stream = stream_payload(session, token, "computing", autoplay=True, **about)
                yield session, gr.HTML(stream=stream), message
                while not session.complete:
                    try:
                        session.advance_for(COMPUTE_SLICE)
                    except Exception as exc:
                        logger.exception("Online replay failed")
                        text = f"The detector stopped at sample {session.cursor:,}: {exc}"
                        stream = stream_payload(session, token, "error", message=text, autoplay=True, **about)
                        yield session, gr.HTML(stream=stream), ""
                        return
                    if not session.complete:
                        stream = stream_payload(session, token, "computing", autoplay=True, **about)
                        yield session, gr.HTML(stream=stream), gr.skip()
                evaluation = evaluation_payload(session, deadline)
                about["note"] = outcome_note(session, data, runs, deadline if data.ground_truth is not None else None)
                stream = stream_payload(session, token, "done", evaluation=evaluation, autoplay=True, **about)
                k = len(session.events)
                found = f"{k} alarm{'s' if k != 1 else ''} · {session.elapsed:.2f} s of detector time"
                yield session, gr.HTML(stream=stream), found

            def keep_run(session, data, runs):
                """A complete replay joins the runs."""
                if session is None or session.data is not data or not session.complete or session.error:
                    return gr.skip()
                runs = list(runs or [])
                if any(same_replay(run, session.replay()) for run in runs):
                    return gr.skip()  # the same replay again: already in the table
                if len(runs) >= max_runs:
                    gr.Info(f"Up to {max_runs} runs: remove or clear some to keep this one.")
                    return gr.skip()
                return runs + [session.comparison_run()]

            job = dict(
                fn=compute,
                inputs=[data_state, channel, runs_state, *components],
                outputs=[session_state, player, feedback],
                concurrency_limit=2,
                concurrency_id="online-compute",
                **quiet,
            )
            keep = dict(fn=keep_run, inputs=[session_state, data_state, runs_state], outputs=runs_state, **quiet)
            events = [run_btn.click(**job), player.play(**job)]
            events += [c.submit(**job) for c in components if isinstance(c, (gr.Number, gr.Textbox))]
            for event in events:
                event.success(**keep).success(**after)
            for component in components:
                component.input(lambda: CHANGED, outputs=feedback, **quiet)

            def halt(evt: gr.EventData, session):
                """Stop the detector; what it found so far stays on screen."""
                if session is None or session.complete or session.error:
                    return gr.skip(), "Stopped. Change a parameter or run again."
                about = describe(info, session.data, session.channel) | {"params": used_text(session.changed)}
                stream = stream_payload(session, session.token, "stopped", **about)
                return gr.HTML(stream=stream), f"Stopped at sample {session.cursor:,}. Change a parameter or run again."

            # The browser pauses at once; the server drops the detector at the end of its current block
            stop_btn.click(
                halt,
                inputs=session_state,
                outputs=[player, feedback],
                cancels=events,
                js="(s) => { window.dispatchEvent(new CustomEvent('tsseg-stop')); return s; }",
                **quiet,
            )

    # ---------------------------------------------------------------- after a replay
    def rescore(evt: gr.EventData, session):
        request = _request(evt)
        if session is None or not session.complete or session.token != request.get("token"):
            return gr.skip()
        return gr.HTML(
            evaluation={"token": session.token, **evaluation_payload(session, _deadline(request["deadline"]))}
        )

    def export_script(evt: gr.EventData, session, data):
        request = _request(evt)
        if session is None or session.data is not data or session.token != request.get("token"):
            gr.Info("Replay the current series to the end first.")
            return gr.skip()
        script = python_script(data, session.comparison_run(), max_delay=_deadline(request.get("deadline")))
        return gr.update(value=write_download(data, script), visible=True)

    player.select(export_script, inputs=[session_state, data_state], outputs=script_file, **quiet)
    player.submit(rescore, inputs=[session_state], outputs=player, **quiet)
