"""The Online tab: replay the Workbench series as a stream, alarm by alarm.

A rail on the left holds the stream (the Workbench series, its channels and
preprocessing) and the detector with its parameters. The player on the right
is a gr.HTML driven by ``assets/online_player.js``: the server runs the
detector over the stream, block after block, each block holding only arriving
samples; the browser plays the replay back, revealing each sample and raising
each alarm once the stream reaches its detection time. Play, pause, seek and
speed stay in the browser, so playback is smooth and never waits for the
server.
"""

from __future__ import annotations

import logging
from html import escape
from pathlib import Path
from types import SimpleNamespace

import gradio as gr

from .home import tab_head_html
from .online import (
    CAUSAL,
    DEFAULT_DEADLINE,
    RAW,
    OnlineSession,
    evaluation_payload,
    new_token,
    series_payload,
    stream_payload,
)
from .params import get_param_info
from .snippet import python_script, write_download
from .utils import parse_user_value
from .workbench_ui import RENDER_OPTIONS, SCRIPT_LABEL, rail_step_html

logger = logging.getLogger(__name__)

PLAYER_JS = (Path(__file__).resolve().parent.parent / "assets" / "online_player.js").read_text(encoding="utf-8")
MAX_RUNS = 20
COMPUTE_SLICE = 0.25  # seconds of detector work between two updates of the player
# First available detector of this list is selected on arrival: MSSA gives a
# few sensible alarms on the sample dataset with its defaults, FOCuS hundreds.
PREFERRED_DETECTORS = ["MSSA", "FOCuS"]
DETECTOR_NOTES = {
    "FOCuS": "FOCuS detects changes in mean. Set `sigma` to the noise standard deviation on the input scale: "
    "with raw MoCap values, the default raises hundreds of alarms.",
    "BOCDOnline": "BOCD models independent Gaussian channels. Its memory grows with the stream length.",
    "ChangeFinderOnline": "ChangeFinder initializes two autoregressive models before alarm scoring begins.",
    "ClaSS": "ClaSS waits for `n_warmup` samples (default: 10,000). Reduce it for short replays. "
    "The first update can take longer while compiled code initializes.",
    "FLOSS": "FLOSS waits for a full `sliding_window_size` (default: 10,000). Reduce it for short replays. "
    "The first full window can take longer while compiled code initializes.",
}
MEMORY_HELP = {
    "constant": "The detector keeps a fixed amount of state.",
    "window": "The state is bounded by a sliding window.",
    "growing": "The state grows with the number of samples seen.",
}
NORMALIZATION_NOTES = {
    RAW: "The detector gets the values as they are.",
    CAUSAL: "Each sample is standardised with the mean and spread of the samples seen so far; this can "
    "attenuate sustained changes. The player shows raw values.",
}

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
      <button class="tsp-add" type="button" disabled>Add to the Workbench runs</button>
    </section>
  </div>
</div>
""".replace('value="50"', f'value="{DEFAULT_DEADLINE}"')


def source_card_html(data) -> str:
    """The series the replay streams, as the Workbench holds it."""
    if data is None:
        return '<div class="ts-src-card"><b>No series yet</b><span>Pick one in the Workbench.</span></div>'
    unit = "channel" if data.n_dims == 1 else "channels"
    facts = [f"{data.length:,} samples", f"{data.n_dims} {unit}"]
    if data.has_ground_truth:
        k = len(data.change_points or [])
        facts.append(f"{k} true change{'s' if k != 1 else ''}")
    else:
        facts.append("no labels")
    return f'<div class="ts-src-card"><b>{escape(data.name)}</b><span>{" · ".join(facts)}</span></div>'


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


def describe(info, data, channel, normalization) -> dict:
    """Title and subtitle of the player for one configuration."""
    if info is None:
        return {"title": "Online replay", "subtitle": data.name if data is not None else ""}
    if data is None:
        return {"title": info.display_name or info.name, "subtitle": ""}
    channels = f"all {data.n_dims} channels" if channel == "all" and data.n_dims > 1 else f"channel {channel}"
    if channel == "all" and data.n_dims == 1:
        channels = "1 channel"
    scale = "raw values" if normalization == RAW else "causal z-score"
    return {"title": info.display_name or info.name, "subtitle": f"{data.name} · {channels} · {scale}"}


def channel_choices(data, info) -> tuple[list[tuple[str, str]], str | None]:
    """Channels a detector can stream from a series, and the default choice."""
    if data is None:
        return [], None
    choices = [(f"Channel {i}", str(i)) for i in range(data.n_dims)]
    if data.n_dims > 1 and info is not None and info.tags.get("capability:multivariate", False):
        choices.insert(0, (f"All {data.n_dims} channels", "all"))
        return choices, "all"
    return choices, "0"


def stream_form(data, name, channel) -> tuple[str | None, int]:
    """What the parameter fields depend on: the detector and its number of channels."""
    return name, data.n_dims if data is not None and channel == "all" else 1


def _deadline(value) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return DEFAULT_DEADLINE


def _request(evt) -> dict:
    data = getattr(evt, "_data", None)
    return data if isinstance(data, dict) else {}


def mount_online_tab(data_state, runs_state, detectors) -> SimpleNamespace:
    """Mount the Online tab inside the app's Tabs; return what the rest of the app wires to."""
    online = {name: info for name, info in detectors.items() if info.is_online and info.is_available}
    choices = [(info.display_name or name, name) for name, info in sorted(online.items())]
    default = next((name for name in PREFERRED_DETECTORS if name in online), choices[0][1] if choices else None)
    quiet = {"show_progress": "hidden"}

    with gr.Tab("Online", id="tab_online"):
        session_state = gr.State(None)
        form = gr.State((None, 1))  # what the parameter fields show: see stream_form
        gr.HTML(
            tab_head_html(
                "Streaming · Change point detection",
                "Watch changes arrive",
                "Replay the Workbench series as a stream. The detector sees each sample only when it arrives; "
                "the player shows when each alarm is raised and where the detector places the change. "
                "Pause, seek or change the speed at will: the detector does not run again.",
            ),
            apply_default_css=False,
            elem_classes="ts-html",
        )
        if not choices:
            gr.Markdown(
                "**Online detectors are unavailable in this installation.** Install the current tsseg main branch "
                "with this app's requirements, then restart the app. Batch segmentation is still available."
            )
        with gr.Row(equal_height=False, elem_classes="ts-wb"):
            # ------------------------------------------------------------ rail
            with gr.Column(scale=0, min_width=340, elem_classes="ts-rail"):
                gr.HTML(
                    rail_step_html(1, "Stream", "The Workbench series"),
                    apply_default_css=False,
                    elem_classes="ts-html",
                )
                with gr.Group(elem_classes="ts-rail-card"):
                    source_card = gr.HTML(source_card_html(None), apply_default_css=False, elem_classes="ts-html")
                    with gr.Row(elem_classes="ts-src-actions"):
                        change_series = gr.Button("Change series", size="sm", min_width=0)
                        load_example = gr.Button("Online example", size="sm", min_width=0)
                    channel = gr.Dropdown(choices=[], label="Channels", interactive=True)
                    normalization = gr.Radio(
                        choices=[("Raw values", RAW), ("Causal z-score", CAUSAL)],
                        value=RAW,
                        show_label=False,
                        container=False,
                        elem_classes="ts-seg",
                    )
                    normalization_note = gr.Markdown(NORMALIZATION_NOTES[RAW], elem_classes="ts-rail-msg")

                gr.HTML(
                    rail_step_html(2, "Detector", "A change restarts the replay"),
                    apply_default_css=False,
                    elem_classes="ts-html",
                )
                with gr.Group(elem_classes="ts-rail-card"):
                    detector = gr.Dropdown(
                        choices=choices,
                        value=default,
                        label="Online detector",
                        show_label=False,
                        interactive=bool(choices),
                    )
                    detector_meta = gr.HTML(
                        online_meta_html(online.get(default)),
                        apply_default_css=False,
                        elem_classes=["detector-meta", "ts-html"],
                    )
                params_area = gr.Column(elem_classes="ts-params")

            # ------------------------------------------------------------ player
            with gr.Column(scale=1, min_width=480, elem_classes="ts-main"):
                player = gr.HTML(
                    None,
                    html_template=PLAYER_HTML,
                    js_on_load=PLAYER_JS,
                    apply_default_css=False,
                    elem_classes="ts-player",
                    series=None,
                    stream=None,
                )
                script_file = gr.File(label=SCRIPT_LABEL, visible=False)

        # ------------------------------------------------------------ resets
        def reset(data, name, selected_channel, preprocessing, with_series):
            """A new configuration: nothing computed, the player goes back to the start."""
            info = online.get(name)
            stream = stream_payload(None, new_token(), "idle", **describe(info, data, selected_channel, preprocessing))
            hidden = gr.update(value=None, visible=False)  # the script repeats the previous replay
            if with_series:
                return None, gr.HTML(series=series_payload(data, selected_channel or "0"), stream=stream), hidden
            return None, gr.HTML(stream=stream), hidden

        def reset_all(data, name, selected_channel, preprocessing):
            return reset(data, name, selected_channel, preprocessing, True)

        def reset_stream(data, name, selected_channel, preprocessing):
            return reset(data, name, selected_channel, preprocessing, False)

        def update_source(data, name, selected_channel):
            info = online.get(name)
            options, fallback = channel_choices(data, info)
            value = selected_channel if selected_channel in [v for _, v in options] else fallback
            return source_card_html(data), gr.update(choices=options, value=value), stream_form(data, name, value)

        config = [data_state, detector, channel, normalization]
        replay = [session_state, player]
        after_reset = [*replay, script_file]
        for trigger in (data_state.change, detector.change):
            trigger(
                update_source, inputs=[data_state, detector, channel], outputs=[source_card, channel, form], **quiet
            ).then(reset_all, inputs=config, outputs=after_reset, **quiet)
        detector.change(
            lambda name: online_meta_html(online.get(name)), inputs=detector, outputs=detector_meta, **quiet
        )
        channel.input(reset_all, inputs=config, outputs=after_reset, **quiet)
        channel.input(stream_form, inputs=[data_state, detector, channel], outputs=form, **quiet)
        normalization.input(lambda value: NORMALIZATION_NOTES[value], inputs=normalization, outputs=normalization_note)
        normalization.input(reset_stream, inputs=config, outputs=after_reset, **quiet)

        # ------------------------------------------------------------ detector
        with params_area:
            # Not from the channel menu: a new series would send its previous value, which the
            # updated menu refuses ("all" for a single channel), and leave the player stuck
            @gr.render(inputs=form, triggers=[form.change], **RENDER_OPTIONS)
            def render_online_params(current):
                name, channels = current
                if name not in online:
                    return
                info = online[name]
                params = get_param_info(info.cls, data_ctx={"n_channels": channels})
                if name in DETECTOR_NOTES:
                    gr.Markdown(DETECTOR_NOTES[name], elem_classes="ts-rail-msg")
                gr.HTML(
                    rail_step_html(3, "Parameters", "Applied at the next play", count=len(params)),
                    apply_default_css=False,
                    elem_classes="ts-html",
                )
                components = []
                with gr.Group(elem_classes="ts-rail-card ts-param-card"):
                    if not params:
                        gr.Markdown("*No parameters to set.*", elem_classes="ts-rail-msg")
                    for p in params:
                        description = p.get("description") or ""
                        bounds = ""
                        if p.get("min") is not None or p.get("max") is not None:
                            bounds = f" [{p.get('min', '')}–{p.get('max', '')}]"
                        kwargs = dict(
                            label=p["name"],
                            info=(description + bounds).strip() or None,
                            key=f"online_{name}_{p['name']}",
                            interactive=True,
                        )
                        value = p["default"]
                        # Nullable and union-valued parameters need a literal input (None, 'suss', 20, ...)
                        if p.get("nullable") or p["type"] not in ("bool", "int", "float", "choice"):
                            component = gr.Textbox(value=str(value), **kwargs)
                        elif p["type"] == "bool":
                            component = gr.Checkbox(value=value, **kwargs)
                        elif p["type"] == "choice":
                            component = gr.Dropdown(
                                choices=p["choices"], value=value, allow_custom_value=True, **kwargs
                            )
                        else:
                            component = gr.Number(value=value, precision=0 if p["type"] == "int" else None, **kwargs)
                        components.append(component)

                def compute(evt: gr.EventData, session, data, selected_channel, preprocessing, *values):
                    """Run the detector over the whole stream; send the alarms as they come."""
                    request = _request(evt)
                    token = str(request.get("token") or "")
                    deadline = _deadline(request.get("deadline"))
                    meta = describe(info, data, selected_channel, preprocessing)
                    try:
                        parsed = {
                            p["name"]: parse_user_value(v, p["default"]) if isinstance(v, str) else v
                            for p, v in zip(params, values)
                        }
                        session = OnlineSession.create(data, info, parsed, selected_channel, preprocessing)
                        session.token = token
                    except Exception as exc:
                        yield None, gr.HTML(stream=stream_payload(None, token, "error", message=str(exc), **meta))
                        return
                    while True:
                        try:
                            session.advance_for(COMPUTE_SLICE)
                        except Exception as exc:
                            logger.exception("Online replay failed")
                            message = f"The detector stopped at sample {session.cursor:,}: {exc}"
                            yield (
                                session,
                                gr.HTML(stream=stream_payload(session, token, "error", message=message, **meta)),
                            )
                            return
                        if session.complete:
                            evaluation = evaluation_payload(session, deadline)
                            yield (
                                session,
                                gr.HTML(stream=stream_payload(session, token, "done", evaluation=evaluation, **meta)),
                            )
                            return
                        yield session, gr.HTML(stream=stream_payload(session, token, "computing", **meta))

                compute_event = player.play(
                    compute,
                    inputs=[session_state, data_state, channel, normalization, *components],
                    outputs=replay,
                    key=f"compute_{name}",
                    concurrency_limit=2,
                    concurrency_id="online-compute",
                    **quiet,
                )
                for component in components:
                    component.input(reset_stream, inputs=config, outputs=after_reset, cancels=[compute_event], **quiet)

        # ------------------------------------------------------------ after a replay
        def rescore(evt: gr.EventData, session):
            request = _request(evt)
            if session is None or not session.complete or session.token != request.get("token"):
                return gr.skip()
            info = session.info
            meta = describe(info, session.data, session.channel, session.normalization)
            evaluation = evaluation_payload(session, _deadline(request.get("deadline")))
            return gr.HTML(stream=stream_payload(session, session.token, "done", evaluation=evaluation, **meta))

        def add_online(evt: gr.EventData, session, data, runs):
            request = _request(evt)
            if request.get("action") != "add":
                return gr.skip(), gr.skip()
            if session is None or session.data is not data or session.token != request.get("token"):
                gr.Info("Replay the current series to the end first.")
                return gr.skip(), gr.skip()
            runs = list(runs or [])
            if len(runs) >= MAX_RUNS:
                gr.Info(f"Up to {MAX_RUNS} runs in the Workbench: remove or clear some first.")
                return gr.skip(), gr.skip()
            try:
                run = session.comparison_run()
            except ValueError as exc:
                gr.Info(str(exc))
                return gr.skip(), gr.skip()
            gr.Info("Added to the Workbench: a new track under the series and a scored row.")
            meta = describe(session.info, data, session.channel, session.normalization)
            stream = stream_payload(session, session.token, "done", added=True, **meta)
            stream["evaluation"] = evaluation_payload(session, _deadline(request.get("deadline")))
            return runs + [run], gr.HTML(stream=stream)

        def export_script(evt: gr.EventData, session, data):
            request = _request(evt)
            if request.get("action") != "script":
                return gr.skip()
            if session is None or session.data is not data or session.token != request.get("token"):
                gr.Info("Replay the current series to the end first.")
                return gr.skip()
            script = python_script(data, session.comparison_run(), max_delay=_deadline(request.get("deadline")))
            return gr.update(value=write_download(data, script), visible=True)

        player.select(export_script, inputs=[session_state, data_state], outputs=script_file, **quiet)
        player.submit(rescore, inputs=[session_state], outputs=player, **quiet)
        add_event = player.select(
            add_online, inputs=[session_state, data_state, runs_state], outputs=[runs_state, player], **quiet
        )
        return SimpleNamespace(add_event=add_event, change_series=change_series, load_example=load_example)
