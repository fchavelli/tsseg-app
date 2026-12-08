"""Plotly figures of the app, in the visual language of the tsseg documentation.

States are soft bands behind the series (the colours of the tsseg logo, as in
the README figures), with their letter; change points are thick ink strokes;
the channels are drawn in shades of ink so that the bands carry the colour.
A change point prediction has no states: its segments alternate two greys, and
the true change points are dotted.
"""

from __future__ import annotations

import colorsys
from typing import Iterable, Optional, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

FONT = "Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
INK = "#1f2328"
MUTED = "#5b6b80"
FAINT = "#8c959f"
LINE = "#e3e8ef"
ACCENT = "#2d5fb4"

# States: the three colours of the logo, then hues of the same lightness
STATE_COLORS = [
    "#a5d0f3",  # blue
    "#faae75",  # orange
    "#acdca8",  # green
    "#cdb8ee",  # purple
    "#f3d27a",  # yellow
    "#f4b3c8",  # pink
    "#9fdcd6",  # teal
    "#d9c2a5",  # sand
    "#c3cad4",  # grey
    "#cfe39a",  # lime
]
# Channels: ink to grey, the eye follows the darkest
CHANNEL_COLORS = ["#1f2328", "#424a53", "#59636e", "#8c959f", "#6e7781", "#afb8c1", "#2f3b4e", "#9aa4b1"]
# Change point predictions: two neutral greys, no state meaning
_CPD_BANDS = ["#eaeef2", "#f6f8fa"]
BAND_OPACITY = 0.45


def _shade(hex_color: str, light: float, sat: float | None = None) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    h, _, s = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(h, light, s if sat is None else sat)
    return "#" + "".join(f"{round(v * 255):02x}" for v in (r, g, b))


def state_letter(state: int) -> str:
    """A, B, …, Z, then S26, S27, …"""
    return chr(ord("A") + state) if 0 <= state < 26 else f"S{state}"


def build_segment_color_map(n_segments: int, n_dims: int) -> list[list[str]]:
    """Colour of each state (repeated per channel, for backward compatibility)."""
    return [[STATE_COLORS[i % len(STATE_COLORS)]] * max(1, n_dims) for i in range(n_segments)]


def _iter_segments(states: Sequence[int]) -> Iterable[tuple[int, int, int]]:
    states = np.asarray(states)
    if states.size == 0:
        return
    edges = [0, *(np.flatnonzero(np.diff(states)) + 1).tolist(), len(states)]
    for a, b in zip(edges[:-1], edges[1:]):
        yield a, b, int(states[a])


def _refs(row: int | None) -> tuple[str, str]:
    suffix = "" if row in (None, 1) else str(row)
    return f"x{suffix}", f"y{suffix}"


def _band(fig: go.Figure, row: int | None, x0: float, x1: float, color: str, opacity: float = 1.0) -> None:
    xref, yref = _refs(row)
    fig.add_shape(
        type="rect",
        xref=xref,
        yref=f"{yref} domain",
        x0=x0,
        x1=x1,
        y0=0,
        y1=1,
        fillcolor=color,
        opacity=opacity,
        line_width=0,
        layer="below",
    )


def _vline(fig: go.Figure, row: int | None, x: float, color: str = INK, width: float = 2.4, dash: str = "solid"):
    xref, yref = _refs(row)
    fig.add_shape(
        type="line",
        xref=xref,
        yref=f"{yref} domain",
        x0=x,
        x1=x,
        y0=0,
        y1=1,
        line=dict(color=color, width=width, dash=dash),
        layer="above",
    )


def _series(fig: go.Figure, signal: np.ndarray, row: int | None, legend: bool = False) -> None:
    n, d = signal.shape
    x = np.arange(n)
    for dim in reversed(range(d)):
        trace = go.Scatter(
            x=x,
            y=signal[:, dim],
            mode="lines",
            name=f"Dim {dim}",
            line=dict(color=CHANNEL_COLORS[dim % len(CHANNEL_COLORS)], width=1.5),
            opacity=0.95 if dim == 0 else 0.8,
            showlegend=legend,
            hovertemplate=f"dim {dim}: %{{y:.3g}}<extra></extra>",
        )
        if row is None:
            fig.add_trace(trace)
        else:
            fig.add_trace(trace, row=row, col=1)


def _state_panel(fig, signal, states, change_points, color_map, row=None) -> None:
    n = signal.shape[0]
    xref, yref = _refs(row)
    for a, b, s in _iter_segments(states):
        color = color_map[s % len(color_map)][0] if color_map else STATE_COLORS[s % len(STATE_COLORS)]
        _band(fig, row, a - 0.5, b - 0.5, color, BAND_OPACITY)
        if b - a >= 0.03 * n:
            fig.add_annotation(
                x=a,
                y=1,
                xref=xref,
                yref=f"{yref} domain",
                text=f"<b>{state_letter(s)}</b>",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                xshift=4,
                yshift=-2,
                font=dict(size=12, color=_shade(color, 0.36, 0.55), family=FONT),
            )
    _series(fig, signal, row)
    for cp in change_points or []:
        _vline(fig, row, cp - 0.5)


def _cpd_panel(fig, signal, pred_cps, truth_cps=None, row=None) -> None:
    n = signal.shape[0]
    edges = [0, *sorted(int(c) for c in pred_cps), n]
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        _band(fig, row, a - 0.5, b - 0.5, _CPD_BANDS[i % 2])
    _series(fig, signal, row)
    for cp in truth_cps or []:
        _vline(fig, row, cp - 0.5, color=FAINT, width=1.6, dash="dot")
    for cp in pred_cps:
        _vline(fig, row, cp - 0.5)


def _style(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family=FONT, size=12, color=MUTED),
        margin=dict(t=46, b=36, l=48, r=14),
        showlegend=legend,
        legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom", font=dict(size=11)),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0f172a", bordercolor="#0f172a", font=dict(color="#ffffff", family=FONT, size=12)),
        title=dict(
            x=0,
            xref="paper",
            xanchor="left",
            y=1,
            yref="paper",
            yanchor="bottom",
            pad=dict(b=14),
            font=dict(size=14, color=INK, family=FONT),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor=LINE,
        ticks="outside",
        tickcolor=LINE,
        ticklen=4,
        showspikes=False,
    )
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False, nticks=4, tickfont=dict(size=11, color=FAINT))
    return fig


def _title(name: str, detail: str = "") -> str:
    detail_html = f'  <span style="color:{MUTED};font-weight:400">{detail}</span>' if detail else ""
    return f"<b>{name}</b>{detail_html}"


def _describe_states(states) -> str:
    segs = list(_iter_segments(states))
    k = len({s for _, _, s in segs})
    return f"{len(segs)} segments, {k} state{'s' if k != 1 else ''}"


# --------------------------------------------------------------------------
# Public figures
# --------------------------------------------------------------------------


# Track colours: the states, then two greys for the segments of a change point prediction
_TRACK_GREYS = ["#d3d9e1", "#eef1f5"]
SERIES_HEIGHT = 300
TRACK_HEIGHT = 28


def _segment_values(states: np.ndarray | None, cps: Sequence[int], n: int) -> tuple[np.ndarray, list[str]]:
    """Per-point colour index of a track and the hover text of each point's segment."""
    if states is not None:
        values = np.mod(states, len(STATE_COLORS))
        return values, [f"state {state_letter(int(s))}" for s in states]
    edges = [0, *cps, n]
    values = np.empty(n, dtype=int)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        values[a:b] = len(STATE_COLORS) + i % 2
    return values, []


def make_workbench_figure(
    signal: np.ndarray,
    tracks: Sequence[dict] = (),
    highlight: int | None = 0,
    truth_cps: Optional[Sequence[int]] = None,
) -> go.Figure:
    """The series on top and one thin segmentation track per entry below, on a shared time axis.

    Parameters
    ----------
    signal : np.ndarray
        The series, shape (n_timepoints, n_channels).
    tracks : sequence of dict
        Each with ``label``, ``states`` (array of n labels, or ``None`` for a
        change point prediction) and ``cps`` (interior change points). The
        ground truth, when known, is the first track.
    highlight : int or None
        Index of the track whose segmentation is drawn behind the series (its
        label is bold); ``None`` draws the bare series.
    truth_cps : sequence of int, optional
        True change points, dotted across the tracks and behind a highlighted
        change point prediction.
    """
    n = signal.shape[0]
    tracks = list(tracks)
    if highlight is not None and not 0 <= highlight < len(tracks):
        highlight = None
    n_tracks = len(tracks)
    rows = 2 if n_tracks else 1
    gap = 34
    tracks_height = TRACK_HEIGHT * n_tracks
    height = SERIES_HEIGHT + (gap + tracks_height if n_tracks else 0) + 46
    if rows == 2:
        plot_h = SERIES_HEIGHT + gap + tracks_height
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            row_heights=[
                SERIES_HEIGHT / (SERIES_HEIGHT + tracks_height),
                tracks_height / (SERIES_HEIGHT + tracks_height),
            ],
            vertical_spacing=gap / plot_h,
        )
        row = 1
    else:
        fig = go.Figure()
        row = None

    # -- the series, with the highlighted segmentation behind it
    if highlight is None:
        _series(fig, signal, row)
    else:
        track = tracks[highlight]
        if track.get("states") is not None:
            states = np.asarray(track["states"])
            _state_panel(
                fig, signal, states, track.get("cps") or [], build_segment_color_map(int(states.max()) + 1, 1), row
            )
        else:
            _cpd_panel(fig, signal, list(track.get("cps") or []), truth_cps, row)

    # -- the tracks: one heatmap, its columns cut at every boundary of every track
    if n_tracks:
        per_track = [_segment_values(t.get("states"), list(t.get("cps") or []), n) for t in tracks]
        cuts = {0, n}
        for values, _ in per_track:
            cuts.update((np.flatnonzero(np.diff(values)) + 1).tolist())
        for t in tracks:
            cuts.update(int(c) for c in t.get("cps") or [] if 0 < int(c) < n)
        cuts = sorted(cuts)
        starts = np.asarray(cuts[:-1])
        z = np.stack([values[starts] for values, _ in per_track])
        text = []
        for (values, names), t in zip(per_track, tracks):
            if names:
                text.append([f"{t['label']} · {names[a]}" for a in starts])
            else:
                seg = np.searchsorted(np.asarray(sorted(t.get("cps") or [])), starts, side="right")
                text.append([f"{t['label']} · segment {k + 1}" for k in seg])
        colors = STATE_COLORS + _TRACK_GREYS
        k = len(colors)
        scale = []
        for i, c in enumerate(colors):
            scale += [[i / k, c], [(i + 1) / k, c]]
        fig.add_trace(
            go.Heatmap(
                x=np.asarray(cuts, dtype=float) - 0.5,
                y=np.arange(n_tracks),
                z=z,
                zmin=-0.5,
                zmax=k - 0.5,
                colorscale=scale,
                showscale=False,
                ygap=5,
                text=text,
                hovertemplate="%{text}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        # ink ticks at the change points of the change point predictions
        xs, ys = [], []
        for r, t in enumerate(tracks):
            if t.get("states") is None:
                for c in t.get("cps") or []:
                    xs += [c - 0.5, c - 0.5, None]
                    ys += [r - 0.36, r + 0.36, None]
        if xs:
            fig.add_trace(
                go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=INK, width=2), hoverinfo="skip"),
                row=2,
                col=1,
            )
        # state letters on the wide segments
        for r, (t, (values, names)) in enumerate(zip(tracks, per_track)):
            if t.get("states") is None:
                continue
            for a, b, s in _iter_segments(t["states"]):
                if b - a >= 0.05 * n:
                    fig.add_annotation(
                        x=(a + b) / 2 - 0.5,
                        y=r,
                        xref="x2",
                        yref="y2",
                        text=f"<b>{state_letter(s)}</b>",
                        showarrow=False,
                        font=dict(size=10, color=_shade(STATE_COLORS[s % len(STATE_COLORS)], 0.32, 0.55), family=FONT),
                    )
        # the true change points, dotted across the tracks
        for c in truth_cps or []:
            _vline(fig, 2, c - 0.5, color=FAINT, width=1, dash="dot")
        labels = [t["label"] if len(t["label"]) <= 26 else t["label"][:25] + "…" for t in tracks]
        ticktext = [
            f'<b style="color:{ACCENT}">{lab}</b>' if r == highlight else f'<span style="color:{MUTED}">{lab}</span>'
            for r, lab in enumerate(labels)
        ]
        fig.update_yaxes(
            row=2,
            col=1,
            tickvals=list(range(n_tracks)),
            ticktext=ticktext,
            autorange="reversed",
            showgrid=False,
            zeroline=False,
            ticks="",
            tickfont=dict(size=12, color=INK),
            nticks=None,
            fixedrange=True,
        )

    _style(fig, height=height)
    width = max([len(t["label"]) for t in tracks] + [6])
    fig.update_layout(margin=dict(t=14, b=34, l=min(40 + 6.6 * min(width, 26), 220), r=14), hovermode="closest")
    fig.update_xaxes(range=[-0.5, n - 0.5])
    if rows == 2:
        fig.update_xaxes(showline=False, ticks="", showticklabels=False, row=1, col=1)
    return fig


def make_online_figure(signal: np.ndarray, events: np.ndarray, truth_cps=None, channel_labels=None) -> go.Figure:
    """Observed raw samples and an alarm timeline; never accepts unseen data.

    Thin the signal for display only. The complete event log remains exportable;
    the chart shows the latest 200 events to keep long CSV replays responsive.
    """
    n, dims = signal.shape
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.13)
    indices = np.unique(np.linspace(0, n - 1, min(n, 3000), dtype=int)) if n else np.array([], dtype=int)
    for dim in range(dims):
        fig.add_trace(
            go.Scatter(
                x=indices,
                y=signal[indices, dim],
                mode="lines",
                name=f"Channel {channel_labels[dim] if channel_labels is not None else dim}",
                line=dict(color=CHANNEL_COLORS[dim % len(CHANNEL_COLORS)], width=1.5),
            ),
            row=1,
            col=1,
        )
    recent = events[-200:]
    for event in recent:
        _vline(fig, 1, int(event["position"]), color="#3f73c2", width=1.5)
    for cp in (truth_cps or [])[-200:]:
        if cp < n:
            _vline(fig, 1, cp, color=FAINT, width=1.4, dash="dot")
    numbers = np.arange(len(events) - len(recent) + 1, len(events) + 1)
    spans_x, spans_y = [], []
    for number, event in zip(numbers, recent):
        spans_x.extend([int(event["position"]), int(event["detection_time"]), None])
        spans_y.extend([int(number), int(number), None])
    fig.add_trace(
        go.Scatter(
            x=spans_x, y=spans_y, mode="lines", name="Alarm latency", line=dict(color=FAINT, width=2), hoverinfo="skip"
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=recent["position"],
            y=numbers,
            mode="markers",
            name="Estimated change",
            marker=dict(color="#3f73c2", size=7),
            hovertemplate="position %{x}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=recent["detection_time"],
            y=numbers,
            mode="markers",
            name="Alarm time",
            marker=dict(color="#c65a22", size=9, symbol="diamond"),
            customdata=recent["detection_time"] - recent["position"],
            hovertemplate="alarm %{x} · latency %{customdata} points<extra></extra>",
        ),
        row=2,
        col=1,
    )
    _style(fig, height=490, legend=True)
    fig.update_layout(margin=dict(t=70), title=dict(text="Observed signal · raw values"))
    fig.update_xaxes(range=[-0.5, max(n - 0.5, 1)])
    fig.update_xaxes(title_text="Sample index (zero-based)", row=2, col=1)
    fig.update_yaxes(title_text="Event", dtick=max(1, len(recent) // 5), row=2, col=1)
    return fig


_METRIC_COLORS = {
    # change point metrics: blues and greens
    "F1 Score": "#2d5fb4",
    "F1 Score (precision)": "#6f97d8",
    "F1 Score (recall)": "#a3bfea",
    "Gaussian F1": "#3f73c2",
    "Covering": "#23804f",
    "Bidirectional Covering": "#5fb184",
    # state metrics: oranges and purples
    "Adjusted Rand Index": "#c65a22",
    "Normalized Mutual Information": "#e08a4f",
    "Adjusted Mutual Information": "#f0b48a",
    "Weighted ARI": "#7a3f9d",
    "Weighted NMI": "#a87bc6",
    "State Matching Score": "#0f172a",
}
_FALLBACK = ["#3f73c2", "#23804f", "#c65a22", "#7a3f9d", "#5b6b80", "#e0a23a"]


def make_metrics_bar_chart(scores_df) -> go.Figure:
    """Grouped bars: one group per run, one bar per metric."""
    import pandas as pd

    if not isinstance(scores_df, pd.DataFrame) or scores_df.empty:
        return go.Figure()

    fig = go.Figure()
    metric_cols = [c for c in scores_df.columns if c != "Algorithm"]
    for i, metric in enumerate(metric_cols):
        fig.add_trace(
            go.Bar(
                x=scores_df["Algorithm"],
                y=scores_df[metric],
                name=metric,
                marker=dict(color=_METRIC_COLORS.get(metric, _FALLBACK[i % len(_FALLBACK)]), cornerradius=4),
                hovertemplate=f"{metric}: %{{y:.3f}}<extra></extra>",
            )
        )
    _style(fig, height=420, legend=True)
    fig.update_layout(
        barmode="group",
        bargap=0.25,
        bargroupgap=0.08,
        hovermode="closest",
        title=dict(text=_title("Scores", "one bar per metric, higher is better")),
        legend=dict(y=-0.18, yanchor="top", x=0, xanchor="left"),
        margin=dict(t=46, b=90),
    )
    fig.update_yaxes(showgrid=True, gridcolor="#f0f2f5", rangemode="tozero")
    return fig


def make_sms_breakdown_chart(breakdown_df) -> go.Figure:
    """Stack the contributions of each SMS error type to the total score loss."""
    colors = {"Delay": "#3f73c2", "Transition": "#e0a23a", "Isolation": "#c65a22", "Missing": "#7a3f9d"}
    fig = go.Figure()
    for error_type, color in colors.items():
        subset = breakdown_df[breakdown_df["Error type"] == error_type]
        fig.add_bar(
            x=subset["Algorithm"],
            y=subset["SMS loss"],
            name=error_type,
            marker=dict(color=color),
            hovertemplate=f"{error_type}: %{{y:.4f}}<extra></extra>",
        )
    _style(fig, height=380, legend=True)
    fig.update_layout(
        barmode="stack",
        bargap=0.45,
        hovermode="closest",
        title=dict(text=_title("SMS loss by error type", "the four parts add up to 1 − SMS")),
        legend=dict(y=-0.18, yanchor="top", x=0, xanchor="left", traceorder="normal"),
        margin=dict(t=46, b=80),
    )
    fig.update_yaxes(showgrid=True, gridcolor="#f0f2f5", rangemode="tozero")
    return fig
