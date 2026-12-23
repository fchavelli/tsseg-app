"""tsseg-app: Interactive Time Series Segmentation — Gradio Application.

Launch with:
    python app.py
    # or
    gradio app.py
"""

from __future__ import annotations

import logging
import os

import gradio as gr

from src.algorithms import get_all_detectors
from src.data import generate_synthetic_series
from src.home import (
    header_html,
    hero_art_html,
    hero_text_html,
    home_body_html,
    stats_html,
    tab_head_html,
)
from src.metrics import get_metrics_for_task
from src.online_ui import mount_online_tab
from src.params import build_data_context
from src.style import APP_CSS, APP_THEME, build_head, taxonomy_css
from src.taxonomy import taxonomy_html
from src.workbench_ui import (
    TASK_LABELS,
    detector_meta_html,
    mount_workbench_tab,
)
from src.workbench_ui import (
    detector_choices as _get_detector_choices,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Force CPU for torch-based detectors
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

__all__ = ["TASK_LABELS", "app", "create_app", "detector_meta_html", "_get_detector_choices"]


def _get_all_detector_choices():
    return get_all_detectors()


# Series of the "Try online detection" button: one channel, four mean levels.
# FOCuS, NP-FOCuS, gridcp and Bagel calibrate their threshold on the first 300
# points of the stream, which must be free of changes: with this seed the first
# change is at point 404 (seed 42 put it at 295, which silenced gridcp).
ONLINE_EXAMPLE = dict(length=1000, n_segments=4, n_dims=1, pattern="constant", noise_level=0.5, random_state=48)


# ============================================================================
# Main Gradio App
# ============================================================================


def create_app() -> gr.Blocks:
    all_detectors = _get_all_detector_choices()

    with gr.Blocks(title="tsseg demo: time series segmentation") as app:
        # -- Shared state: the series and the runs on it --
        data_state = gr.State(value=None)  # TimeSeriesData
        data_ctx_state = gr.State(value=None)  # dict {n_samples, n_channels}
        runs_state = gr.State(value=[])  # list of run dicts

        n_metrics = len(get_metrics_for_task("change_point_detection")) + len(get_metrics_for_task("state_detection"))
        n_metrics += int(any(info.is_online for info in all_detectors.values()))
        gr.HTML(header_html(), apply_default_css=False, elem_classes="ts-html")

        with gr.Tabs(elem_classes="ts-tabs") as tabs:
            # ==================================================================
            # HOME
            # ==================================================================
            with gr.Tab("Home", id="tab_home"):
                with gr.Row(equal_height=False, elem_classes="ts-hero-row"):
                    with gr.Column(scale=11, min_width=320):
                        gr.HTML(hero_text_html(len(all_detectors)), apply_default_css=False, elem_classes="ts-html")
                        with gr.Row(elem_classes="ts-hero-actions"):
                            start_btn = gr.Button("Open the workbench  →", variant="primary", size="lg")
                            online_btn = gr.Button("Try online detection", variant="secondary", size="lg")
                            taxonomy_btn = gr.Button("Find a method", variant="secondary", size="lg")
                    with gr.Column(scale=9, min_width=320):
                        gr.HTML(hero_art_html(), apply_default_css=False, elem_classes="ts-html")
                gr.HTML(
                    stats_html(len(all_detectors), n_metrics) + home_body_html(),
                    apply_default_css=False,
                    elem_classes="ts-html",
                )

            # ==================================================================
            # WORKBENCH: series, detector, runs and scores on one screen
            # ==================================================================
            workbench = mount_workbench_tab(data_state, data_ctx_state, runs_state, all_detectors)

            # ==================================================================
            # ONLINE
            # ==================================================================
            online = mount_online_tab(data_state, runs_state, all_detectors)

            # ==================================================================
            # TAXONOMY, TUTORIAL, ABOUT
            # ==================================================================
            with gr.Tab("Taxonomy", id="tab_taxonomy"):
                gr.HTML(
                    tab_head_html(
                        "Find the right method",
                        "Taxonomy of the detectors",
                        "Every detector of tsseg, placed by <b>how it searches</b> for a segmentation (columns) and by "
                        "<b>what makes a segment homogeneous</b> (rows), as in the "
                        '<a href="https://fchavelli.github.io/tsseg/taxonomy.html" target="_blank" rel="noopener">'
                        "documentation</a> and the TSB-SEG benchmark. Hover a method for its card, click it for its "
                        "page. TS-CP2 and SNLDS (TensorFlow) and PaTSS are not available in this demo.",
                    ),
                    apply_default_css=False,
                    elem_classes="ts-html",
                )
                gr.HTML(taxonomy_html(), apply_default_css=False, elem_classes=["ts-html", "ts-taxonomy-wrap"])

            with gr.Tab("Tutorial", id="tab_tutorial"):
                gr.HTML(
                    tab_head_html(
                        "Tutorial",
                        "A tour of the demo",
                        "A short video, recorded with the earlier layout: its Data, Segmentation, Comparison and "
                        "Evaluation tabs are now the Workbench.",
                    ),
                    apply_default_css=False,
                    elem_classes="ts-html",
                )
                gr.Video(value="assets/tutorial.mp4", label="tsseg Tutorial", autoplay=False, loop=False)

            with gr.Tab("About", id="tab_about"):
                from src.about_data import (
                    DISCLAIMER_HTML,
                    MOCAP_NOTE_HTML,
                    build_algo_table,
                    build_dataset_table,
                    build_metric_table,
                )

                gr.HTML(
                    tab_head_html(
                        "About",
                        f"{len(all_detectors)} detectors in this demo",
                        "Placed as in the taxonomy of the documentation, with their time complexity, licence and "
                        "source. State detectors are also offered under change point detection, since a change of "
                        "state is a change point.",
                    )
                    + build_algo_table(all_detectors)
                    + DISCLAIMER_HTML
                    + '<div class="ts-section">'
                    + tab_head_html("Evaluation", "Metrics")
                    + "</div>"
                    + build_metric_table()
                    + '<div class="ts-section">'
                    + tab_head_html("Data", "Datasets")
                    + "</div>"
                    + build_dataset_table()
                    + MOCAP_NOTE_HTML,
                    apply_default_css=False,
                    elem_classes="ts-html",
                )

        # -- The sample dataset is on screen from the start --
        app.load(workbench.load_sample, outputs=workbench.sample_outputs).then(**workbench.refresh)

        # -- Home buttons --
        start_btn.click(lambda: gr.Tabs(selected="tab_workbench"), outputs=tabs)
        taxonomy_btn.click(lambda: gr.Tabs(selected="tab_taxonomy"), outputs=tabs)

        controls = workbench.controls

        def load_online_example():
            data = generate_synthetic_series(**ONLINE_EXAMPLE)
            # The rail shows the generator settings of this series
            return (
                data,
                build_data_context(data.signal, n_channels=data.n_dims),
                [],
                "Synthetic",
                gr.update(visible=False),
                gr.update(visible=True),
                ONLINE_EXAMPLE["length"],
                ONLINE_EXAMPLE["n_segments"],
                ONLINE_EXAMPLE["n_dims"],
                ONLINE_EXAMPLE["pattern"],
                ONLINE_EXAMPLE["noise_level"],
                False,
                ONLINE_EXAMPLE["random_state"],
            )

        example_outputs = [
            data_state,
            data_ctx_state,
            runs_state,
            controls.source,
            controls.mocap,
            controls.synth,
            controls.synth_length,
            controls.synth_segments,
            controls.synth_dims,
            controls.synth_pattern,
            controls.synth_noise,
            controls.synth_recurring,
            controls.synth_seed,
        ]
        online_btn.click(load_online_example, outputs=example_outputs).then(**workbench.refresh).then(
            lambda: gr.Tabs(selected="tab_online"), outputs=tabs
        )

        # -- Online tab: its series is the Workbench's --
        online.load_example.click(load_online_example, outputs=example_outputs).then(**workbench.refresh)
        online.change_series.click(lambda: gr.Tabs(selected="tab_workbench"), outputs=tabs)
        # A completed replay joins the runs of the workbench
        online.add_event.then(**workbench.refresh)

    return app


# ============================================================================
# Entry point
# ============================================================================

# Module-level app for HF Spaces hot reload compatibility
app = create_app()

if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        ssr_mode=False,
        css=APP_CSS + taxonomy_css(),
        theme=APP_THEME,
        head=build_head(),
        favicon_path="assets/favicon.svg",
    )
