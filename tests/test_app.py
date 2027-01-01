"""Basic tests for tsseg-app modules."""

from __future__ import annotations

import numpy as np
import pytest


class TestData:
    def test_generate_synthetic(self):
        from src.data import generate_synthetic_series

        ts = generate_synthetic_series(length=500, n_segments=3, n_dims=2, random_state=42)
        assert ts.signal.shape == (500, 2)
        assert ts.ground_truth is not None
        assert len(ts.change_points) == 2

    def test_generate_synthetic_patterns(self):
        from src.data import generate_synthetic_series

        for p in ("constant", "sinusoidal", "step", "stairs", "linear", "mixed"):
            ts = generate_synthetic_series(length=300, n_segments=2, pattern=p, random_state=0)
            assert ts.length == 300

    def test_generate_synthetic_recurring(self):
        from src.data import generate_synthetic_series

        ts = generate_synthetic_series(
            length=500, n_segments=5, pattern="sinusoidal", recurring_states=True, random_state=0
        )
        assert ts.length == 500
        # Fewer distinct states than segments
        assert ts.n_states < 5

    def test_synthetic_boundaries_and_recurring_shapes(self):
        from src.data import generate_synthetic_series

        ts = generate_synthetic_series(
            length=500,
            n_segments=5,
            n_dims=3,
            pattern="constant",
            noise_level=0,
            recurring_states=True,
            min_segment_length=80,
            random_state=3,
        )
        bounds = [0, *ts.change_points, ts.length]
        assert min(np.diff(bounds)) >= 80
        segments = [ts.signal[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        labels = [int(ts.ground_truth[a]) for a in bounds[:-1]]
        for i, label in enumerate(labels):
            for j in range(i + 1, len(labels)):
                if labels[j] == label:
                    assert np.allclose(segments[i][0], segments[j][0])
        assert not np.allclose(segments[0][0, 0], segments[0][0, 1])

    def test_synthetic_rejects_impossible_minimum_and_gp_scales(self):
        from src.data import generate_synthetic_series

        with pytest.raises(ValueError, match="minimum segment length"):
            generate_synthetic_series(length=200, n_segments=12, min_segment_length=20)
        ts = generate_synthetic_series(length=5000, n_segments=2, pattern="gp", random_state=2)
        assert ts.signal.shape == (5000, 2)
        assert np.isfinite(ts.signal).all()

    def test_mocap_dataset(self):
        from src.data import load_mocap_dataset

        ts = load_mocap_dataset(trial=0)
        assert ts.signal.ndim == 2
        assert ts.has_ground_truth


class TestAlgorithms:
    def test_get_all_detectors(self):
        from src.algorithms import get_all_detectors

        detectors = get_all_detectors()
        assert len(detectors) > 0
        for name, info in detectors.items():
            assert info.name == name
            assert info.detector_type in ("change_point_detection", "state_detection")

    def test_catalogue_tracks_runtime_detectors(self):
        from src import taxonomy
        from src.about_data import ALGO_ENTRIES, build_algo_table
        from src.algorithms import get_all_detectors

        detectors = get_all_detectors()
        assert {"AutoPlait", "ChangeFinder", "ChangeForest", "GaussianHMM", "RuLSIF", "SeededBinSeg"} <= set(detectors)
        assert "Patss" not in detectors
        # every detector of the demo is placed in the taxonomy of the documentation
        unplaced = {info.cls.__name__ for info in detectors.values()} - set(taxonomy.METHODS)
        assert unplaced <= {spec["cls"] for spec in taxonomy.SPEC["excluded"]}
        table = build_algo_table(detectors)
        assert table.count("<tr>") == len(detectors) + 1
        assert all(info.cls.__name__ in table for info in detectors.values())
        assert "Optimal (DP)" in table and "Model or distribution, by cost" in table
        # every one has its licence and source, and none is left from a removed detector
        entries = {entry.name.casefold() for entry in ALGO_ENTRIES}
        assert {name.casefold() for name in detectors} <= entries
        assert entries <= {name.casefold() for name in detectors} | {"tscp2"}  # no TensorFlow in the demo
        assert "O(<i>d</i>" in table

    def test_taxonomy_follows_the_documentation(self):
        from src import taxonomy

        assert taxonomy.placement("PeltDetector") == ("Optimal (DP)", "Model or distribution, by cost")
        assert taxonomy.placement("ClapDetector") == ("Segment, then group", "Subsequence shapes")
        assert taxonomy.display_name("GreedyGaussianDetector", "GreedyGaussian") == "GGS"
        assert taxonomy.complexity_html("PeltDetector").endswith("*")
        data = taxonomy.taxonomy_data()
        assert {s["key"] for s in data["searches"]} == set(taxonomy.SEARCHES)
        pelt = next(m for m in data["methods"] if m["id"] == "PeltDetector")
        assert pelt["url"] == "https://fchavelli.github.io/tsseg/detectors/pelt.html"
        assert pelt["rows"] == ["model", "distrib"] and pelt["bar"]
        from tsseg.algorithms import PeltDetector

        # capabilities come from the estimator tags, as in the documentation
        assert pelt["unsup"] is PeltDetector.get_class_tag("capability:non_guided")
        assert pelt["guided"] is PeltDetector.get_class_tag("capability:guided")
        html = taxonomy.taxonomy_html()
        assert 'id="tsseg-taxonomy"' in html and 'id="tsseg-taxonomy-data"' in html
        assert "</script" not in html[html.index("tsseg-taxonomy-data") : -len("</script>")]

    def test_vendored_taxonomy_opens_links_in_a_new_tab(self):
        from src.style import build_head

        head = build_head()
        assert "window.__tssegTaxonomy" in head
        assert "window.location.href" not in head
        assert 'window.open(on[0].url, "_blank", "noopener")' in head

    def test_task_menu_marks_state_detectors_in_cpd(self):
        from app import _get_detector_choices

        cpd = dict(_get_detector_choices("Change Point Detection"))
        sd = dict(_get_detector_choices("State Detection"))
        assert "Gaussian HMM [SD]" in cpd
        assert cpd["Gaussian HMM [SD]"] == "GaussianHMM"
        assert "Gaussian HMM" in sd
        assert "PELT" in cpd and "PELT" not in sd
        assert cpd["PELT"] == "Pelt"

    def test_tooltip_and_menu_legend_are_rendered(self):
        import app
        from src.about_data import COMPLEXITY_HELP_HTML

        ui = app.create_app()
        html = [str(c["props"].get("value")) for c in ui.config["components"] if c["type"] == "html"]
        about = next(v for v in html if "detectors in this demo" in v)
        assert COMPLEXITY_HELP_HTML in about
        assert any('id="tsseg-taxonomy"' in v for v in html)
        assert ".complexity-help:hover .complexity-tooltip" in app.APP_CSS
        meta = app.detector_meta_html(app._get_all_detector_choices()["Pelt"])
        assert "Optimal (DP)" in meta and COMPLEXITY_HELP_HTML in meta
        # Only a state detector is tagged; the [SD] legend is the title of its "States" tag
        assert "[SD]" not in meta and "ts-tag is-sd" not in meta
        assert "[SD]" in app.detector_meta_html(app._get_all_detector_choices()["Clap"])
        assert app.detector_meta_html(None) == ""

    def test_run_button_sits_under_the_menu_and_names_the_detector(self):
        import app
        from src.workbench_ui import detector_choices, run_button_label

        ui = app.create_app()
        detectors = app._get_all_detector_choices()
        first = detectors[detector_choices("Change Point Detection")[0][1]]
        buttons = [c["props"] for c in ui.config["components"] if c["type"] == "button"]
        # Built with the rail, not inside the parameter render: on screen before any render
        run = [b for b in buttons if "run-btn" in (b.get("elem_classes") or [])]
        assert run[0].get("value") == run_button_label(first)
        assert len(run) == 2  # the second one runs the online detector
        assert run_button_label(detectors["Pelt"]) == "Run PELT  ▶"
        assert run_button_label(None) == "Run  ▶"

    def test_parameters_come_right_after_the_run_button(self):
        """The rail keeps the parameters on the first screen, as editable fields."""
        import app
        from src.style import APP_THEME
        from src.workbench_ui import detector_choices, detector_meta_html, rail_step_html

        ui = app.create_app()
        detectors = app._get_all_detector_choices()
        first = detectors[detector_choices("Change Point Detection")[0][1]]
        html = [c["props"].get("value") for c in ui.config["components"] if c["type"] == "html"]
        # The description of the detector is in the card of its menu, built with the rail
        assert detector_meta_html(first) in html
        # The step headers carry their segmented control: no step hint above the series
        assert rail_step_html(1, "Series") in html and rail_step_html(2, "Detector") in html
        assert "<em>5</em>" in rail_step_html(3, "Parameters", "Defaults fit this series", count=5)
        # Inputs on white cards need a border to look editable
        assert APP_THEME.input_border_width == "1px"
        # Gradio's overflow: hidden container would make the sticky rails scroll away
        assert ".gradio-container { overflow: clip !important; }" in app.APP_CSS

    def test_source_discovery_includes_lazy_exports(self):
        import importlib.util
        from pathlib import Path

        from src.algorithms import _parse_algorithms_init_exports

        spec = importlib.util.find_spec("tsseg.algorithms")
        assert spec is not None and spec.origin is not None
        exports = dict((name, module) for module, name in _parse_algorithms_init_exports(Path(spec.origin)))
        assert exports["BeastDetector"] == "beast.detector"
        assert exports["ChangeForestDetector"] == "changeforest.detector"
        assert exports["PeltDetector"] == "pelt.detector"

    def test_get_detectors_by_type(self):
        from src.algorithms import get_detectors_by_type

        cpd = get_detectors_by_type("change_point_detection")
        sd = get_detectors_by_type("state_detection")
        assert len(cpd) > 0
        assert len(sd) > 0
        # No overlap
        assert set(cpd.keys()).isdisjoint(set(sd.keys()))

    def test_constructor_signature(self):
        from src.algorithms import get_all_detectors, get_constructor_signature

        for name, info in list(get_all_detectors().items())[:5]:
            sig = get_constructor_signature(info.cls)
            assert "self" not in [p.name for p in sig.parameters.values()]


class TestUtils:
    def test_states_to_change_points(self):
        from src.utils import states_to_change_points

        states = [0, 0, 0, 1, 1, 2, 2, 2]
        cps = states_to_change_points(states)
        assert cps == [3, 5]

    def test_change_points_to_states(self):
        from src.utils import change_points_to_states

        states = change_points_to_states([3, 5], 8)
        assert list(states) == [0, 0, 0, 1, 1, 2, 2, 2]

    def test_normalize_zscore(self):
        from src.utils import normalize_zscore

        signal = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        normed = normalize_zscore(signal)
        assert np.allclose(normed.mean(axis=0), 0, atol=1e-10)

    def test_interpret_predictions_cps(self):
        from src.utils import interpret_predictions

        output = [10, 20, 30]
        states, cps = interpret_predictions(output, 50, expect_states=False)
        assert states is None
        assert cps == [10, 20, 30]

    def test_interpret_predictions_states(self):
        from src.utils import interpret_predictions

        output = np.array([0, 0, 1, 1, 2, 2])
        states, cps = interpret_predictions(output, 6, expect_states=True)
        assert states is not None
        assert cps == [2, 4]


class TestParams:
    def test_get_param_info(self):
        from src.algorithms import get_all_detectors
        from src.params import get_param_info

        detectors = get_all_detectors()
        # Test with a known simple detector
        if "PeltDetector" in detectors:
            params = get_param_info(detectors["PeltDetector"].cls)
            assert len(params) > 0
            names = [p["name"] for p in params]
            assert "model" in names

    @pytest.mark.parametrize("name", ["Pelt", "BinSeg", "BottomUp", "Window"])
    def test_penalties_are_scaled(self, name):
        """The result does not depend on the units, with the default penalty or a typed one."""
        from src.algorithms import get_all_detectors
        from src.params import get_param_info, validate_params_for_detector

        cls = get_all_detectors()[name].cls
        fields = {p["name"]: p["default"] for p in get_param_info(cls, {"n_samples": 600, "n_channels": 1})}
        assert fields["pen_scale"] == "bic"
        x = np.repeat([0.0, 4.0, 0.0], 200) + np.random.default_rng(0).normal(size=600)
        penalty = "pen" if name == "Window" else "penalty"
        for value in (fields[penalty], 5.0):
            params, _, errors = validate_params_for_detector(cls, {**fields, penalty: value})
            assert not errors
            for scale in (0.001, 1.0, 1000.0):
                assert cls(**params).fit_predict(x * scale).tolist() == [200, 400]

    def test_tunable_ranges(self):
        from src.params import get_tunable_ranges

        ranges = get_tunable_ranges("PeltDetector")
        assert "model" in ranges
        assert "l2" in ranges["model"]

    def test_param_info_uses_schema(self):
        """Schema-based detectors return descriptions and groups."""
        from src.algorithms import get_all_detectors
        from src.params import get_param_info

        detectors = get_all_detectors()
        if "BOCDDetector" in detectors:
            params = get_param_info(detectors["BOCDDetector"].cls)
            assert len(params) > 0
            # Schema provides descriptions
            p_map = {p["name"]: p for p in params}
            if "hazard_lambda" in p_map:
                assert p_map["hazard_lambda"].get("description")

    def test_param_info_data_ctx_adjusts_bounds(self):
        """When data_ctx is provided, bounds reflect data dimensions."""
        from src.algorithms import get_all_detectors
        from src.params import get_param_info

        detectors = get_all_detectors()
        # E2USD has DataDependent: window_size * 2 <= n_samples
        if "E2USDDetector" in detectors:
            ctx = {"n_samples": 100, "n_channels": 1}
            params = get_param_info(detectors["E2USDDetector"].cls, data_ctx=ctx)
            p_map = {p["name"]: p for p in params}
            ws = p_map.get("window_size")
            if ws and "max" in ws:
                assert ws["max"] <= 100, f"window_size max should be <= n_samples, got {ws['max']}"

    def test_param_info_auto_clamp_default(self):
        """Default values are clamped when they exceed data bounds."""
        from src.algorithms import get_all_detectors
        from src.params import get_param_info

        detectors = get_all_detectors()
        if "E2USDDetector" in detectors:
            # E2USD has window_size=256 by default, which is too big for 100 samples
            ctx = {"n_samples": 100, "n_channels": 1}
            params = get_param_info(detectors["E2USDDetector"].cls, data_ctx=ctx)
            p_map = {p["name"]: p for p in params}
            ws = p_map.get("window_size")
            if ws:
                assert ws["default"] <= 100, f"Expected window_size default clamped, got {ws['default']}"
                assert ws.get("adjusted") is True

    def test_build_data_context(self):
        from src.params import build_data_context

        signal = np.random.randn(500, 3)
        ctx = build_data_context(signal)
        assert ctx["n_samples"] == 500
        assert ctx["n_channels"] == 3

    def test_validate_params_for_detector(self):
        from src.algorithms import get_all_detectors
        from src.params import validate_params_for_detector

        detectors = get_all_detectors()
        if "PeltDetector" in detectors:
            cls = detectors["PeltDetector"].cls
            params = {"model": "l2", "penalty": 10.0}
            adj, warnings, errors = validate_params_for_detector(cls, params)
            # Should not crash, may or may not have errors
            assert isinstance(adj, dict)
            assert isinstance(warnings, list)
            assert isinstance(errors, list)


class TestMetrics:
    @pytest.mark.parametrize(
        ("error_type", "truth", "pred", "points", "penalty", "score"),
        [
            ("Delay", np.repeat([0, 1], 10), np.repeat([0, 1], [12, 8]), 2, 0.2, 0.89),
            ("Isolation", np.repeat([0, 1], 10), np.where(np.arange(20) == 5, 1, np.repeat([0, 1], 10)), 1, 0.4, 0.93),
            ("Transition", np.repeat([0, 1], 10), np.repeat([0, 2, 1], [8, 4, 8]), 4, 0.96, 0.752),
            ("Missing", np.repeat([1, 2, 3, 0], [2, 2, 2, 14]), np.zeros(20, dtype=int), 6, 1.5, 0.625),
        ],
    )
    def test_sms_error_decomposition_matches_reference(self, error_type, truth, pred, points, penalty, score):
        from tsseg.metrics import StateMatchingScore

        from src.metrics import summarize_sms_errors

        rows = summarize_sms_errors(truth, pred)
        actual_score = StateMatchingScore().compute(truth, pred)["score"]
        assert {row["Error type"] for row in rows} == {"Delay", "Transition", "Isolation", "Missing"}
        active = next(row for row in rows if row["Error type"] == error_type)
        assert active["Blocks"] == 1
        assert active["Points"] == points
        assert active["Time (%)"] == pytest.approx(100 * points / 20)
        assert active["Penalty / n"] == pytest.approx(penalty / 20)
        assert active["SMS loss"] == pytest.approx((points + penalty) / 20)
        assert actual_score == pytest.approx(score)
        assert sum(row["SMS loss"] for row in rows) == pytest.approx(1 - actual_score, abs=1e-12)

    def test_sms_error_decomposition_preserves_precision(self):
        from tsseg.metrics import StateMatchingScore

        from src.metrics import summarize_sms_errors

        rng = np.random.default_rng(42)
        for _ in range(30):
            truth = rng.integers(0, 4, size=127)
            pred = rng.integers(0, 5, size=127)
            rows = summarize_sms_errors(truth, pred)
            score = StateMatchingScore().compute(truth, pred)["score"]
            assert sum(row["SMS loss"] for row in rows) == pytest.approx(1 - score, abs=1e-12)

    def test_sd_run_from_cpd_menu_is_scored_as_sd(self):
        from src.data import TimeSeriesData
        from src.scoring import score_runs

        truth = np.array([0] * 50 + [1] * 50)
        data = TimeSeriesData(signal=np.ones((100, 2)), ground_truth=truth)
        # A state detector picked in the change point menu keeps its states.
        run = {
            "name": "GaussianHMM",
            "task": "change_point_detection",
            "pred_states": [0] * 55 + [1] * 45,
            "pred_cps": [55],
        }
        table, scores, breakdown = score_runs(data, [run], ["Covering"], ["State Matching Score"], 5)
        assert scores["State Matching Score"].iloc[0] < 1
        assert table["SMS"].iloc[0] == scores["State Matching Score"].iloc[0]
        assert breakdown["Points"].sum() == 5
        assert breakdown["SMS loss"].sum() == pytest.approx(1 - scores["State Matching Score"].iloc[0], abs=1e-3)

    def test_scores_cover_every_run_and_skip_what_does_not_apply(self):
        from src.data import TimeSeriesData
        from src.scoring import INFO_COLUMNS, score_runs

        truth = np.array([0] * 40 + [1] * 30 + [0] * 30)
        data = TimeSeriesData(signal=np.zeros((100, 1)), ground_truth=truth)
        runs = [
            # online alarms can repeat a position and arrive out of order
            {"name": "FOCuS · online", "pred_states": None, "pred_cps": [70, 40, 40], "elapsed": None},
            {"name": "HMM", "pred_states": truth.tolist(), "pred_cps": [40, 70], "elapsed": 0.5},
        ]
        table, scores, sms = score_runs(data, runs, ["F1 Score", "Covering"], ["Adjusted Rand Index"], 2)
        assert list(table.columns) == INFO_COLUMNS + ["F1", "Covering", "ARI"]
        assert table["CPs"].tolist() == [2, 2]
        assert table["Covering"].tolist() == [1.0, 1.0]
        assert table["ARI"].isna().tolist() == [True, False]
        assert scores["Algorithm"].tolist() == ["1. FOCuS · online", "2. HMM"]
        assert sms is None

        unlabelled = TimeSeriesData(signal=np.zeros((100, 1)))
        table, scores, sms = score_runs(unlabelled, runs)
        assert list(table.columns) == INFO_COLUMNS and scores is None and sms is None

    def test_compute_cpd_metrics(self):
        from src.metrics import compute_metrics

        y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
        y_pred = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
        scores = compute_metrics(y_true, y_pred, "change_point_detection")
        assert "F1 Score" in scores

    def test_compute_state_metrics(self):
        from src.metrics import compute_metrics

        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])
        scores = compute_metrics(y_true, y_pred, "state_detection")
        assert "Adjusted Rand Index" in scores


class TestPlotting:
    def _tracks(self):
        truth = np.array([0] * 100 + [1] * 100 + [0] * 100)
        return truth, [
            {"label": "Ground truth", "states": truth, "cps": [100, 200]},
            {"label": "1. PELT", "states": None, "cps": [120, 250]},
            {"label": "2. HMM", "states": np.array([0] * 90 + [1] * 120 + [0] * 90), "cps": [90, 210]},
        ]

    def test_bare_series(self):
        from src.plotting import make_workbench_figure

        fig = make_workbench_figure(np.random.default_rng(0).normal(size=(100, 2)))
        assert [trace.type for trace in fig.data] == ["scatter", "scatter"]

    def test_tracks_share_the_time_axis_under_the_series(self):
        from src.plotting import make_workbench_figure

        signal = np.random.default_rng(0).normal(size=(300, 2))
        truth, tracks = self._tracks()
        fig = make_workbench_figure(signal, tracks, highlight=0, truth_cps=[100, 200])
        heat = next(trace for trace in fig.data if trace.type == "heatmap")
        # one row per track, one column per piece between consecutive boundaries of any track
        assert heat.z.shape == (3, 7)
        assert list(heat.x) == [-0.5, 89.5, 99.5, 119.5, 199.5, 209.5, 249.5, 299.5]
        assert (heat.xaxis, heat.yaxis) == ("x2", "y2") and fig.layout.xaxis.matches == "x2"
        # the change point prediction is grey with ink ticks; the state tracks use the state colours
        assert heat.z[1].min() >= 10 and heat.z[0].max() < 10
        ticks = next(trace for trace in fig.data if trace.type == "scatter" and trace.yaxis == "y2")
        assert [x for x in ticks.x if x is not None] == [119.5, 119.5, 249.5, 249.5]
        labels = fig.layout.yaxis2.ticktext
        assert "<b" in labels[0] and "<b" not in labels[1]
        # the ground truth colours the series: its letters sit on the bands
        assert {a.text for a in fig.layout.annotations if a.yref == "y domain"} == {"<b>A</b>", "<b>B</b>"}

    def test_highlighting_a_run_colours_the_series(self):
        from src.plotting import make_workbench_figure

        signal = np.zeros((300, 1))
        _, tracks = self._tracks()
        cpd = make_workbench_figure(signal, tracks, highlight=1, truth_cps=[100, 200])
        strokes = [s for s in cpd.layout.shapes if s.type == "line" and s.yref == "y domain"]
        assert sorted({s.x0 for s in strokes}) == [99.5, 119.5, 199.5, 249.5]
        assert "<b" in cpd.layout.yaxis2.ticktext[1]
        bare = make_workbench_figure(signal, tracks, highlight=None)
        assert not [s for s in bare.layout.shapes if s.yref == "y domain"]


def _panel_renders(ui):
    return [fn for fn in ui.default_config.fns.values() if fn.renderable is not None]


def test_parameter_panels_are_not_rendered_at_page_load():
    """A panel first rendered in a hidden tab, before the series arrives, never shows in Gradio 6.6."""
    import app

    renders = _panel_renders(app.create_app())
    assert len(renders) == 2  # Workbench and Online
    for fn in renders:
        events = {event for _, event in fn.targets}
        assert events == {"change"}


def test_parameter_panels_render_one_at_a_time():
    """Two renders at once in a session fail: they share the dictionary of its components."""
    import app

    renders = _panel_renders(app.create_app())
    assert len({fn.concurrency_id for fn in renders}) == 1
    assert {fn.concurrency_limit for fn in renders} == {1}


def test_gradio_leaves_no_event_loop_open(monkeypatch):
    """Dropped loops print "Invalid file descriptor: -1" in the log of the Space at every start."""
    import asyncio

    from gradio.routes import App

    import app

    opened = []
    new_event_loop = asyncio.new_event_loop

    def spy():
        opened.append(new_event_loop())
        return opened[-1]

    monkeypatch.setattr(asyncio, "new_event_loop", spy)
    App.create_app(app.create_app())
    for loop in opened:
        loop.close()
    assert not opened
