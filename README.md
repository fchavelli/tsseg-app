---
title: tsseg
emoji: 📈
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "6.6.0"
python_version: "3.10"
app_file: app.py
pinned: false
---

# tsseg-app - Interactive Time Series Segmentation

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://gradio.app"><img src="https://img.shields.io/badge/Gradio-6.x-orange?style=for-the-badge&logo=gradio" alt="Gradio"></a>
  <a href="https://huggingface.co/spaces/fchavelli/tsseg"><img src="https://img.shields.io/badge/🤗-HuggingFace%20Space-yellow?style=for-the-badge" alt="HF Space"></a>
  <a href="https://github.com/fchavelli/tsseg/blob/main/LICENSE"><img src="https://img.shields.io/github/license/fchavelli/tsseg?color=blue&style=for-the-badge" alt="License"></a>
</p>

An interactive web application for **Time Series Segmentation**, powered by [tsseg](https://github.com/fchavelli/tsseg) and deployed on [HuggingFace Spaces](https://huggingface.co/spaces/fchavelli/tsseg).

## Features

- **30+ segmentation algorithms** - Change Point Detection & State Detection
- **Upload your own data** - CSV with optional ground truth labels
- **Built-in datasets** - MoCap (CMU 86) and reproducible synthetic series with recurring states
- **One workbench** - the series stays on screen while you pick it, run detectors and compare them
- **Dynamic parameter tuning** - interactive sliders, dropdowns, and text inputs
- **Multi-algorithm comparison** - one segmentation track per run under the series, on the same time axis
- **Online segmentation** - a causal replay you play like a video: alarms appear when the detector raises them, scored with F1 under a deadline
- **Standard metrics** - F1, Covering, ARI, NMI, SMS, and an SMS error-type breakdown, computed as each run ends
- **Export results** - download predictions and scores as CSV
- **Taxonomy** - the interactive map of the detectors from the [documentation](https://fchavelli.github.io/tsseg/taxonomy.html): search procedure × homogeneity criterion
- **Same look as the documentation** - palette, type, light and dark modes of [fchavelli.github.io/tsseg](https://fchavelli.github.io/tsseg/)

## Quick Start

### Online (HuggingFace Spaces)

👉 **[huggingface.co/spaces/fchavelli/tsseg](https://huggingface.co/spaces/fchavelli/tsseg)**

### Local

```bash
git clone https://github.com/fchavelli/tsseg-app.git
cd tsseg-app
make install
make run
```

The app will be available at `http://localhost:7860`.

## Architecture

```
tsseg-app/
├── app.py                  # Main Gradio application
├── requirements.txt        # Dependencies (for HF Spaces)
├── pyproject.toml          # Project metadata
├── Makefile                # Dev commands
├── src/
│   ├── algorithms.py       # Detector discovery & introspection
│   ├── about_data.py       # Licences, sources, metric and dataset tables (About tab)
│   ├── data.py             # Data loading (synthetic, MoCap, CSV)
│   ├── home.py             # Top bar, Home tab and tab headings (HTML)
│   ├── metrics.py          # Evaluation metrics wrapper
│   ├── online.py           # Per-session streaming replay, payloads of the player
│   ├── online_presets.py   # Start values of the online detectors for series of a few thousand points
│   ├── online_ui.py        # Online mode of the Workbench: controls and the player (assets/online_player.js)
│   ├── params.py           # Dynamic parameter rendering
│   ├── plotting.py         # Plotly visualization (the workbench canvas and its tracks)
│   ├── scoring.py          # Scores of the workbench runs against the ground truth
│   ├── style.py            # Gradio theme, CSS and head script (look of the documentation)
│   ├── taxonomy.py         # Taxonomy of the documentation (placement, names, complexity)
│   ├── taxonomy_spec.json  # Copy of docs/_ext/tsseg_taxonomy.py (scripts/sync_taxonomy.py)
│   ├── utils.py            # Helpers (state conversion, z-norm, etc.)
│   ├── workbench_ui.py     # Workbench tab: series and detector rail, canvas, runs table
│   └── config/             # YAML configs with tunable parameter ranges
│       ├── pelt.yaml
│       ├── binseg.yaml
│       └── ...
├── assets/                 # CSS, SVG figures, logo, vendored taxonomy (taxonomy/)
├── scripts/
│   └── sync_taxonomy.py    # Refresh the taxonomy from a tsseg checkout
├── tests/                  # Test suite
└── .github/workflows/
    └── sync-hf.yml         # CI: auto-deploy to HuggingFace Spaces
```

## Tabs

| Tab | Description |
|-----|-------------|
| **Workbench** | Pick a series (MoCap, synthetic or CSV), choose and tune a detector, run it; every run becomes a track under the series and a scored row in the runs table, with the score chart and the SMS error decomposition below. Its **Online** mode plays the series as a stream: watch alarms arrive, seek, compare estimated changes with alarm times, score detection deadlines |
| **Taxonomy** | The interactive grid of the documentation: every detector by search procedure and homogeneity criterion, with filters, search and a card per method |
| **About** | Detectors of the demo with their place in the taxonomy, time complexity, licence and source; metrics and datasets |

The Workbench keeps the series in view. A rail on the left holds the controls: **1 · Series** (MoCap, synthetic
or CSV, switched in its header), **2 · Detector** (change points or states, switched in its header; the menu card
also describes the detector) with the **Run** button right under it, then **3 · Parameters**, as editable fields,
with their count. The rail stays on screen while the page scrolls, ends at the bottom of the window and scrolls on
its own ("More below" marks controls under its bottom), so a long parameter list never pushes the series off
screen; the Run button stays at the top of the rail while the parameters scroll, and Enter in a parameter field
runs the detector too. Inside the Hugging Face page, which sizes the app to its content, the page scrolls instead.
The sample dataset is loaded on arrival; changing a control of the rail updates the series at
once (the runs of the previous series are cleared). On the right, the canvas shows the series, coloured by the
ground truth or by any run (menu above the canvas, or click a row of the runs table), and one thin track per run
under it: states in the colours of the ground truth, change point predictions in two greys with ink ticks, the
true change points dotted across all tracks. The runs table scores every run with the selected change point
metrics, and the runs with states with the selected state metrics; **Export CSV** saves it with the full
parameters and change points. **Python script** repeats the selected run outside the app (see below).

Detectors carry the names of the documentation (PELT, GGS, Gaussian HMM, …). In the change point menu, state detectors carry a compact **[SD]** badge. Their state labels are still scored with the state metrics after a run.

Synthetic data uses a minimum segment length, distinct channel profiles and a reproducible seed. Level matching at boundaries is optional and off by default because it can hide genuine level changes. Gaussian-process patterns are sampled on a bounded knot grid and interpolated, so the full 10,000-point range stays practical.

## Python script of a run

**Python script** (Workbench, for the run coloured on the canvas or else the last one; its Online mode, once the replay is
computed) downloads a script that repeats the run without the app: the same series and preprocessing, every
parameter of the detector, the seed, and the selected metrics. It then says whether it finds the result shown in the
demo. Its header pins the exact tsseg (the commit when the app installed it from Git) and its numerical dependencies:

```bash
uv run tsseg_run.py    # recreates the environment from the header
python tsseg_run.py    # uses the packages already installed
```

The MoCap series ship with tsseg, so their script is a single file. Synthetic and uploaded series come with it in a
zip, at full precision. Random detectors get a new seed at each run, listed with the parameters of the run. Results
can still differ on another processor or platform for detectors that train a network.

## Online segmentation

Choose **Try online detection** on Home for a reproducible mean-shift example, or pick any series in the Workbench and
switch step 2 to **Online**. This is a streaming replay of a finite series. It uses the real `update` API of tsseg; each
detector receives consecutive blocks without access to future samples. The mode discovers installed detectors tagged
`capability:online`. Multivariate detectors read every channel by default, or the one picked under **Channels**;
univariate detectors need one channel.

**Run** starts the detector with the parameters on screen: the server feeds it the series block after block, as fast
as it can, and sends each alarm with its detection time; any split of a stream into blocks emits the same events. The
browser plays the replay back at 60 frames per second: the playhead reveals the samples and raises each alarm when the
stream reaches its detection time. **Stop** interrupts the detector and the playback; **Run** then starts again from
the first sample. Changing a parameter keeps the replay on screen until the next run. The player lists the
parameters it used, and says when a run raised exactly the alarms of the previous one, or when the threshold in use is
not the one asked for (detectors that set it on the first points of the stream). Pause, the seek bar (or a click on the
plot), **Next alarm**, **Show the end** and the speed (¼× to 4×; 1× plays any series in about 12 seconds) never call
the server. Keys: space plays or pauses, the arrows move by 1 %, `n` jumps to the next alarm, `e` shows the end.
Detector state is private to each browser session.

The defaults of tsseg are set for long streams. For the few thousand points of a demo series, `src/online_presets.py`
replaces some of them and puts the parameters that change the alarms most first; each field then says what the default
of tsseg is.

Batch segmentation uses full-series z-normalization; an online detector reads the raw values. The player draws only the
samples the stream has reached, with the estimated changes and an alarm lane (latency from the estimated change to the
alarm). Series longer than 8,000 points reach the browser as min/max envelopes of a few points each. The alarm log
lists the latest 300 alarms; its CSV export holds every alarm raised so far.

The event log uses zero-based `position`, `detection_time`, `latency = detection_time - position`, and `score`
(empty when the detector supplies no score). Score scales differ between detectors. Warm-up samples count as
stream samples. Reaching the end stops playback without calling batch finalization,
so a detector still warming up may emit no events.

When the playhead reaches the end of a labelled series, **Online scores** shows `OnlineF1Score(max_delay=D)`;
changing D rescores the replay without running the detector again. D starts at a fifth of the median true segment. An
alarm matches a
true change when its detection time falls in `[change, min(change + D, next_change))`; duplicate and late alarms
are false alarms. The scores are F1, precision, recall, mean detection delay, false alarms per 10,000
observed samples, and localization error. Detection delay uses the true change; the event log's latency uses the
estimated location. Delay and localization are undefined when no alarms match. A complete replay joins the runs of the Workbench with the ordinary boundary metrics; those
metrics do not measure alarm delay.

`requirements.txt` and `pyproject.toml` install tsseg from one commit, so that a rebuilt app runs the detectors it was
checked with. Raise the commit in both files to pick up a newer tsseg.

## GPU Algorithms on CPU

PyTorch-based algorithms (Tire, TGLAD, E2USD and Time2State) run on CPU. The app sets `CUDA_VISIBLE_DEVICES=""` automatically. TensorFlow-based detectors (TSCP2 and SNLDS) and Patss are excluded from the app.

## Taxonomy and look

The taxonomy is declared once, in the documentation of tsseg (`docs/_ext/tsseg_taxonomy.py`, rendered by
`docs/_static/js/taxonomy.js`). The app keeps a copy; refresh it after the taxonomy changes in tsseg:

```bash
python scripts/sync_taxonomy.py ../tsseg   # writes src/taxonomy_spec.json and assets/taxonomy/
```

Capabilities (non-guided or guided, multivariate, optional extra) are read at runtime from the estimator tags of the
installed tsseg. The figure of the Home tab, `assets/demo.svg`, is the one of the tsseg README.

## Development

```bash
make install    # Create conda env + install deps
make run        # Start the app locally
make test       # Run tests
make lint       # Check style with ruff
```

## Deployment

The app auto-deploys to HuggingFace Spaces via GitHub Actions on push to `main`. Set the `HF_TOKEN` secret in your GitHub repo settings.

## License

[AGPLv3](https://github.com/fchavelli/tsseg/blob/main/LICENSE)

*Built with [Gradio](https://gradio.app) · Powered by [tsseg](https://github.com/fchavelli/tsseg)*
