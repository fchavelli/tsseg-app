"""What the demo starts from for each online detector.

The defaults of tsseg are set for long streams. The series of the demo have a
few thousand points: ``values`` replaces a default where a recording that short
needs it, and ``mocap`` where the cycles of the MoCap trials do (chosen on these
trials, so kept to them). ``show`` names the parameters that change the alarms
most, shown first, ``help`` says in one sentence what they do, and ``note`` what
to expect of the detector.
"""

from __future__ import annotations

from typing import Any

# Shared by the detectors that set their threshold on the first points of the stream
_FLOOR = "Lowest threshold allowed: it only counts when it is above the one set on the first points."
_FACTOR = "Higher values give fewer alarms, lower values catch smaller changes."
_CALIBRATION = "Points at the start used to learn what normal looks like: at least one full cycle, and no change."

ONLINE_PRESETS: dict[str, dict[str, Any]] = {
    "GridCP": {
        "show": ["threshold_factor", "n_calibration", "score"],
        "help": {
            "threshold": _FLOOR,
            "threshold_factor": _FACTOR,
            "n_calibration": _CALIBRATION,
            "score": "Look for changes of level only, or of level and spread.",
        },
    },
    "FOCuS": {
        "mocap": {"threshold_factor": 12.0, "n_calibration": 400},
        "show": ["threshold_factor", "n_calibration", "raise_after_change"],
        "help": {
            "threshold_factor": _FACTOR,
            "n_calibration": _CALIBRATION,
            "raise_after_change": "Less sensitive just after an alarm, to avoid series of alarms.",
            "threshold": _FLOOR,
            "sigma": "None: one scale per channel, from the first points. A number changes little.",
            "projection_dim": "Changes the computing time, rarely the alarms.",
        },
        "note": "FOCuS learns the scale once, on the first points: larger movements later raise many alarms.",
    },
    "OCD": {
        # 50 times the Monte Carlo thresholds of 4 channels: MoCap points are far from independent
        "mocap": {"thresholds": (450.0, 1200.0, 1200.0)},
        "show": ["thresholds", "n_baseline"],
        "help": {
            "thresholds": "How strong the evidence must be, for the three statistics: higher values give fewer alarms.",
            "n_baseline": "Points used to learn what is normal, at the start and after each alarm. No alarm meanwhile.",
            "patience": "Only used when thresholds is None, and it moves them little.",
        },
    },
    "BOCDOnline": {
        "mocap": {"alpha": 10.0, "min_distance": 300},
        "show": ["min_distance", "alpha", "hazard_lambda"],
        "help": {
            "min_distance": "Shortest segment that can be reported.",
            "alpha": "Higher values give fewer and later alarms, and miss small changes.",
            "hazard_lambda": "Expected length of a segment. It hardly changes the alarms; keep it above 100.",
        },
    },
    "BOCPDMS": {
        "mocap": {"max_lag": 1, "min_distance": 800},
        "show": ["min_distance", "prior_var_scale", "max_lag"],
        "help": {
            "min_distance": "Shortest segment expected. A change closer than this to the last alarm is never reported.",
            "prior_var_scale": "Higher values raise more alarms. The right value depends on the units of the data.",
            "max_lag": "Past points used to predict the next one: 1 reacts to changes of speed, 3 to sudden jerks.",
        },
    },
    "NEWMA": {
        # The default of 250 points needs segments of 1,500 points or more
        "values": {"window_size": 100},
        "show": ["window_size", "threshold_coef", "min_distance"],
        "help": {
            "window_size": "Recent points compared with the older ones: at most a sixth of the shortest segment.",
            "threshold_coef": "Higher values give fewer alarms. Above 3, only sudden and large changes are left.",
            "min_distance": "Alarms closer than this to the previous one are dropped.",
            "threshold": "Replaces the automatic threshold. Too low a value silences the detector.",
        },
    },
    "ChangeFinderOnline": {
        "mocap": {"smooth_window": 100, "threshold": -1.0},
        "show": ["smooth_window", "threshold", "discount"],
        "help": {
            "smooth_window": "Points averaged before deciding. About half a cycle works well; longer is later.",
            "threshold": "Higher values give fewer alarms; negative values are normal. None: set from the scores.",
            "discount": "How fast the past is forgotten: 0.005 remembers about 200 points, 0.01 about 100.",
            "threshold_factor": "Only used when threshold is None.",
        },
    },
    "NPFOCuS": {
        "mocap": {"probation": 200, "n_calibration": 500},
        "show": ["threshold_factor", "n_calibration", "probation"],
        "help": {
            "threshold_factor": _FACTOR,
            "n_calibration": _CALIBRATION + " Keep it above probation.",
            "probation": "Points used to learn the range of the values, at the start and after each alarm.",
            "threshold_sum": _FLOOR,
            "threshold_max": _FLOOR,
        },
    },
    "FLOSS": {
        # The default window of 10,000 points is longer than the series of the demo
        "values": {"sliding_window_size": 750},
        "mocap": {"window_size": 40, "normalize": False},
        "show": ["sliding_window_size", "window_size", "threshold"],
        "help": {
            "sliding_window_size": "Recent points compared, one change at most. No alarm comes before this many.",
            "window_size": "Length of the patterns compared. Alarms come at least 5 times this length after a change.",
            "threshold": "Higher values give more alarms (0.3 to 0.9).",
        },
        "note": "FLOSS is slow (about 15 seconds for 5,000 points) and looks for changes of shape, not of level.",
    },
    "Bagel": {
        "mocap": {"threshold_factor": 3.0},
        "show": ["threshold_factor", "n_calibration", "change_scale"],
        "help": {
            "threshold": _FLOOR,
            "threshold_factor": _FACTOR,
            "n_calibration": _CALIBRATION + " Keep it well above n_warmup.",
            "change_scale": "Expected size of the changes. Lower values need a change that lasts longer.",
            "sigma": "Only used when variance is known.",
            "time_scale": "Only used by the slope model.",
        },
    },
    "MSSA": {
        "show": ["base_size", "threshold_factor", "lag"],
        "help": {
            "base_size": "Points used to learn what is normal. No alarm meanwhile: keep it below a segment.",
            "threshold_factor": "Higher values give fewer alarms.",
            "lag": "Length of the short window compared with the past. A longer one sees slower movements.",
        },
    },
    "ClaSS": {
        "values": {"sliding_window_size": 3000},
        "show": ["window_size", "threshold", "sliding_window_size"],
        "help": {
            "window_size": "Length of the pattern to compare: one cycle or less. A name is a method that learns it.",
            "threshold": "How sure the test must be: 1e-10 gives more alarms than 1e-50, and more false ones.",
            "sliding_window_size": "Points kept in memory. Below 12 times window_size, no alarm can be raised.",
        },
        "note": "ClaSS places changes well but reports them late: 6.5 times window_size after the change at best.",
    },
}


def preset(name: str) -> dict[str, Any]:
    """The preset of a detector (name without its ``Detector`` suffix), possibly empty."""
    return ONLINE_PRESETS.get(name, {})


def start_values(name: str, mocap: bool = False) -> dict[str, Any]:
    """The values that replace the defaults of tsseg."""
    own = preset(name)
    return {**own.get("values", {}), **(own.get("mocap", {}) if mocap else {})}


def apply_preset(name: str, params: list[dict], mocap: bool = False) -> tuple[list[dict], list[dict]]:
    """The parameters shown first and the others, with the start values and help of the demo."""
    own = preset(name)
    values, texts, first = start_values(name, mocap), own.get("help", {}), own.get("show", [])
    out = {}
    for param in params:
        param = dict(param)
        key = param["name"]
        if key in values:
            param["library_default"] = param["default"]
            param["default"] = values[key]
        elif key == "random_state" and param["default"] is None:
            param["default"] = 0  # two runs then differ by their parameters only
        if key in texts:
            param["description"] = texts[key]
        out[key] = param
    if not first:
        return list(out.values()), []
    return [out[k] for k in first if k in out], [v for k, v in out.items() if k not in first]
