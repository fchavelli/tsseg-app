"""What the demo starts from for each online detector.

The defaults of tsseg are set for long streams. The series of the demo have a
few thousand points: ``values`` replaces a default where a recording that short
needs it, ``show`` names the parameters that change the alarms most, shown
first, and ``help`` says in one sentence what they do.
"""

from __future__ import annotations

from typing import Any

ONLINE_PRESETS: dict[str, dict[str, Any]] = {}


def preset(name: str) -> dict[str, Any]:
    """The preset of a detector (name without its ``Detector`` suffix), possibly empty."""
    return ONLINE_PRESETS.get(name, {})


def apply_preset(name: str, params: list[dict]) -> tuple[list[dict], list[dict]]:
    """The parameters shown first and the others, with the start values and help of the demo."""
    own = preset(name)
    values, texts, first = own.get("values", {}), own.get("help", {}), own.get("show", [])
    out = {}
    for param in params:
        param = dict(param)
        key = param["name"]
        if key in values:
            param["library_default"] = param["default"]
            param["default"] = values[key]
        if key in texts:
            param["description"] = texts[key]
        out[key] = param
    if not first:
        return list(out.values()), []
    return [out[k] for k in first if k in out], [v for k, v in out.items() if k not in first]
