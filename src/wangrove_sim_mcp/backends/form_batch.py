"""Bounded passive checks for Wangrove's inline, primitive Form exports.

The input is a deliberately small subset of MJCF. Validate and serialize a
fresh document before the native parser sees anything. An isolated interpreter
per item keeps a native warning, crash or timeout out of the MCP stdio stream.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
from xml.etree import ElementTree as ET

MAX_MODELS = 12
MAX_XML = 64 * 1024
MAX_STEPS = 1000
TIMEOUT_SECONDS = 8
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")
# A reference to a joint is an identifier, never a file name. No asset,
# extension, mesh, texture, include, plugin, replicate or allocation settings.
_SCHEMA = {
    "mujoco": ({"compiler", "option", "worldbody", "actuator", "custom"}, {"model"}),
    "compiler": (set(), {"angle", "autolimits", "inertiafromgeom"}),
    "option": (set(), {"timestep", "gravity", "integrator"}),
    "worldbody": ({"body", "geom"}, set()),
    "body": ({"body", "geom", "joint", "inertial", "site"}, {"name", "pos", "quat", "euler"}),
    "inertial": (set(), {"pos", "mass", "diaginertia", "quat"}),
    "geom": (set(), {"name", "type", "pos", "size", "quat", "euler", "fromto", "mass",
                     "density", "friction", "contype", "conaffinity", "rgba"}),
    "site": (set(), {"name", "pos", "size", "rgba"}),
    "joint": (set(), {"name", "type", "axis", "pos", "limited", "range", "armature",
                      "damping", "frictionloss", "actuatorfrcrange", "actuatorfrclimited"}),
    "actuator": ({"motor"}, set()),
    "motor": (set(), {"name", "joint", "gear", "ctrlrange", "ctrllimited", "forcerange", "forcelimited"}),
    "custom": ({"numeric"}, set()),
    "numeric": (set(), {"name", "data"}),
}
_LIMITS = {"body": 48, "joint": 24, "geom": 64, "motor": 24, "site": 12, "numeric": 48,
           "compiler": 1, "option": 1, "worldbody": 1, "actuator": 1, "custom": 1}
_LITERALS = {
    "integrator": {"Euler", "implicitfast", "implicit", "RK4"},
    "angle": {"radian"}, "contype": {"0", "1"}, "conaffinity": {"0", "1"},
    **{k: {"true", "false"} for k in ("autolimits", "limited", "ctrllimited",
                                      "forcelimited", "actuatorfrclimited", "inertiafromgeom")},
}
_VECTOR_LENGTHS = {
    "axis": (3,), "pos": (3,), "gravity": (3,), "quat": (4,), "diaginertia": (3,),
    "euler": (3,), "fromto": (6,), "size": (1, 2, 3), "friction": (1, 2, 3), "rgba": (4,),
    "gear": (1, 6), "range": (2,), "actuatorfrcrange": (2,), "ctrlrange": (2,),
    "forcerange": (2,), "data": range(1, 33),
}


def _attribute(tag: str, key: str, value: str) -> None:
    if key in {"name", "model", "joint"}:
        if not ID_PATTERN.fullmatch(value):
            raise ValueError("Invalid model or component name.")
    elif key == "type":
        options = {"hinge", "slide"} if tag == "joint" else {"box", "capsule", "sphere", "cylinder"}
        if value not in options:
            raise ValueError("Unsupported Form joint or geometry.")
    elif key in _LITERALS:
        if value not in _LITERALS[key]:
            raise ValueError("Unsupported Form option.")
    else:
        parts = value.split()
        if len(parts) not in _VECTOR_LENGTHS.get(key, (1,)):
            raise ValueError("Invalid numeric vector length.")
        for part in parts:
            if len(part) > 32 or not NUMBER.fullmatch(part) or not abs(float(part)) <= 1e6:
                raise ValueError("Numeric value outside Form profile.")
        if key == "timestep" and not 0.0001 <= float(value) <= 0.01:
            raise ValueError("Timestep must be 0.0001..0.01 seconds.")


def validate_form(xml: str) -> str:
    if (not xml.isascii() or len(xml) > MAX_XML or any(s in xml for s in ("<!", "<?", "&", "xmlns"))):
        raise ValueError("Expected bounded ASCII MJCF without directives, entities or namespaces.")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError("Malformed MJCF.") from exc
    if root.tag != "mujoco":
        raise ValueError("Expected a mujoco root.")
    count: Counter[str] = Counter()

    def check(el: ET.Element, level: int) -> None:
        count[el.tag] += 1
        if level > 16 or count[el.tag] > _LIMITS.get(el.tag, 48):
            raise ValueError("Form tree exceeds component or depth limits.")
        if (el.text or "").strip() or (el.tail or "").strip():
            raise ValueError("Element text is not part of the Form profile.")
        allowed, attrs = _SCHEMA[el.tag]
        if not attrs.issuperset(el.attrib):
            raise ValueError("Unsupported Form attribute.")
        for key, value in el.attrib.items():
            _attribute(el.tag, key, value)
        for child in el:
            if child.tag not in allowed:
                raise ValueError("Unsupported Form element.")
            check(child, level + 1)

    check(root, 0)
    if not (count["worldbody"] and count["body"] and count["joint"] and count["geom"]):
        raise ValueError("An articulated body with primitive geometry is required.")
    return ET.tostring(root, encoding="unicode")


def _motion(row: dict) -> dict:
    if "trajectory" not in row and "targets" not in row:
        return {}
    q = row.get("trajectory")
    if not isinstance(q, list) or len(q) != 108:
        raise ValueError("Lamp telemetry requires exactly 108 joint poses.")
    payload = {"trajectory": q}
    if "targets" in row:
        payload["targets"] = row["targets"]
    for key, frames in payload.items():
        width = 9 if key == "trajectory" else 3
        if not isinstance(frames, list) or len(frames) != 108:
            raise ValueError("Lamp motion arrays must be synchronized.")
        for pose in frames:
            if (not isinstance(pose, list) or len(pose) != width
                    or any(type(v) not in (int, float) or not -10 <= v <= 10 for v in pose)):
                raise ValueError("Invalid lamp pose, units or bounds.")
    return payload


def _run(xml: str, steps: int, motion: dict) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="wg-form-") as scratch:
        completed = subprocess.run(
            [sys.executable, "-P", str(Path(__file__).resolve().with_name("form_worker.py"))],
            input=json.dumps({"xml": xml, "steps": steps, **motion}), text=True,
            cwd=scratch, capture_output=True, check=True, timeout=TIMEOUT_SECONDS,
        )
    result = json.loads(completed.stdout)
    if result["status"] == "succeeded":
        metrics = result["metrics"]
        if (not result["engine_version"] or metrics["steps_executed"] != steps
                or metrics["solver_warnings"] != 0 or metrics["dofs"] < 1
                or (motion and metrics["trajectory_frames"] != 108)
                or ("targets" in motion and metrics["max_grip_error_m"] < 0)
                or not all(math.isfinite(v) for v in metrics.values())
                or not math.isclose(metrics["simulated_seconds"], steps * metrics["timestep_s"])):
            raise ValueError("Invalid Form evidence.")
    elif result["status"] not in {"failed", "unavailable"}:
        raise ValueError("Invalid execution status.")
    return result


def simulate(models: list[dict[str, Any]], steps: int) -> list[dict[str, Any]]:
    """Batch shape errors fail early. Bad individual models never affect siblings."""
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"steps must be 1..{MAX_STEPS}.")
    if not isinstance(models, list) or not 1 <= len(models) <= MAX_MODELS:
        raise ValueError(f"Expected 1..{MAX_MODELS} models.")
    seen = set()
    for row in models:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not ID_PATTERN.fullmatch(row["id"]):
            raise ValueError("Invalid Form model identifier.")
        if row["id"] in seen:
            raise ValueError("Duplicate Form model identifier.")
        seen.add(row["id"])
    results = []
    for row in models:
        item = {"id": row["id"], "sha256": None, "metrics": {}, "engine_version": None}
        results.append(item)
        try:
            xml = row.get("xml")
            if set(row) - {"id", "xml", "trajectory", "targets"} or not isinstance(xml, str) or len(xml) > MAX_XML:
                raise ValueError("Expected id, xml (up to 64 KiB) and optional lamp motion.")
            item["sha256"] = hashlib.sha256(xml.encode("utf-8")).hexdigest()
            clean = validate_form(xml)
            motion = _motion(row)
            if motion:
                canonical = json.dumps(motion, sort_keys=True, separators=(",", ":"), allow_nan=False)
                item["motion_sha256"] = hashlib.sha256(canonical.encode("ascii")).hexdigest()
        except ValueError as exc:
            item.update(status="rejected", error=str(exc))
            continue
        try:
            item.update(_run(clean, steps, motion))
        except subprocess.TimeoutExpired:
            item.update(status="failed", error="Form solver timed out.")
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, OverflowError):
            item.update(status="failed", error="Form worker did not return valid evidence.")
    return results
