"""Local, revision-scoped scene and simulation evidence service.

The drop-test template accepts only bounded synthetic parameters. Form batches
accept an allowlisted subset of primitive MJCF without paths, assets or plugins.
There is no caller-supplied code or robot control.
State is stored under a server-configured local directory. Run records are
immutable and every scene change creates a new revision.

One service instance owns the state directory (the stdio server is a single
process). Its lock and atomic JSON replacements protect updates within that
process; sharing a directory between concurrent servers is not supported.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import importlib
import json
import math
import os
import re
import tempfile
from threading import RLock
from typing import Any, Callable
from uuid import uuid4

from .backends import form_batch


DEFAULT_PARAMETERS: dict[str, float] = {
    "drop_x_m": 0.0,
    "target_x_m": 0.18,
    "target_half_width_m": 0.06,
    "drop_height_m": 0.25,
    "object_radius_m": 0.015,
    "friction": 0.8,
    "mass_kg": 0.02,
}

# Absolute bounds keep the initial scene physically meaningful and work bounded.
PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "drop_x_m": (-2.0, 2.0),
    "target_x_m": (-2.0, 2.0),
    "target_half_width_m": (0.025, 0.5),
    "drop_height_m": (0.03, 1.5),
    "object_radius_m": (0.005, 0.1),
    "friction": (0.0, 2.0),
    "mass_kg": (0.001, 2.0),
}

TEMPLATE = "drop-test"
MAX_STEPS = 10_000
MAX_SEED = 2**32 - 1
MAX_RESULT_BYTES = 1_000_000
ENGINE_NAMES = ("mujoco", "isaac")
SUCCESS = "succeeded"
RUN_STATUSES = {SUCCESS, "failed", "unavailable"}
Backend = tuple[Callable[[], dict[str, Any]], Callable[[dict[str, float], int, int], dict[str, Any]]]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _identifier(value: str, kind: str) -> str:
    if not isinstance(value, str) or re.fullmatch(fr"{kind}_[0-9a-f]{{32}}", value) is None:
        raise ValueError(f"Invalid {kind} identifier.")
    return value


def _strict_integer(name: str, value: int, lower: int, upper: int) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer between {lower} and {upper}.")
    return value


def validate_parameters(
    parameters: dict[str, Any], base: dict[str, float] | None = None
) -> dict[str, float]:
    """Merge a strict patch with a known base, enforcing finite SI values."""
    if not isinstance(parameters, dict):
        raise ValueError("parameters must be an object.")
    unknown = set(parameters) - DEFAULT_PARAMETERS.keys()
    if unknown:
        raise ValueError("Unknown parameter(s): " + ", ".join(sorted(map(str, unknown))))
    merged = dict(DEFAULT_PARAMETERS if base is None else base)
    merged.update(parameters)
    for key, (lower, upper) in PARAMETER_BOUNDS.items():
        value = merged.get(key)
        # bool is a subclass of int; it is not a physical quantity.
        if type(value) not in (int, float):
            raise ValueError(f"{key} must be numeric.")
        if not lower <= value <= upper:
            raise ValueError(f"{key} must be finite and between {lower} and {upper}.")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite.")
        merged[key] = value
    if merged["object_radius_m"] >= merged["target_half_width_m"]:
        raise ValueError("object_radius_m must be smaller than target_half_width_m.")
    if merged["object_radius_m"] >= merged["drop_height_m"]:
        raise ValueError("drop_height_m must exceed object_radius_m.")
    return merged


def _atomic_json(path: Path, document: dict[str, Any]) -> None:
    """Write complete JSON before replacing the old record; never follow symlinks."""
    data = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    fd, temp_path = tempfile.mkstemp(prefix=".record-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(data + "\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Record not found.")
    try:
        with path.open(encoding="utf-8") as file:
            result = json.load(file)
        if not isinstance(result, dict):
            raise ValueError("Invalid record.")
        return result
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError("Unreadable record.") from exc


def _default_backend(engine: str) -> Backend:
    module = importlib.import_module(f".backends.{engine}", package=__package__)
    return getattr(module, f"{engine}_status"), getattr(module, f"run_{engine}")


def _failed_result(engine: str, status: str, reason: str) -> dict[str, Any]:
    return {
        "status": status, "engine": engine, "engine_version": None,
        "metrics": {}, "reason": reason,
    }


def _numeric_deltas(
    baseline: dict[str, Any], candidate: dict[str, Any], prefix: str = ""
) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for name in sorted(baseline.keys() & candidate.keys()):
        left, right = baseline[name], candidate[name]
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(left, dict) and isinstance(right, dict):
            deltas.update(_numeric_deltas(left, right, key))
        elif type(left) in (int, float) and type(right) in (int, float):
            try:
                difference = float(right - left)
            except (OverflowError, ValueError):
                continue
            if math.isfinite(difference):
                deltas[key] = difference
    return deltas


class SimulationService:
    """Stateful service with explicit versioned evidence and allowlisted backends."""

    def __init__(
        self,
        state_dir: str | Path,
        backends: dict[str, Backend] | None = None,
    ) -> None:
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.scene_dir = self.state_dir / "scenes"
        self.run_dir = self.state_dir / "runs"
        self.batch_dir = self.state_dir / "form_batches"
        for path in (self.state_dir, self.scene_dir, self.run_dir, self.batch_dir):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = RLock()
        # Dependency injection is server-side only; callers never pass backend functions.
        self._backends = dict(backends or {})

    def _backend(self, engine: str) -> Backend:
        if engine not in ENGINE_NAMES:
            raise ValueError("engine must be either 'mujoco' or 'isaac'.")
        return self._backends[engine] if engine in self._backends else _default_backend(engine)

    def backend_status(self) -> dict[str, Any]:
        backends: dict[str, Any] = {}
        for engine in ENGINE_NAMES:
            try:
                status_fn, _ = self._backend(engine)
                value = status_fn()
                if not isinstance(value, dict):
                    raise TypeError("backend status is not an object")
                json.dumps(value, allow_nan=False)
                backends[engine] = {**value, "engine": engine}
            except ImportError:
                backends[engine] = {"engine": engine, "available": False, "status": "unavailable"}
            except Exception as exc:
                backends[engine] = {
                    "engine": engine, "available": False, "status": "failed",
                    "reason": f"Backend status error ({type(exc).__name__}).",
                }
        return {
            "backends": backends, "template": TEMPLATE, "max_steps": MAX_STEPS,
            "form_batch": {
                "engine": "mujoco", "max_models": form_batch.MAX_MODELS,
                "max_steps": form_batch.MAX_STEPS, "max_xml_bytes": form_batch.MAX_XML,
                "profile": "WG.FormPrimitives/1",
            },
        }

    def form_batch_simulate(
        self, models: list[dict[str, Any]], steps: int = 120,
    ) -> dict[str, Any]:
        """Pin each result to its own model digest, never to a drop-test revision."""
        started = _now()
        with self._lock:
            rows = form_batch.simulate(models, steps)
            batch_id = f"batch_{uuid4().hex}"
            record = {
                "batch_id": batch_id,
                "profile": "WG.FormPrimitives/1",
                "engine": "mujoco",
                "simulation_only": True,
                "evidence_scope": "passive-model-and-optional-inverse-dynamics",
                "control": "zero",
                "steps": steps,
                "started_at": started,
                "finished_at": _now(),
                "results": rows,
                "counts": {
                    status: sum(r["status"] == status for r in rows)
                    for status in ("succeeded", "failed", "unavailable", "rejected")
                },
            }
            _atomic_json(self.batch_dir / (batch_id + ".json"), record)
            return record

    def form_batch_get(self, batch_id: str) -> dict[str, Any]:
        with self._lock:
            record = _read_json(self.batch_dir / (_identifier(batch_id, "batch") + ".json"))
            if record.get("batch_id") != batch_id or record.get("profile") != "WG.FormPrimitives/1":
                raise ValueError("Invalid Form batch record.")
            return record

    def _scene_path(self, scene_id: str) -> Path:
        return self.scene_dir / (_identifier(scene_id, "scene") + ".json")

    def _run_path(self, run_id: str) -> Path:
        return self.run_dir / (_identifier(run_id, "run") + ".json")

    def _scene(self, scene_id: str) -> dict[str, Any]:
        scene = _read_json(self._scene_path(scene_id))
        if scene.get("scene_id") != scene_id or scene.get("template") != TEMPLATE:
            raise ValueError("Invalid scene record.")
        return scene

    def _scene_view(self, scene: dict[str, Any], revision: int | None) -> dict[str, Any]:
        current = scene["current_revision"]
        rev = current if revision is None else _strict_integer("revision", revision, 1, current)
        record = scene["revisions"][rev - 1]
        if record["revision"] != rev:
            raise ValueError("Invalid scene revision record.")
        runs = []
        for path in self.run_dir.glob("run_*.json"):
            try:
                run = _read_json(path)
            except ValueError:
                continue
            if run.get("scene_id") == scene["scene_id"] and run.get("revision") == rev:
                runs.append({key: run[key] for key in ("run_id", "engine", "status", "seed", "requested_steps")})
        runs.sort(key=lambda run: run["run_id"])
        recorded = any(r["status"] == SUCCESS for r in runs)
        return {
            "scene_id": scene["scene_id"],
            "name": scene["name"],
            "template": scene["template"],
            "current_revision": current,
            "revision": rev,
            "parent_revision": record["parent_revision"],
            "parameters": dict(record["parameters"]),
            "created_at": record["created_at"],
            # Only runs for this exact revision can be displayed as evidence.
            "simulation_evidence": "recorded" if recorded else "unverified",
            "runs": runs,
        }

    def scene_create(self, name: str, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
            raise ValueError("name must contain between 1 and 120 characters.")
        params = validate_parameters({} if parameters is None else parameters)
        scene_id = f"scene_{uuid4().hex}"
        scene = {
            "schema_version": 1,
            "scene_id": scene_id,
            "name": name.strip(),
            "template": TEMPLATE,
            "current_revision": 1,
            "revisions": [{
                "revision": 1,
                "parent_revision": None,
                "parameters": params,
                "created_at": _now(),
            }],
        }
        with self._lock:
            _atomic_json(self._scene_path(scene_id), scene)
            return self._scene_view(scene, revision=1)

    def scene_get(self, scene_id: str, revision: int | None = None) -> dict[str, Any]:
        with self._lock:
            return self._scene_view(self._scene(scene_id), revision)

    def scene_patch(
        self, scene_id: str, base_revision: int, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        with self._lock:
            scene = self._scene(scene_id)
            current = scene["current_revision"]
            _strict_integer("base_revision", base_revision, 1, current)
            if base_revision != current:
                raise ValueError("Revision conflict: refresh the scene before editing.")
            base = scene["revisions"][-1]["parameters"]
            params = validate_parameters(parameters, base)
            if params == base:
                raise ValueError("No parameter changed.")
            revision = current + 1
            scene["revisions"].append({
                "revision": revision,
                "parent_revision": current,
                "parameters": params,
                "created_at": _now(),
            })
            scene["current_revision"] = revision
            _atomic_json(self._scene_path(scene_id), scene)
            return self._scene_view(scene, revision)

    def simulation_run(
        self, scene_id: str, revision: int, engine: str = "mujoco",
        seed: int = 0, steps: int = 1000,
    ) -> dict[str, Any]:
        if engine not in ENGINE_NAMES:
            raise ValueError("engine must be either 'mujoco' or 'isaac'.")
        _strict_integer("seed", seed, 0, MAX_SEED)
        _strict_integer("steps", steps, 1, MAX_STEPS)
        with self._lock:
            if revision is None:
                raise ValueError("An explicit scene revision is required for simulation.")
            scene = self._scene(scene_id)
            selected = self._scene_view(scene, revision)
        # A patch while a simulation is running cannot mutate the selected snapshot.
        params = dict(selected["parameters"])
        started = _now()
        try:
            _, run_fn = self._backend(engine)
            result = run_fn(dict(params), seed, steps)
            if not isinstance(result, dict) or result.get("status") not in RUN_STATUSES:
                raise ValueError("Invalid backend result status.")
            if result.get("engine", engine) != engine:
                raise ValueError("Backend returned inconsistent engine identifier.")
            version = result.get("engine_version") or result.get("version")
            if result["status"] == SUCCESS and (
                not isinstance(version, str) or not version.strip()
                or not isinstance(result.get("metrics"), dict)
                or type(result["metrics"].get("task_passed")) is not bool
            ):
                raise ValueError("Successful simulation requires engine version and task outcome metrics.")
            # Reject non-JSON, NaN/Infinity, and implausibly large evidence records.
            encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True)
            if len(encoded.encode("utf-8")) > MAX_RESULT_BYTES:
                raise ValueError("Backend result too large.")
            # Match what persistence returns rather than retaining live backend objects.
            result = json.loads(encoded)
        except ImportError:
            result = _failed_result(engine, "unavailable", "Optional backend dependency is unavailable.")
            version = None
        except Exception as exc:
            result = _failed_result(engine, "failed", f"Backend execution error ({type(exc).__name__}).")
            version = None
        run_id = f"run_{uuid4().hex}"
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "scene_id": scene_id,
            "revision": selected["revision"],
            "template": TEMPLATE,
            "parameters": params,
            "engine": engine,
            "engine_version": version,
            "seed": seed,
            "requested_steps": steps,
            "status": result["status"],
            "metrics": result.get("metrics", {}) if result["status"] == SUCCESS else {},
            "backend_result": result,
            "started_at": started,
            "finished_at": _now(),
            "evidence_scope": "simulation-only",
        }
        with self._lock:
            _atomic_json(self._run_path(run_id), record)
        return record

    def run_get(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            record = _read_json(self._run_path(run_id))
            if record.get("run_id") != run_id:
                raise ValueError("Invalid run record.")
            return record

    def compare_runs(self, baseline_run_id: str, candidate_run_id: str) -> dict[str, Any]:
        baseline = self.run_get(baseline_run_id)
        candidate = self.run_get(candidate_run_id)
        changed = {
            key: {"baseline": value, "candidate": candidate["parameters"][key]}
            for key, value in baseline["parameters"].items()
            if value != candidate["parameters"][key]
        }
        comparison: dict[str, Any] = {
            "baseline_run_id": baseline_run_id,
            "candidate_run_id": candidate_run_id,
            "baseline_revision": baseline["revision"],
            "candidate_revision": candidate["revision"],
            "changed_parameters": changed,
            "comparable": False,
            "reasons": [],
            "evidence_scope": "simulation-only",
        }
        if baseline["status"] != SUCCESS or candidate["status"] != SUCCESS:
            comparison["reasons"].append("Both runs must contain successful simulation evidence.")
        for key in ("scene_id", "template", "engine", "engine_version", "seed", "requested_steps"):
            if baseline[key] != candidate[key]:
                comparison["reasons"].append(f"Different {key}.")
        # Never silently compare or score incompatible or unsuccessful runs.
        if comparison["reasons"]:
            return comparison
        if not baseline["engine_version"] or not candidate["engine_version"]:
            comparison["reasons"].append("Engine version is unavailable.")
            return comparison
        comparison["comparable"] = True
        comparison["baseline_metrics"] = baseline["metrics"]
        comparison["candidate_metrics"] = candidate["metrics"]
        comparison["metric_deltas"] = _numeric_deltas(baseline["metrics"], candidate["metrics"])
        # Multiple changed inputs are allowed for exploration, but not evidence of a
        # single factor's independent causal effect.
        comparison["changed_parameter_count"] = len(changed)
        return comparison
