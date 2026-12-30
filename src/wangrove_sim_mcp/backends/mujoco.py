"""Native, headless MuJoCo adapter for the bounded drop-test benchmark.

This adapter simulates a sphere falling onto a plane marked with a square
target. The marker is visual only; the solver supplies positions, velocities
and contacts. It does not simulate a robotic arm, ice particles or a cup.
No input is accepted as XML, Python code, or a filesystem path.
"""
from __future__ import annotations

import hashlib
import importlib
import math
import random
from typing import Any

_TIMESTEP_S = 0.002
_SETTLED_SPEED_M_S = 0.01
_SPAWN_JITTER_M = 0.0001
_PARAM_LIMITS = {
    "drop_x_m": (-2.0, 2.0),
    "target_x_m": (-2.0, 2.0),
    "target_half_width_m": (0.025, 0.5),
    "drop_height_m": (0.03, 1.5),
    "object_radius_m": (0.005, 0.1),
    "friction": (0.0, 2.0),
    "mass_kg": (0.001, 2.0),
}
_BENCHMARK = "drop-test"
_LIMITATIONS = (
    "Single rigid sphere and flat collision plane; target marker is non-colliding.",
    "Not a robot, cup, granular ice, policy-training or hardware benchmark.",
    "Determinism is scoped to identical inputs and pinned engine/runtime.",
)


def _native_module() -> tuple[Any | None, str | None]:
    try:
        return importlib.import_module("mujoco"), None
    except (ImportError, OSError) as exc:
        return None, type(exc).__name__
    except Exception as exc:  # Native library loader may report other errors.
        return None, type(exc).__name__


def _version(native: Any) -> str:
    return str(native.mj_versionString())


def mujoco_status() -> dict[str, Any]:
    """Check native solver availability without initializing a graphics context."""
    native, cause = _native_module()
    base: dict[str, Any] = {
        "engine": "mujoco",
        "benchmark": _BENCHMARK,
        "evidence_kind": "native_physics",
        "limitations": list(_LIMITATIONS),
    }
    if native is None:
        return {
            **base,
            "status": "unavailable",
            "available": False,
            "engine_version": None,
            "reason": f"Native mujoco package could not be imported ({cause}).",
        }
    try:
        return {
            **base,
            "status": "available",
            "available": True,
            "engine_version": _version(native),
        }
    except Exception as exc:
        return {
            **base,
            "status": "unavailable",
            "available": False,
            "engine_version": None,
            "reason": f"Could not query native MuJoCo runtime ({type(exc).__name__}).",
        }


def _validate(parameters: dict[str, float], seed: int, steps: int) -> dict[str, float]:
    if not isinstance(parameters, dict) or set(parameters) != set(_PARAM_LIMITS):
        raise ValueError("Parameters must contain exactly the seven drop-test keys.")
    values: dict[str, float] = {}
    for key, (lo, hi) in _PARAM_LIMITS.items():
        raw = parameters[key]
        if isinstance(raw, bool) or not isinstance(raw, (float, int)):
            raise ValueError(f"{key} must be a finite number.")
        # Check range before converting, to avoid converting huge integers.
        if not lo <= raw <= hi:
            raise ValueError(f"{key} outside supported range [{lo}, {hi}].")
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError(f"{key} must be finite.")
        values[key] = number
    radius = values["object_radius_m"]
    if radius >= values["target_half_width_m"] or radius >= values["drop_height_m"]:
        raise ValueError("Object radius must be smaller than target half-width and drop height.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 4294967295].")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 10000:
        raise ValueError("steps must be an integer in [1, 10000].")
    return values


def _model_xml(p: dict[str, float], dx: float, dy: float) -> str:
    # Interpolation is restricted to validated finite numeric values formatted
    # as decimal literals; there is no way to insert tags or arbitrary code.
    n = lambda value: format(value, ".17g")
    xpos = n(p["drop_x_m"] + dx)
    ypos = n(dy)
    zpos = n(p["drop_height_m"] + p["object_radius_m"])
    target = n(p["target_x_m"])
    half = n(p["target_half_width_m"])
    radius = n(p["object_radius_m"])
    mass = n(p["mass_kg"])
    friction = n(p["friction"])
    return f"""<mujoco model="wangrove_drop_test">
  <option timestep="{n(_TIMESTEP_S)}" gravity="0 0 -9.81" solver="Newton" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1" friction="{friction} 0.005 0.0001" rgba="0.55 0.55 0.55 1"/>
    <geom name="target_marker" type="box" pos="{target} 0 0.0001"
          size="{half} {half} 0.0001" contype="0" conaffinity="0" rgba="0.3 0.8 0.4 0.6"/>
    <body name="drop_object" pos="{xpos} {ypos} {zpos}">
      <freejoint name="drop_joint"/>
      <geom name="sphere" type="sphere" size="{radius}" mass="{mass}"
            friction="{friction} 0.005 0.0001" rgba="0.3 0.5 1 1"/>
    </body>
  </worldbody>
</mujoco>"""


def _failure(
    status: str, code: str, message: str, *, version: str | None = None
) -> dict[str, Any]:
    return {
        "status": status,
        "engine": "mujoco",
        "engine_version": version,
        "benchmark": _BENCHMARK,
        "metrics": {},
        "error": {"code": code, "message": message},
    }


def run_mujoco(parameters: dict[str, float], seed: int, steps: int) -> dict[str, Any]:
    """Perform genuine native simulation and return measured solver data.

    `status == 'succeeded'` means the solve completed, not that the benchmark
    objective passed; `metrics['task_passed']` expresses that separate result.
    The seed chooses only the documented, tiny horizontal spawn perturbation.
    Identical seeds and parameters are deterministic on an identical runtime.
    """
    try:
        p = _validate(parameters, seed, steps)
    except (ValueError, TypeError, OverflowError) as exc:
        return _failure("failed", "invalid_input", str(exc))

    native, cause = _native_module()
    if native is None:
        return _failure(
            "unavailable",
            "solver_unavailable",
            f"Native mujoco package could not be imported ({cause}).",
        )

    version: str | None = None
    try:
        version = _version(native)
        rng = random.Random(seed)
        dx = rng.uniform(-_SPAWN_JITTER_M, _SPAWN_JITTER_M)
        dy = rng.uniform(-_SPAWN_JITTER_M, _SPAWN_JITTER_M)
        xml = _model_xml(p, dx, dy)
        model = native.MjModel.from_xml_string(xml)
        data = native.MjData(model)
        body = native.mj_name2id(model, native.mjtObj.mjOBJ_BODY, "drop_object")
        joint = native.mj_name2id(model, native.mjtObj.mjOBJ_JOINT, "drop_joint")
        floor = native.mj_name2id(model, native.mjtObj.mjOBJ_GEOM, "floor")
        sphere = native.mj_name2id(model, native.mjtObj.mjOBJ_GEOM, "sphere")
        qadr = int(model.jnt_qposadr[joint])
        vadr = int(model.jnt_dofadr[joint])

        def floor_contact() -> bool:
            return any(
                {int(contact.geom1), int(contact.geom2)} == {floor, sphere}
                for contact in data.contact[: data.ncon]
            )

        contact_steps = 0
        for _ in range(steps):
            native.mj_step(model, data)
            contact_steps += int(floor_contact())

        # Refresh derived contact data at the final integrated pose; the solver's
        # previous step may have stored contacts from before integration.
        native.mj_forward(model, data)
        x, y, z = [float(value) for value in data.qpos[qadr : qadr + 3]]
        velocity = [float(value) for value in data.qvel[vadr : vadr + 3]]
        speed = math.hypot(*velocity)
        seconds = float(data.time)
        if not all(math.isfinite(value) for value in (x, y, z, speed, seconds, *velocity)):
            return _failure("failed", "nonfinite_state", "Solver produced a nonfinite state.", version=version)
        warning_count = sum(int(warning.number) for warning in data.warning)
        if warning_count:
            return _failure("failed", "solver_warning", f"Native solver reported {warning_count} warning(s).", version=version)

        # The whole sphere footprint must lie within the marked target square.
        radius = p["object_radius_m"]
        half = p["target_half_width_m"]
        within_target = (
            abs(x - p["target_x_m"]) + radius <= half
            and abs(y) + radius <= half
        )
        plane_contact = floor_contact()
        settled = speed <= _SETTLED_SPEED_M_S
        passed = within_target and settled and plane_contact
        return {
            "status": "succeeded",
            "engine": "mujoco",
            "engine_version": version,
            "benchmark": _BENCHMARK,
            "evidence_kind": "native_physics",
            "metrics": {
                "task_passed": passed,
                "target_occupancy": within_target,
                "within_target_xy": within_target,
                "settled": settled,
                "plane_contact": plane_contact,
                "final_position_m": {"x": x, "y": y, "z": z},
                "final_linear_velocity_m_s": dict(zip(("x", "y", "z"), velocity)),
                "final_linear_speed_m_s": speed,
                "contact_step_count": contact_steps,
                "simulated_seconds": seconds,
                "solver_warnings": warning_count,
            },
            "reproducibility": {
                "seed": seed,
                "steps_requested": steps,
                "steps_executed": steps,
                "timestep_s": float(model.opt.timestep),
                "initial_position_m": {
                    "x": p["drop_x_m"] + dx,
                    "y": dy,
                    "z": p["drop_height_m"] + radius,
                },
                "spawn_offset_m": {"x": dx, "y": dy},
                "parameters": p,
                "model_sha256": hashlib.sha256(xml.encode("utf-8")).hexdigest(),
                "settled_speed_threshold_m_s": _SETTLED_SPEED_M_S,
                "solver": "Newton",
                "integrator": "implicitfast",
            },
            "limitations": list(_LIMITATIONS),
        }
    except Exception as exc:
        # No fallback arithmetic/animation is exposed as physical evidence.
        return _failure("failed", "solver_error", f"Native simulation failed ({type(exc).__name__}).", version=version)
