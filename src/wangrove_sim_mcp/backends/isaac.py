"""Optional Isaac Sim / PhysX worker for the original, fixed drop diagnostic.

No user-supplied code, commands, paths, or assets are accepted. The runtime is
selected by the operator, and the child process constructs the scene from a
bounded numeric schema. Importing this adapter does not import or start Kit.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
from typing import Any

RUNTIME_ENV = "WANGROVE_ISAAC_PYTHON"
DT = 0.002
SETTLED_SPEED = 0.01
TIMEOUT_SECONDS = 300
_MAX_RESPONSE_BYTES = 64 * 1024
_BOUNDS = {
    "drop_x_m": (-2.0, 2.0),
    "target_x_m": (-2.0, 2.0),
    "target_half_width_m": (0.025, 0.5),
    "drop_height_m": (0.03, 1.5),
    "object_radius_m": (0.005, 0.1),
    "friction": (0.0, 2.0),
    "mass_kg": (0.001, 2.0),
}


def _error(status: str, reason: str, version: str | None = None) -> dict[str, Any]:
    return {
        "status": status,
        "engine": "isaac",
        "engine_version": version,
        "reason": reason,
        "metrics": {},
    }


def _runtime() -> Path | None:
    """An absolute, trusted Linux Python or Isaac python.sh, not a tool parameter."""
    value = os.environ.get(RUNTIME_ENV)
    if not value or os.name != "posix":
        return None
    path = Path(value)
    if not path.is_absolute():
        return None
    try:
        path = path.resolve(strict=True)
        if path.is_file() and os.access(path, os.X_OK):
            return path
    except (OSError, RuntimeError):
        pass
    return None


def isaac_status() -> dict[str, Any]:
    """Configuration discovery only, not a GPU or Isaac Sim health check."""
    configured = _runtime() is not None
    return {
        "engine": "isaac",
        "engine_version": None,
        "status": "configured" if configured else "unavailable",
        "available": configured,
        "runtime_verified": False,
        "reason": (
            "A local runtime is configured; only a successful native run verifies it."
            if configured
            else f"Set {RUNTIME_ENV} to an executable Isaac Sim 6.3 Python runtime on Linux."
        ),
    }


def _validate(parameters: dict[str, float], seed: int, steps: int) -> dict[str, float]:
    if not isinstance(parameters, dict) or set(parameters) != set(_BOUNDS):
        raise ValueError("Expected exactly the seven drop-test parameters.")
    normalized = {}
    for key, (lo, hi) in _BOUNDS.items():
        value = parameters[key]
        if type(value) not in (int, float):
            raise ValueError(f"{key} must be numeric.")
        try:
            n = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{key} must be finite.") from exc
        if not math.isfinite(n) or not lo <= n <= hi:
            raise ValueError(f"{key} must be finite and in [{lo}, {hi}].")
        normalized[key] = n
    radius = normalized["object_radius_m"]
    if radius >= min(normalized["drop_height_m"], normalized["target_half_width_m"]):
        raise ValueError("Radius must be smaller than drop height and target half-width.")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer in [0, 2^32-1].")
    if type(steps) is not int or not 1 <= steps <= 10_000:
        raise ValueError("steps must be an integer in [1, 10000].")
    return normalized


def _start_position(parameters: dict[str, float], seed: int) -> tuple[float, float, float]:
    rng = random.Random(seed)
    return (
        parameters["drop_x_m"] + rng.uniform(-1e-4, 1e-4),
        rng.uniform(-1e-4, 1e-4),
        parameters["drop_height_m"] + parameters["object_radius_m"],
    )


def _read_result(path: Path, seed: int, steps: int) -> dict[str, Any]:
    if path.stat().st_size > _MAX_RESPONSE_BYTES:
        raise ValueError("Worker result exceeds size limit.")
    with path.open("r", encoding="utf-8") as file:
        response = json.load(file)
    if not isinstance(response, dict) or response.get("engine") != "isaac":
        raise ValueError("Invalid worker response engine.")
    status = response.get("status")
    if status not in ("succeeded", "failed", "unavailable"):
        raise ValueError("Invalid worker response status.")
    # Ensure serializable JSON with no infinite/NaN observations.
    json.dumps(response, allow_nan=False)
    if status != "succeeded":
        if response.get("metrics") != {}:
            raise ValueError("An unsuccessful response cannot contain success evidence.")
        return response
    version = response.get("engine_version")
    metrics = response.get("metrics")
    if not isinstance(version, str) or not version or not isinstance(metrics, dict):
        raise ValueError("Native evidence is incomplete.")
    if response.get("physics_engine") != "physx" or response.get("seed") != seed:
        raise ValueError("Worker reported inconsistent execution settings.")
    if response.get("steps") != steps or metrics.get("physics_steps") != steps:
        raise ValueError("Worker did not report the requested physics steps.")
    position = metrics.get("final_position_m")
    if not isinstance(position, dict) or set(position) != {"x", "y", "z"} or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in position.values()
    ):
        raise ValueError("Worker did not report a finite final position.")
    flags = ("within_target_xy", "settled", "plane_contact", "task_passed")
    if any(type(metrics.get(key)) is not bool for key in flags):
        raise ValueError("Missing outcome flags.")
    if metrics["task_passed"] != all(metrics[key] for key in flags[:-1]):
        raise ValueError("Inconsistent outcome flags.")
    elapsed = metrics.get("simulated_seconds")
    if type(elapsed) not in (int, float) or not math.isclose(elapsed, steps * DT, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError("Unexpected simulated time.")
    return response


def run_isaac(parameters: dict[str, float], seed: int = 0, steps: int = 1000) -> dict[str, Any]:
    """Execute the fixed diagnostic in a short-lived, operator-selected runtime."""
    try:
        params = _validate(parameters, seed, steps)
    except ValueError as exc:
        return _error("failed", str(exc))
    runtime = _runtime()
    if runtime is None:
        return _error("unavailable", isaac_status()["reason"])
    request = json.dumps({"parameters": params, "seed": seed, "steps": steps}, allow_nan=False)
    with tempfile.TemporaryDirectory(prefix="wangrove-isaac-") as temp:
        output = Path(temp) / "result.json"
        command = [str(runtime), str(Path(__file__).resolve()), "--worker", str(output)]
        try:
            # Isaac/Kit emits application logs; never mix them with MCP stdio or
            # leak server-local paths/logs in a tool result. Each run has a new
            # process, so a crashed engine cannot reuse stale evidence.
            with subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                shell=False,
                start_new_session=True,
            ) as child:
                try:
                    child.communicate(request, timeout=TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.communicate()
                    return _error("failed", "Isaac worker timed out; no result recorded.")
                if child.returncode != 0:
                    return _error("failed", "Isaac worker exited unsuccessfully; inspect the configured runtime locally.")
            return _read_result(output, seed, steps)
        except (OSError, ValueError, TypeError, OverflowError):
            return _error("failed", "Isaac worker failed or returned invalid evidence.")


def _native_drop(p: dict[str, float], seed: int, steps: int) -> dict[str, Any]:
    # Import Kit in the child only. This path targets the documented 6.3 APIs;
    # no compatibility or success claim is made for an untested installation.
    try:
        from isaacsim import SimulationApp
    except ImportError:
        return _error("unavailable", "Configured Python cannot import Isaac Sim.")
    version = None
    app = None
    try:
        app = SimulationApp({"headless": True})
        import numpy as np
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import PhysxScene, SimulationManager
        from isaacsim.core.version import get_version
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

        version = str(get_version()[0])
        if not version.startswith("6.3.") and version != "6.3":
            return _error("unavailable", "This adapter targets Isaac Sim 6.3.x.", version)
        if SimulationManager.get_active_physics_engine() != "physx":
            if not SimulationManager.switch_physics_engine("physx"):
                return _error("unavailable", "PhysX backend not available.", version)
        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/World")
        scene = PhysxScene("/World/PhysicsScene")
        scene.set_gravity((0.0, 0.0, -9.81))
        scene.set_steps_per_second(500)
        scene.set_enabled_gpu_dynamics(False)

        # A flat, finite floor (extending beyond the accepted drop bounds),
        # marked target region is evaluated geometrically, not a physical cup.
        floor = UsdGeom.Cube.Define(stage, "/World/Floor")
        floor.CreateSizeAttr(1.0)
        floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))
        floor.AddScaleOp().Set(Gf.Vec3f(12.0, 12.0, 0.1))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        PhysxSchema.PhysxContactReportAPI.Apply(floor.GetPrim())
        start = _start_position(p, seed)
        sphere = UsdGeom.Sphere.Define(stage, "/World/DropObject")
        sphere.CreateRadiusAttr(p["object_radius_m"])
        sphere.AddTranslateOp().Set(Gf.Vec3d(*start))
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(sphere.GetPrim())
        UsdPhysics.MassAPI.Apply(sphere.GetPrim()).CreateMassAttr(p["mass_kg"])
        material = UsdShade.Material.Define(stage, "/World/ContactMaterial")
        physical_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physical_material.CreateStaticFrictionAttr(p["friction"])
        physical_material.CreateDynamicFrictionAttr(p["friction"])
        physical_material.CreateRestitutionAttr(0.0)
        for prim in (floor.GetPrim(), sphere.GetPrim()):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, UsdShade.Tokens.weakerThanDescendants, "physics"
            )
        rigid = RigidPrim(
            "/World/DropObject",
            contact_filter_paths=["/World/Floor"],
            max_contact_count=16,
        )
        rigid.set_sleep_thresholds([0.0])
        rigid.set_enabled_contact_tracking([True])
        SimulationManager.setup_simulation(dt=DT, device="cpu")
        timeline = omni.timeline.get_timeline_interface()
        if not SimulationManager.is_simulating():
            timeline.play()
            app.update()
        if not SimulationManager.is_simulating():
            raise RuntimeError("Physics did not initialize.")
        if SimulationManager.get_active_physics_engine() != "physx":
            raise RuntimeError("Unexpected physics engine.")
        # Isaac Sim initializes physics with warm-up steps. Restore the exact
        # authored initial pose and velocities before the measured step budget.
        rigid.set_world_poses(positions=np.array([start]))
        rigid.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))
        initial_time = float(SimulationManager.get_simulation_time())
        contact_count = 0
        completed = 0
        contact = False
        def observe(_step: int, _total: int) -> None:
            nonlocal completed, contact_count, contact
            counts = rigid.get_contact_force_data(dt=DT)[4].numpy()
            contact = bool(np.sum(counts) > 0)
            contact_count += int(contact)
            completed += 1

        SimulationManager.step(steps=steps, callback=observe)
        elapsed = float(SimulationManager.get_simulation_time()) - initial_time
        if completed != steps or not math.isclose(elapsed, steps * DT, abs_tol=1e-5):
            raise RuntimeError("Native step count/time did not match request.")
        position, _ = rigid.get_world_poses()
        velocity, _ = rigid.get_velocities()
        x, y, z = [float(value) for value in position.numpy()[0]]
        speed = float(np.linalg.norm(velocity.numpy()[0]))
        if not all(math.isfinite(value) for value in (x, y, z, speed, elapsed)):
            raise RuntimeError("Non-finite solver state.")
        r = p["object_radius_m"]
        half = p["target_half_width_m"]
        within = abs(x - p["target_x_m"]) + r <= half and abs(y) + r <= half
        settled = speed <= SETTLED_SPEED
        passed = within and settled and contact
        metrics = {
            "final_position_m": {"x": x, "y": y, "z": z},
            "final_linear_speed_m_s": speed,
            "within_target_xy": within,
            "in_target": within,
            "target_occupancy": within,
            "settled": settled,
            "plane_contact": contact,
            "contact_step_count": contact_count,
            "task_passed": passed,
            "landed_in_target": passed,
            "physics_steps": completed,
            "simulated_seconds": elapsed,
        }
        return {
            "status": "succeeded",
            "engine": "isaac",
            "engine_version": version,
            "physics_engine": "physx",
            "physics_device": "cpu",
            "timestep_s": DT,
            "seed": seed,
            "steps": steps,
            "initial_position_m": dict(zip(("x", "y", "z"), start)),
            "metrics": metrics,
            "evidence_scope": "Native rigid-sphere drop onto a flat floor; not ice, robot, or hardware validation.",
        }
    except Exception as exc:
        return _error("failed", f"Isaac native run failed ({type(exc).__name__}); no simulation evidence recorded.", version)
    finally:
        if app is not None:
            app.close()


def _worker(output: Path) -> int:
    """Internal worker CLI: one bounded JSON request on stdin, one result file."""
    try:
        raw = sys.stdin.read(_MAX_RESPONSE_BYTES + 1)
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise ValueError("Request exceeds size limit.")
        request = json.loads(raw)
        if not isinstance(request, dict) or set(request) != {"parameters", "seed", "steps"}:
            raise ValueError("Invalid worker request shape.")
        params = _validate(request["parameters"], request["seed"], request["steps"])
    except (ValueError, TypeError, OverflowError):
        result = _error("failed", "Invalid worker request.")
    else:
        result = _native_drop(params, request["seed"], request["steps"])
    output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("This module is an internal fixed-operation worker.")
    raise SystemExit(_worker(Path(sys.argv[2])))
