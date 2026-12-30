"""Internal process for a validated primitive Form. Never writes to MCP stdout."""
from __future__ import annotations

import json
import math
import sys


def _lamp_trajectory(mj, model, trajectory: list, targets: list | None) -> dict:
    """Recompute generalized forces and gripper positions along sampled poses."""
    names = ["lift"] + [
        f"{side}_{role}" for side in ("R", "L") for role in ("yaw", "shoulder", "elbow", "wrist")
    ]
    if not (model.nq == model.nv == model.nu == len(names)):
        raise ValueError("Expected a nine-axis lamp model.")
    speed = [None]
    for j, name in enumerate(names):
        expected_type = mj.mjtJoint.mjJNT_HINGE if j else mj.mjtJoint.mjJNT_SLIDE
        if (model.joint(j).name != name or model.jnt_type[j] != expected_type
                or not model.jnt_limited[j] or not model.actuator_ctrllimited[j]
                or model.actuator_trnid[j, 0] != j or model.actuator_gear[j, 0] != 1.0
                or not model.actuator_ctrlrange[j, 0] < 0 < model.actuator_ctrlrange[j, 1]):
            raise ValueError("Lamp joint order or direct-drive mapping does not match.")
        if j:
            limit = model.numeric(name + "_velocity_limit").data
            if len(limit) != 1 or limit[0] <= 0:
                raise ValueError("Missing angular speed bound.")
            speed.append(float(limit[0]))

    data = mj.MjData(model)
    peak_torque = peak_lift = grip_error = 0.0
    exceeded = outside = 0
    for i, q in enumerate(trajectory):
        lo = max(0, i - 1)
        hi = min(len(trajectory) - 1, i + 1)
        data.qpos[:] = q
        # Symmetric differences, with stationary exterior samples at both ends.
        for j, pos in enumerate(q):
            a, b = trajectory[lo][j], trajectory[hi][j]
            data.qvel[j] = (b - a) * 24 / (hi - lo)
            data.qacc[j] = (b - 2 * pos + a) * (24 ** 2)
        mj.mj_inverse(model, data)
        if any(int(w.number) for w in data.warning):
            raise ValueError("MuJoCo reported a warning.")
        overloaded = False
        outside += int(any(not bounds[0] <= pos <= bounds[1] for pos, bounds in zip(q, model.jnt_range)))
        for j, force in enumerate(data.qfrc_inverse):
            if not math.isfinite(force):
                raise ValueError("Nonfinite inverse dynamics.")
            ctrl = model.actuator_ctrlrange[j]
            allowed = float(ctrl[1] if force >= 0 else -ctrl[0])
            if j:
                rate = abs(data.qvel[j]) / speed[j]
                # Match the Form screen: 60% of a linear torque-speed envelope.
                allowed *= .6 * max(0.0, 1 - rate)
                overloaded |= rate >= 1
                peak_torque = max(peak_torque, abs(float(force)))
            else:
                peak_lift = max(peak_lift, abs(float(force)))
            overloaded |= abs(force) > allowed
        exceeded += int(overloaded)
        if targets is not None:
            x, y, z = targets[i]
            for side, sign in (("R", 1), ("L", -1)):
                err = math.dist(data.geom(side + "_grip").xpos, (x, y * sign, z))
                if not math.isfinite(err):
                    raise ValueError("Nonfinite gripper pose.")
                grip_error = max(grip_error, err)
    return {
        "trajectory_frames": len(trajectory), "trajectory_hz": 24,
        "peak_torque_Nm": peak_torque, "peak_lift_N": peak_lift,
        "capacity_exceeded_frames": exceeded, "outside_joint_range_frames": outside,
        **({"max_grip_error_m": grip_error} if targets is not None else {}),
    }


def solve(xml: str, steps: int, trajectory: list | None = None, targets: list | None = None) -> dict:
    try:
        import mujoco as mj
    except (ImportError, OSError):
        return {"status": "unavailable", "error": "Native MuJoCo runtime unavailable."}
    version = str(mj.mj_versionString())
    try:
        model = mj.MjModel.from_xml_string(xml)
        data = mj.MjData(model)
    except Exception:
        return {"status": "failed", "error": "MJCF compilation failed.", "engine_version": version}
    try:
        # The controller and cloth do not run in this passive, zero-input check.
        data.ctrl[:] = 0
        mj.mj_forward(model, data)
        start = data.qpos.copy()
        initial_bias = max(abs(float(v)) for v in data.qfrc_bias)
        mj.mj_step(model, data, nstep=steps)
        mj.mj_forward(model, data)
        if (not model.nv or any(int(w.number) for w in data.warning)
                or not all(math.isfinite(float(v)) for a in (data.qpos, data.qvel, data.qacc) for v in a)
                or not math.isclose(data.time, steps * model.opt.timestep)):
            raise ValueError("Solver clock, warnings or finite state check failed.")
        metrics = {
            "steps_executed": steps,
            "simulated_seconds": float(data.time),
            "timestep_s": float(model.opt.timestep),
            "solver_warnings": 0,
            "dofs": int(model.nv),
            "bodies_excluding_world": int(model.nbody) - 1,
            "actuators": int(model.nu),
            "total_mass_kg": float(mj.mj_getTotalmass(model)),
            "initial_max_abs_generalized_bias_si": initial_bias,
            "final_max_abs_generalized_displacement_si": max(abs(float(v)) for v in data.qpos - start),
            "final_contacts": int(data.ncon),
        }
    except Exception:
        return {"status": "failed", "error": "Passive integration failed.", "engine_version": version}
    if trajectory is not None:
        try:
            metrics.update(_lamp_trajectory(mj, model, trajectory, targets))
        except Exception:
            return {"status": "failed", "error": "Lamp trajectory check failed.", "engine_version": version}
    return {"status": "succeeded", "engine_version": version, "metrics": metrics}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(solve(**request), allow_nan=False))
