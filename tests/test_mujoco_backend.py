"""Contract and genuine headless native-physics regression tests."""
from __future__ import annotations

import importlib

import pytest

from wangrove_sim_mcp.backends import mujoco as backend


PARAMETERS = {
    "drop_x_m": 0.0,
    "target_x_m": 0.18,
    "target_half_width_m": 0.06,
    "drop_height_m": 0.25,
    "object_radius_m": 0.015,
    "friction": 0.8,
    "mass_kg": 0.02,
}


def test_invalid_inputs_do_not_run_solver(monkeypatch):
    def not_called():
        pytest.fail("Solver must not be imported with invalid inputs")

    monkeypatch.setattr(backend, "_native_module", not_called)
    for parameters in (
        {**PARAMETERS, "drop_x_m": float("nan")},
        {**PARAMETERS, "friction": "0.2"},
        {**PARAMETERS, "arbitrary_xml": "<mujoco/>"},
        {**PARAMETERS, "object_radius_m": 0.08},
        {**PARAMETERS, "mass_kg": True},
    ):
        result = backend.run_mujoco(parameters, 17, 1000)
        assert result["status"] == "failed"
        assert result["metrics"] == {}
        assert result["error"]["code"] == "invalid_input"
    assert backend.run_mujoco(PARAMETERS, -1, 1000)["status"] == "failed"
    assert backend.run_mujoco(PARAMETERS, 17, 10001)["status"] == "failed"


def test_unavailable_is_explicit(monkeypatch):
    monkeypatch.setattr(backend, "_native_module", lambda: (None, "ImportError"))
    status = backend.mujoco_status()
    assert status["status"] == "unavailable"
    assert not status["available"]
    result = backend.run_mujoco(PARAMETERS, 17, 1000)
    assert result["status"] == "unavailable"
    assert result["metrics"] == {}


def _require_native():
    try:
        native = importlib.import_module("mujoco")
        native.mj_versionString()
    except (ImportError, OSError):
        pytest.skip("Native MuJoCo optional dependency missing")


def test_real_drop_baseline_miss_and_corrected_hit():
    _require_native()
    miss = backend.run_mujoco(PARAMETERS, 17, 1000)
    hit = backend.run_mujoco(
        {**PARAMETERS, "drop_x_m": PARAMETERS["target_x_m"]}, 17, 1000
    )
    assert miss["status"] == hit["status"] == "succeeded", (miss, hit)
    assert miss["engine_version"] == hit["engine_version"]
    assert miss["evidence_kind"] == hit["evidence_kind"] == "native_physics"
    assert not miss["metrics"]["task_passed"]
    assert not miss["metrics"]["target_occupancy"]
    assert hit["metrics"]["task_passed"]
    assert hit["metrics"]["target_occupancy"]
    for run in (miss, hit):
        metrics = run["metrics"]
        assert metrics["settled"] and metrics["plane_contact"]
        assert metrics["contact_step_count"] > 0
        assert metrics["final_position_m"]["z"] == pytest.approx(
            PARAMETERS["object_radius_m"], abs=0.002
        )
        assert metrics["simulated_seconds"] == pytest.approx(2.0)
    assert miss["reproducibility"]["model_sha256"] != hit["reproducibility"]["model_sha256"]


def test_seed_replay_and_unsettled_result():
    _require_native()
    corrected = {**PARAMETERS, "drop_x_m": PARAMETERS["target_x_m"]}
    a = backend.run_mujoco(corrected, 9, 1000)
    b = backend.run_mujoco(corrected, 9, 1000)
    c = backend.run_mujoco(corrected, 10, 1000)
    assert a["status"] == b["status"] == c["status"] == "succeeded"
    assert a == b
    assert a["reproducibility"]["spawn_offset_m"] != c["reproducibility"]["spawn_offset_m"]
    early = backend.run_mujoco(corrected, 9, 1)
    assert early["status"] == "succeeded"
    assert not early["metrics"]["plane_contact"]
    assert not early["metrics"]["task_passed"]
