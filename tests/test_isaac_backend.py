"""Isaac adapter boundary tests, not evidence of native Isaac Sim execution."""
import importlib.util
import json
import os
import sys

import pytest

from wangrove_sim_mcp.backends import isaac

DEFAULT = {
    "drop_x_m": 0.0,
    "target_x_m": 0.18,
    "target_half_width_m": 0.06,
    "drop_height_m": 0.25,
    "object_radius_m": 0.015,
    "friction": 0.8,
    "mass_kg": 0.02,
}


def test_unconfigured_fails_closed(monkeypatch):
    monkeypatch.delenv(isaac.RUNTIME_ENV, raising=False)
    status = isaac.isaac_status()
    assert status["status"] == "unavailable"
    assert status["runtime_verified"] is False
    result = isaac.run_isaac(DEFAULT, seed=0, steps=1000)
    assert result["status"] == "unavailable"
    assert result["engine"] == "isaac"
    assert result["metrics"] == {}


@pytest.mark.parametrize("runtime", ["python", "/does/not/exist", "python; echo unsafe"])
def test_runtime_must_be_operator_configured_absolute_executable(monkeypatch, runtime):
    monkeypatch.setenv(isaac.RUNTIME_ENV, runtime)
    assert isaac.isaac_status()["status"] == "unavailable"


@pytest.mark.parametrize("patch", [{"mass_kg": float("nan")}, {"mass_kg": True}, {"unknown": 1}, {"object_radius_m": 0.09}, {"friction": 2.1}])
def test_invalid_numeric_schema_never_launches(monkeypatch, patch):
    monkeypatch.setattr(isaac, "_runtime", lambda: pytest.fail("runtime must not be consulted for invalid input"))
    result = isaac.run_isaac({**DEFAULT, **patch}, 0, 1000)
    assert result["status"] == "failed"
    assert result["metrics"] == {}


@pytest.mark.parametrize("seed,steps", [(True, 1000), (-1, 1000), (0, 0), (0, 10001), (0, True)])
def test_invalid_execution_limits(monkeypatch, seed, steps):
    monkeypatch.setattr(isaac, "_runtime", lambda: pytest.fail("runtime must not be consulted for invalid input"))
    assert isaac.run_isaac(DEFAULT, seed, steps)["status"] == "failed"


@pytest.mark.skipif(os.name != "posix" or importlib.util.find_spec("isaacsim") is not None, reason="Requires a plain non-Isaac Python")
def test_actual_child_process_cannot_claim_isaac_when_import_missing(monkeypatch):
    monkeypatch.setenv(isaac.RUNTIME_ENV, sys.executable)
    assert isaac.isaac_status()["status"] == "configured"
    assert isaac.isaac_status()["runtime_verified"] is False
    result = isaac.run_isaac(DEFAULT, seed=0, steps=1)
    assert result["status"] == "unavailable"
    assert result["engine_version"] is None
    assert result["metrics"] == {}


def test_result_parser_rejects_fabricated_or_inconsistent_evidence(tmp_path):
    path = tmp_path / "result.json"
    # This is a deliberately incomplete transport test fixture, never a run.
    path.write_text(json.dumps({"status": "succeeded", "engine": "isaac", "engine_version": "6.3", "metrics": {"task_passed": True}}))
    with pytest.raises(ValueError):
        isaac._read_result(path, seed=0, steps=1000)


def test_start_position_is_reproducible_and_bounded():
    assert isaac._start_position(DEFAULT, 5) == isaac._start_position(DEFAULT, 5)
    x, y, z = isaac._start_position(DEFAULT, 5)
    assert abs(x - DEFAULT["drop_x_m"]) <= 1e-4
    assert abs(y) <= 1e-4
    assert z == DEFAULT["drop_height_m"] + DEFAULT["object_radius_m"]
