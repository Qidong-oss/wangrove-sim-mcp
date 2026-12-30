"""Local service contract and persistence tests independent of GPU / MuJoCo."""
import asyncio
import math

import pytest

from wangrove_sim_mcp.service import DEFAULT_PARAMETERS, SimulationService
from wangrove_sim_mcp.server import create_server


def simulated_run(parameters, seed, steps):
    # Test double for orchestration only; the backend tests use the real solver.
    error = abs(parameters["drop_x_m"] - parameters["target_x_m"])
    return {
        "engine": "mujoco",
        "engine_version": "test-double",
        "status": "succeeded",
        "metrics": {"task_passed": error <= parameters["target_half_width_m"], "error_m": error},
    }


def unavailable(parameters, seed, steps):
    return {"engine": "isaac", "status": "unavailable", "metrics": {}}


def create_service(path):
    return SimulationService(path, backends={
        "mujoco": (lambda: {"available": True}, simulated_run),
        "isaac": (lambda: {"available": False}, unavailable),
    })


def test_scene_revision_evidence_is_not_inherited(tmp_path):
    service = create_service(tmp_path)
    scene = service.scene_create("drop experiment")
    assert scene["revision"] == scene["current_revision"] == 1
    assert scene["parameters"] == DEFAULT_PARAMETERS
    assert scene["simulation_evidence"] == "unverified"
    scene_id = scene["scene_id"]
    first_run = service.simulation_run(scene_id, 1)
    assert first_run["status"] == "succeeded" and first_run["metrics"]["task_passed"] is False
    assert first_run["parameters"] == scene["parameters"]
    assert service.scene_get(scene_id)["simulation_evidence"] == "recorded"

    revised = service.scene_patch(scene_id, 1, {"drop_x_m": 0.18})
    assert revised["current_revision"] == revised["revision"] == 2
    assert revised["parent_revision"] == 1
    assert revised["simulation_evidence"] == "unverified"
    assert not revised["runs"]
    assert service.scene_get(scene_id, 1)["parameters"] == DEFAULT_PARAMETERS
    assert service.scene_get(scene_id, 1)["simulation_evidence"] == "recorded"

    second_run = service.simulation_run(scene_id, 2)
    assert second_run["metrics"]["task_passed"] is True
    comparison = service.compare_runs(first_run["run_id"], second_run["run_id"])
    assert comparison["comparable"] is True
    assert comparison["changed_parameters"] == {"drop_x_m": {"baseline": 0.0, "candidate": 0.18}}
    assert comparison["metric_deltas"]["error_m"] == pytest.approx(-0.18)
    assert comparison["evidence_scope"] == "simulation-only"

    later = create_service(tmp_path)
    assert later.scene_get(scene_id)["revision"] == 2
    assert later.run_get(first_run["run_id"]) == first_run
    assert later.run_get(second_run["run_id"]) == second_run


def test_conflict_noop_and_historical_runs(tmp_path):
    service = create_service(tmp_path)
    scene_id = service.scene_create("test")["scene_id"]
    with pytest.raises(ValueError, match="No parameter"):
        service.scene_patch(scene_id, 1, {"drop_x_m": 0})
    service.scene_patch(scene_id, 1, {"drop_x_m": 0.1})
    with pytest.raises(ValueError, match="Revision conflict"):
        service.scene_patch(scene_id, 1, {"drop_x_m": 0.2})
    assert service.scene_get(scene_id)["revision"] == 2
    later_old_run = service.simulation_run(scene_id, 1, seed=3)
    assert later_old_run["revision"] == 1
    assert service.scene_get(scene_id, 1)["simulation_evidence"] == "recorded"
    assert service.scene_get(scene_id)["simulation_evidence"] == "unverified"


@pytest.mark.parametrize("parameters", [
    {"unknown": 1}, {"drop_x_m": True}, {"drop_x_m": "0.1"},
    {"drop_x_m": math.nan}, {"drop_x_m": math.inf}, {"drop_x_m": -2.1},
    {"target_half_width_m": 0.025, "object_radius_m": 0.025},
    {"drop_height_m": 0.04, "object_radius_m": 0.05},
    {"mass_kg": 0}, {"friction": -0.1},
])
def test_reject_invalid_scene_parameters(tmp_path, parameters):
    service = create_service(tmp_path)
    with pytest.raises(ValueError):
        service.scene_create("test", parameters)


@pytest.mark.parametrize("kwargs", [
    {"seed": True}, {"seed": -1}, {"seed": 2**32},
    {"steps": 0}, {"steps": 10001}, {"steps": 2.5},
    {"engine": "unknown"}, {"revision": None},
])
def test_invalid_run_inputs_do_not_create_evidence(tmp_path, kwargs):
    service = create_service(tmp_path)
    scene_id = service.scene_create("test")["scene_id"]
    call = {"scene_id": scene_id, "revision": 1, **kwargs}
    with pytest.raises(ValueError):
        service.simulation_run(**call)
    assert not list((tmp_path / "runs").glob("*.json"))


def test_unavailable_backend_persists_without_comparability(tmp_path):
    service = create_service(tmp_path)
    scene_id = service.scene_create("unknown runtime")["scene_id"]
    fallback = service.simulation_run(scene_id, 1, engine="isaac")
    first = service.simulation_run(scene_id, 1)
    assert fallback["status"] == "unavailable"
    assert fallback["metrics"] == {}
    assert service.run_get(fallback["run_id"]) == fallback
    result = service.compare_runs(first["run_id"], fallback["run_id"])
    assert not result["comparable"]
    assert "metric_deltas" not in result
    assert result["reasons"]


def test_failed_backend_is_recorded_and_not_verified(tmp_path):
    def explode(*args):
        raise RuntimeError("unexpected runtime failure")
    service = SimulationService(tmp_path, {"mujoco": (lambda: {"available": True}, explode)})
    scene_id = service.scene_create("failed experiment")["scene_id"]
    result = service.simulation_run(scene_id, 1)
    assert result["status"] == "failed"
    assert result["metrics"] == {}
    assert service.scene_get(scene_id)["simulation_evidence"] == "unverified"
    assert service.run_get(result["run_id"]) == result


@pytest.mark.parametrize("bad_backend_result", [
    {"status": "succeeded", "engine_version": "test", "metrics": {"task_passed": True, "bad": math.nan}},
    {"status": "succeeded", "metrics": {"task_passed": True}},
    {"status": "succeeded", "engine_version": "test"},
    {"status": "unexpected", "engine_version": "test", "metrics": {"task_passed": True}},
])
def test_malformed_backend_success_does_not_become_evidence(tmp_path, bad_backend_result):
    service = SimulationService(tmp_path, {
        "mujoco": (lambda: {}, lambda *args: bad_backend_result)
    })
    scene_id = service.scene_create("invalid result")["scene_id"]
    assert service.simulation_run(scene_id, 1)["status"] == "failed"
    assert service.scene_get(scene_id)["simulation_evidence"] == "unverified"


def test_comparison_rejects_mismatched_seed_steps_and_scene(tmp_path):
    service = create_service(tmp_path)
    one = service.scene_create("first")["scene_id"]
    two = service.scene_create("second")["scene_id"]
    base = service.simulation_run(one, 1)
    candidates = [
        service.simulation_run(one, 1, seed=1),
        service.simulation_run(one, 1, steps=2000),
        service.simulation_run(two, 1),
    ]
    for candidate in candidates:
        result = service.compare_runs(base["run_id"], candidate["run_id"])
        assert result["comparable"] is False
        assert result["reasons"]
        assert "metric_deltas" not in result


def test_rejects_identifier_path_traversal(tmp_path):
    service = create_service(tmp_path)
    with pytest.raises(ValueError, match="identifier"):
        service.scene_get("../anything")
    with pytest.raises(ValueError, match="identifier"):
        service.run_get("/tmp/anything")


def test_mcp_tool_schema_and_call(tmp_path):
    service = create_service(tmp_path)
    mcp = create_server(service)

    async def run():
        tools = await mcp.list_tools()
        assert {tool.name for tool in tools} == {
            "backend_status", "scene_create", "scene_get", "scene_patch",
            "simulation_run", "run_get", "compare_runs", "form_batch_simulate", "form_batch_get",
        }
        result = await mcp.call_tool("scene_create", {"name": "MCP in-process smoke"})
        # FastMCP returns (content_blocks, structured_result) for typed dict output.
        assert result[1]["scene_id"].startswith("scene_")
        assert result[1]["revision"] == 1

    asyncio.run(run())
