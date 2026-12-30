"""Black-box integration tests: exercise the actual server via SDK/stdio."""

from __future__ import annotations

import json
from importlib.util import find_spec
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

_ROOT = Path(__file__).resolve().parents[1]
_EXPECTED_TOOLS = {
    "backend_status", "scene_create", "scene_get", "scene_patch",
    "simulation_run", "run_get", "compare_runs", "form_batch_simulate", "form_batch_get",
}


def _payload(result):
    """Accept SDK structured output or its JSON text representation."""
    data = result.structuredContent
    if data is None:
        blocks = [item.text for item in result.content if item.type == "text"]
        if len(blocks) != 1:
            raise AssertionError(f"expected one JSON text block, got {result.content!r}")
        data = json.loads(blocks[0])
    if not isinstance(data, dict):
        raise AssertionError(f"expected a JSON object, got {data!r}")
    # FastMCP may emit a wrapped output for an arbitrary dict return annotation.
    if set(data) == {"result"} and isinstance(data["result"], dict):
        return data["result"]
    return data


@asynccontextmanager
async def _client(state_dir: str):
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "wangrove_sim_mcp.server"],
        cwd=str(_ROOT),
        env={
            "WANGROVE_SIM_MCP_STATE_DIR": state_dir,
            "PYTHONPATH": str(_ROOT / "src"),
        },
    )
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=120)) as session:
            await session.initialize()
            yield session


class TestMCPStdio(unittest.IsolatedAsyncioTestCase):
    async def call(self, session, tool, **arguments):
        result = await session.call_tool(tool, arguments)
        self.assertFalse(result.isError, f"{tool}: {result.content!r}")
        return _payload(result)

    async def assert_rejected(self, session, tool, **arguments):
        result = await session.call_tool(tool, arguments)
        if not result.isError:
            # An explicit typed application failure is also acceptable; never
            # count a failed/unavailable execution as a successful simulation.
            self.assertEqual(_payload(result).get("status"), "failed")

    async def test_protocol_fail_closed(self):
        with TemporaryDirectory(prefix="wangrove-stdio-test-") as state_dir:
            async with _client(state_dir) as session:
                listed = await session.list_tools()
                self.assertTrue(_EXPECTED_TOOLS <= {tool.name for tool in listed.tools})
                await self.call(session, "backend_status")

                scene = await self.call(session, "scene_create", name="input validation")
                scene_id = scene["scene_id"]
                revision = scene["revision"]
                await self.assert_rejected(session, "scene_patch", scene_id=scene_id,
                                           base_revision=revision, parameters={"not_a_parameter": 0.1})
                await self.assert_rejected(session, "scene_patch", scene_id=scene_id,
                                           base_revision=revision, parameters={"mass_kg": -1.0})
                await self.assert_rejected(session, "simulation_run", scene_id=scene_id,
                                           revision=revision, engine="not-a-simulator", seed=0, steps=1000)
                await self.assert_rejected(session, "simulation_run", scene_id=scene_id,
                                           revision=revision, engine="mujoco", seed=0, steps=0)
                latest = await self.call(session, "scene_get", scene_id=scene_id)
                self.assertEqual(latest["revision"], revision, "invalid patches changed scene")
                self.assertEqual(latest["parameters"], scene["parameters"])

    async def test_physical_loop_and_restart(self):
        with TemporaryDirectory(prefix="wangrove-stdio-test-") as state_dir:
            async with _client(state_dir) as session:
                status = await self.call(session, "backend_status")
                # MuJoCo optional-runtime installs are permitted, but the real
                # physics acceptance must then be recorded as SKIPPED, not passed.
                # Runtime absence is confirmed by a real run below.
                scene = await self.call(session, "scene_create", name="shifted target")
                scene_id = scene["scene_id"]
                base_revision = scene["revision"]
                original = dict(scene["parameters"])
                first = await self.call(session, "simulation_run", scene_id=scene_id,
                                        revision=base_revision, engine="mujoco", seed=7, steps=1000)
                if first["status"] == "unavailable":
                    if find_spec("mujoco") is not None:
                        self.fail(f"MuJoCo is installed but server reported unavailable: {first!r}")
                    self.skipTest(f"native MuJoCo unavailable: {first!r}; backend status={status!r}")
                self.assertEqual(first["status"], "succeeded", first)
                self.assertFalse(first["metrics"]["task_passed"], first)
                self.assertTrue(first["metrics"]["settled"], first)

                modified = await self.call(session, "scene_patch", scene_id=scene_id,
                                           base_revision=base_revision,
                                           parameters={"drop_x_m": original["target_x_m"]})
                candidate_revision = modified["revision"]
                self.assertNotEqual(candidate_revision, base_revision)
                self.assertEqual(modified["parent_revision"], base_revision)
                self.assertEqual(modified["simulation_evidence"], "unverified")
                self.assertEqual(modified["runs"], [])
                self.assertEqual(modified["parameters"]["drop_x_m"], original["target_x_m"])
                await self.assert_rejected(session, "scene_patch", scene_id=scene_id,
                                           base_revision=base_revision, parameters={"drop_x_m": 0.21})
                old_scene = await self.call(session, "scene_get", scene_id=scene_id, revision=base_revision)
                self.assertEqual(old_scene["parameters"], original)
                old_run = await self.call(session, "run_get", run_id=first["run_id"])
                self.assertEqual(old_run, first, "scene edit mutated saved run evidence")

                second = await self.call(session, "simulation_run", scene_id=scene_id,
                                         revision=candidate_revision, engine="mujoco", seed=7, steps=1000)
                self.assertEqual(second["status"], "succeeded", second)
                self.assertTrue(second["metrics"]["task_passed"], second)
                self.assertTrue(second["metrics"]["settled"], second)
                self.assertNotEqual(second["run_id"], first["run_id"])
                comparison = await self.call(session, "compare_runs", baseline_run_id=first["run_id"],
                                             candidate_run_id=second["run_id"])
                self.assertTrue(comparison["comparable"], comparison)
                self.assertEqual(comparison["changed_parameters"], {
                    "drop_x_m": {"baseline": original["drop_x_m"], "candidate": original["target_x_m"]}
                })
                self.assertFalse(comparison["baseline_metrics"]["task_passed"])
                self.assertTrue(comparison["candidate_metrics"]["task_passed"])
                incompatible_run = await self.call(session, "simulation_run", scene_id=scene_id,
                                                   revision=candidate_revision, engine="mujoco", seed=8, steps=1000)
                self.assertEqual(incompatible_run["status"], "succeeded", incompatible_run)
                incompatible = await self.call(session, "compare_runs", baseline_run_id=first["run_id"],
                                               candidate_run_id=incompatible_run["run_id"])
                self.assertFalse(incompatible["comparable"], incompatible)
                self.assertNotIn("metric_deltas", incompatible)

            # A new process must recover old and new revisions and results from
            # durable state, not merely from an in-memory cache.
            async with _client(state_dir) as session:
                self.assertEqual(await self.call(session, "scene_get", scene_id=scene_id,
                                                 revision=base_revision), old_scene)
                self.assertEqual(await self.call(session, "run_get", run_id=first["run_id"]), first)
                self.assertEqual(await self.call(session, "run_get", run_id=second["run_id"]), second)
                final_scene = await self.call(session, "scene_get", scene_id=scene_id)
                self.assertEqual(final_scene["revision"], candidate_revision)

    async def test_native_lamp_forms(self):
        batch = json.loads((_ROOT / "examples/lamp-models.json").read_text(encoding="utf-8"))
        with TemporaryDirectory(prefix="wangrove-lamp-") as state_dir:
            async with _client(state_dir) as session:
                await self.assert_rejected(session, "form_batch_simulate", models=[], steps=1)
                receipt = await self.call(session, "form_batch_simulate", **batch)
                self.assertTrue(receipt["simulation_only"])
                self.assertEqual(receipt["steps"], 120)
                recovered = await self.call(session, "form_batch_get", batch_id=receipt["batch_id"])
                self.assertEqual(recovered, receipt)
                if find_spec("mujoco") is None:
                    self.assertEqual(receipt["counts"]["unavailable"], 3)
                    self.skipTest("Native MuJoCo not installed.")
                self.assertEqual(receipt["counts"]["succeeded"], 3, receipt)
                metrics = {r["id"]: r["metrics"] for r in receipt["results"]}
                self.assertEqual(set(metrics), {"compact", "ballast", "outrigger"})
                for row in metrics.values():
                    self.assertEqual(row["dofs"], 9)
                    self.assertEqual(row["actuators"], 9)
                    self.assertEqual(row["solver_warnings"], 0)
                    self.assertEqual(row["trajectory_frames"], 108)
                    self.assertGreater(row["peak_lift_N"], 1)
                    self.assertGreater(row["peak_torque_Nm"], 1)
                # All solver runs completed; only the short arm misses its targets.
                self.assertGreater(metrics["compact"]["max_grip_error_m"], .30)
                self.assertGreater(metrics["compact"]["capacity_exceeded_frames"], 0)
                for name in ("ballast", "outrigger"):
                    self.assertLess(metrics[name]["max_grip_error_m"], 1e-6)
                    self.assertEqual(metrics[name]["outside_joint_range_frames"], 0)
                    self.assertEqual(metrics[name]["capacity_exceeded_frames"], 0)

    async def test_isaac_optional_backend(self):
        with TemporaryDirectory(prefix="wangrove-stdio-test-") as state_dir:
            async with _client(state_dir) as session:
                status = await self.call(session, "backend_status")
                scene = await self.call(session, "scene_create", name="isaac backend boundary")
                result = await self.call(session, "simulation_run", scene_id=scene["scene_id"],
                                         revision=scene["revision"], engine="isaac", seed=7, steps=25)
                self.assertIn(result["status"], {"succeeded", "failed", "unavailable"})
                if status["backends"]["isaac"].get("status") == "unavailable":
                    self.assertEqual(result["status"], "unavailable", result)
                if result["status"] == "succeeded":
                    self.assertTrue(result["metrics"], result)
                    self.assertIn("task_passed", result["metrics"])
                else:
                    self.assertEqual(result["metrics"], {})
                    scene_after = await self.call(session, "scene_get", scene_id=scene["scene_id"])
                    self.assertEqual(scene_after["simulation_evidence"], "unverified")
                    self.assertEqual(await self.call(session, "run_get", run_id=result["run_id"]), result)


if __name__ == "__main__":
    unittest.main()
