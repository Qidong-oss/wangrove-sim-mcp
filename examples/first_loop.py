#!/usr/bin/env python3
"""Run a miss → corrected design → independently simulated hit over MCP stdio.

The native MuJoCo test is a simple free-fall object/target experiment, not a
complete granular-ice or robot-arm simulation. Exit 2 if the engine is absent.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import timedelta
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _payload(result) -> dict:
    if result.isError:
        raise RuntimeError(f"MCP tool error: {result.content!r}")
    value = result.structuredContent
    if value is None:
        texts = [item.text for item in result.content if item.type == "text"]
        if len(texts) != 1:
            raise RuntimeError(f"expected one JSON text result, got {result.content!r}")
        value = json.loads(texts[0])
    if isinstance(value, dict) and set(value) == {"result"} and isinstance(value["result"], dict):
        value = value["result"]
    if not isinstance(value, dict):
        raise RuntimeError(f"expected an object, got {value!r}")
    return value


async def run(state_dir: Path) -> int:
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "wangrove_sim_mcp.server"],
        env={"WANGROVE_SIM_MCP_STATE_DIR": str(state_dir)},
    )
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=120)) as session:
            await session.initialize()

            async def call(tool: str, **arguments):
                return _payload(await session.call_tool(tool, arguments))

            backends = await call("backend_status")
            scene = await call("scene_create", name="Shifted landing target")
            scene_id = scene["scene_id"]
            revision = scene["revision"]
            original_parameters = dict(scene["parameters"])
            baseline = await call("simulation_run", scene_id=scene_id, revision=revision,
                                  engine="mujoco", seed=7, steps=1000)
            if baseline["status"] != "succeeded":
                print(json.dumps({"backend_status": backends, "baseline": baseline}, indent=2))
                return 2 if baseline["status"] == "unavailable" else 1

            # Example's simple, explicit analysis rule: compare the recorded
            # object position and target coordinates. This is an illustrative
            # caller-side rule, not an LLM or full autonomous optimizer.
            candidate_scene = await call("scene_patch", scene_id=scene_id, base_revision=revision,
                                         parameters={"drop_x_m": original_parameters["target_x_m"]})
            candidate = await call("simulation_run", scene_id=scene_id,
                                   revision=candidate_scene["revision"], engine="mujoco", seed=7, steps=1000)
            if candidate["status"] != "succeeded":
                print(json.dumps({"baseline": baseline, "candidate": candidate}, indent=2))
                return 2 if candidate["status"] == "unavailable" else 1
            comparison = await call("compare_runs", baseline_run_id=baseline["run_id"],
                                    candidate_run_id=candidate["run_id"])
            saved_baseline = await call("run_get", run_id=baseline["run_id"])
            saved_scene = await call("scene_get", scene_id=scene_id, revision=revision)
            evidence_intact = saved_baseline == baseline and saved_scene["parameters"] == original_parameters
            success = (
                baseline["metrics"]["task_passed"] is False
                and candidate["metrics"]["task_passed"] is True
                and baseline["run_id"] != candidate["run_id"]
                and evidence_intact
                and comparison["comparable"] is True
                and candidate_scene["simulation_evidence"] == "unverified"
                and candidate_scene["runs"] == []
            )
            print(json.dumps({
                "experiment": "native MuJoCo object drop / target region (simulation only)",
                "scene_id": scene_id,
                "baseline": {"revision": revision, "run": baseline},
                "candidate": {"revision": candidate_scene["revision"], "run": candidate},
                "comparison": comparison,
                "prior_evidence_unchanged": evidence_intact,
                "demonstration_passed": success,
            }, indent=2))
            return 0 if success else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, help="persist revisions and run evidence (default: temporary)")
    args = parser.parse_args()
    if args.state_dir:
        return asyncio.run(run(args.state_dir.expanduser().resolve()))
    with TemporaryDirectory(prefix="wangrove-first-loop-") as path:
        return asyncio.run(run(Path(path)))


if __name__ == "__main__":
    raise SystemExit(main())
