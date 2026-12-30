"""Wangrove Sim MCP local stdio server."""
from __future__ import annotations

from pathlib import Path
import os
from typing import Any
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import StrictInt

from .service import SimulationService


def create_server(service: SimulationService | None = None) -> FastMCP:
    if service is None:
        state = os.environ.get("WANGROVE_SIM_MCP_STATE_DIR")
        service = SimulationService(Path(state) if state else Path.home() / ".wangrove-sim-mcp")

    mcp = FastMCP(
        "Wangrove Sim MCP",
        instructions=(
            "Use bounded synthetic scene tools, not arbitrary code or hardware. "
            "Supply a revision for drop tests. Form batches check models and optional poses. Scene edits "
            "invalidate prior evidence for the new revision. Treat failed/unavailable "
            "runs as unverified, and successful runs only as simulated evidence."
        ),
    )
    read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    local_write = ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False,
    )

    @mcp.tool(annotations=read_only)
    def backend_status() -> dict[str, Any]:
        """Inspect locally available simulation backends and limits; never launch a simulation."""
        return service.backend_status()

    @mcp.tool(annotations=local_write)
    def scene_create(name: str, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
        """Create a synthetic drop-test scene (revision 1) with optional SI-valued overrides.

        Accepted parameters: drop_x_m, target_x_m, target_half_width_m,
        drop_height_m, object_radius_m, friction, mass_kg.
        """
        return service.scene_create(name, parameters)

    @mcp.tool(annotations=read_only)
    def scene_get(scene_id: str, revision: StrictInt | None = None) -> dict[str, Any]:
        """Get the current or selected immutable scene revision; show only its own run evidence."""
        return service.scene_get(scene_id, revision)

    @mcp.tool(annotations=local_write)
    def scene_patch(
        scene_id: str, base_revision: StrictInt, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        """Create a new revision via a bounded SI parameter patch. Preserve prior revisions and runs.

        The base revision must be current; no stale evidence is inherited.
        """
        return service.scene_patch(scene_id, base_revision, parameters)

    @mcp.tool(annotations=local_write)
    def simulation_run(
        scene_id: str, revision: StrictInt, engine: str = "mujoco",
        seed: StrictInt = 0, steps: StrictInt = 1000,
    ) -> dict[str, Any]:
        """Run the selected scene revision in a specified backend (mujoco/isaac).

        Steps are 1..10000; the seed is 0..4294967295. Persist all outcomes,
        including explicit failures/unavailability. Success means solver execution,
        not necessarily task success, and is never evidence of a real robot.
        """
        return service.simulation_run(scene_id, revision, engine, seed, steps)

    @mcp.tool(annotations=read_only)
    def run_get(run_id: str) -> dict[str, Any]:
        """Read immutable simulation evidence by its run identifier."""
        return service.run_get(run_id)

    @mcp.tool(annotations=read_only)
    def compare_runs(baseline_run_id: str, candidate_run_id: str) -> dict[str, Any]:
        """Compare two successful runs with the same scene, template, seed, steps, engine and version.

        List intentionally changed parameters and common numerical differences.
        Refuse comparisons for incomplete or incompatible evidence.
        """
        return service.compare_runs(baseline_run_id, candidate_run_id)

    @mcp.tool(annotations=local_write)
    def form_batch_simulate(
        models: list[dict[str, Any]], steps: StrictInt = 120,
    ) -> dict[str, Any]:
        """Run 1..12 primitive Form MJCF models for 1..1000 zero-input MuJoCo steps.

        Each model requires id (unique ASCII letters/digits/_/- up to 64)
        and xml (inline primitive MJCF up to 64 KiB). Lamp models may include
        trajectory (108x9 joint poses at 24 Hz) and targets (108x3 right gripper
        positions in meters, left mirrored across y=0) for an additional inverse
        dynamics and reach check. No assets, paths, plugins,
        code, external loads or hardware. Each result fingerprints the input.
        Completion means solver execution, never task success. Check the metrics.
        """
        return service.form_batch_simulate(models, steps)

    @mcp.tool(annotations=read_only)
    def form_batch_get(batch_id: str) -> dict[str, Any]:
        """Recover one immutable Form receipt by batch ID; input XML is not stored."""
        return service.form_batch_get(batch_id)

    return mcp


def main() -> None:
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
