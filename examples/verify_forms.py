#!/usr/bin/env python3
"""Send an exported model batch to a local MCP server; verify its saved receipt."""

from __future__ import annotations

import argparse
import asyncio
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def payload(reply) -> dict:
    if reply.isError:
        raise RuntimeError(f"Form request failed: {reply.content!r}")
    obj = reply.structuredContent or json.loads(reply.content[0].text)
    return obj["result"] if set(obj) == {"result"} else obj


async def verify(batch: dict, state_dir: Path) -> dict:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "wangrove_sim_mcp.server"],
        env={"WANGROVE_SIM_MCP_STATE_DIR": str(state_dir)},
    )
    async with stdio_client(server) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=120)) as session:
            await session.initialize()
            record = payload(await session.call_tool("form_batch_simulate", batch))
            restored = payload(await session.call_tool("form_batch_get", {"batch_id": record["batch_id"]}))
            if record != restored or record["steps"] != batch.get("steps", 120):
                raise RuntimeError("Inconsistent receipt.")
            for model, result in zip(batch["models"], record["results"], strict=True):
                if model["id"] != result["id"]:
                    raise RuntimeError("Result order or identity changed.")
                if result["status"] == "rejected":
                    continue
                if hashlib.sha256(model["xml"].encode()).hexdigest() != result["sha256"]:
                    raise RuntimeError("Model fingerprint changed.")
                if "trajectory" in model:
                    motion = {k: model[k] for k in ("trajectory", "targets") if k in model}
                    raw = json.dumps(motion, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    if hashlib.sha256(raw.encode()).hexdigest() != result["motion_sha256"]:
                        raise RuntimeError("Motion fingerprint changed.")
            return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, nargs="?", default=Path(__file__).with_name("lamp-models.json"))
    parser.add_argument("--state-dir", type=Path, help="directory for persistent receipts (default: temporary)")
    args = parser.parse_args()
    export = json.loads(args.batch.read_text(encoding="utf-8"))
    # Studio exports also contain the user brief, traces and local reports.
    # None of those fields are needed or transmitted to the solver.
    if not isinstance(export, dict) or "models" not in export:
        parser.error("Expected a batch containing models.")
    batch = {"models": export["models"], "steps": export.get("steps", 120)}
    if args.state_dir:
        receipt = asyncio.run(verify(batch, args.state_dir.expanduser().resolve()))
    else:
        with TemporaryDirectory(prefix="form-check-") as tmp:
            receipt = asyncio.run(verify(batch, Path(tmp)))
    print(json.dumps(receipt, indent=2, allow_nan=False))
    counts = receipt["counts"]
    if counts["failed"] or counts["rejected"]:
        return 1
    return 2 if counts["unavailable"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
