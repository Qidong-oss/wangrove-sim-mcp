# Wangrove Sim MCP

**Evidence-first simulation tools for an agent-driven robotics workflow.**

Wangrove Sim MCP is an independent local MCP server that connects structured scene edits to native simulation runs and revision-scoped evidence. It is designed as a reusable execution layer for design and skill-planning agents, not a language model or a physics engine itself.

## v0.1.0 — verified minimum

- A local MCP server over stdio, with seven typed tools.
- Bounded, versioned scene parameters, immutable revision history and persisted run records.
- Native headless MuJoCo execution of a rigid-body drop test; results come from the solver rather than a stored animation or assumed result.
- An optional Isaac Sim adapter boundary with explicit runtime availability and errors. **Native Isaac Sim/GPU validation is not claimed in v0.1.0.**
- Comparison of compatible baseline and candidate results. A changed design requires a new simulation; evidence from the previous revision stays attached to it.

The initial benchmark is deliberately small: one sphere falling under gravity and contacting a flat plane with a square target region. It verifies an actual physics-driven iteration but is **not** a complete ice-dispensing robot, arm-control experiment, granular/cloth simulation, autonomous design planner, or hardware validation.

## Install and run

Python 3.11 or newer. This example uses a local virtual environment and the native MuJoCo CPU backend.

```bash
git clone https://github.com/Qidong-oss/wangrove-sim-mcp.git
cd wangrove-sim-mcp
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -c constraints-tested.txt -e '.[mujoco,test]'
python -m pytest -q
python examples/first_loop.py
```

The example starts a real MCP subprocess, runs the original drop scene, edits the drop position, runs the updated scene independently, and compares both results. By default it uses a temporary local evidence directory; pass `--state-dir ./local-evidence` to preserve output locally. Do not commit private evidence files.

### Connect an MCP client

After installing, use the absolute Python path for your virtual environment and a local state directory. This example is conventional local MCP client configuration; exact UI differs by client.

```json
{
  "mcpServers": {
    "wangrove-sim": {
      "command": "/absolute/path/to/wangrove-sim-mcp/.venv/bin/python",
      "args": ["-m", "wangrove_sim_mcp.server"],
      "env": {"WANGROVE_SIM_MCP_STATE_DIR": "/absolute/path/to/local-evidence"}
    }
  }
}
```

`wangrove-sim-mcp` is also an installed command. The local state default is `~/.wangrove-sim-mcp`. Each server process needs its own state directory. This project does not expose a public port or require an LLM API key.

## Tools

| Tool | Function |
|---|---|
| `backend_status` | Report engine availability and limits. |
| `scene_create` | Create a scene with bounded SI-valued parameters. |
| `scene_get` | Read the selected scene revision and its own evidence. |
| `scene_patch` | Apply a parameter patch to the current revision without deleting prior revisions. |
| `simulation_run` | Execute one specified revision, engine, seed and number of steps. |
| `run_get` | Retrieve the immutable record of a particular run. |
| `compare_runs` | Compare compatible runs and show changed inputs and measured differences. |

Solver status `succeeded` means execution completed. `metrics.task_passed` describes whether the defined benchmark objective passed. `failed` and `unavailable` must not be treated as valid simulation evidence.

## Example experiment

| Revision | Drop x | Target x | Expected physical outcome |
|---|---:|---:|---|
| 1 | 0.00 m | 0.18 m | Settled sphere outside target |
| 2 | 0.18 m | 0.18 m | Settled sphere within target |

Both runs use the same seed, step count and solver. The bundled client makes this explicit parameter change, rather than claiming an autonomous planner. The server records actual contact and final position; the revision 1 miss is preserved after revision 2 succeeds.

## Documentation

- [Architecture and roadmap](docs/architecture.md)
- [Isaac Sim adapter boundary](docs/isaac-sim.md)
- [Acceptance criteria](docs/acceptance.md)
- [Reference validation report](docs/validation-v0.1.md)

## 中文简介

万物生长仿真 MCP 是一套独立的机器人仿真执行接口。上层创作 Agent 可以通过工具创建场景、修改参数、选择物理引擎、执行仿真并比较证据。第一版重点打通 **场景修订 → 原生物理求解 → 失败记录 → 参数调整 → 独立复测**，不声称已完成机器人形态设计、技能训练、跨引擎等价验证或真机控制。

后续才逐步增加三维资产和机器人模型、Isaac Sim GPU 工位、传感器、任务约束、批量物理实验和受控技能训练。
