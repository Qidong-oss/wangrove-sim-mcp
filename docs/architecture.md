# Architecture and boundaries

This repository is an independent simulation execution service. It does not embed a language model, command real hardware, or replace a physics engine. A caller (human-authored client or an agent) decides what to try next, and the MCP tool interface executes bounded, auditable operations.

```
Author / agent
  |  structured MCP tools over local stdio
  v
Scene revisions + run records -> bounded engine adapter -> simulator
  |                                    |
  +---- recorded evidence <-------------+
  |
  v
Compare evidence -> caller proposes a new revision -> rerun
```

## Stable boundaries

- Scene identity is stable; edits create new immutable revisions. Old runs remain attached to the exact revision they executed. An input change never inherits an earlier pass.
- The backend accepts the same versioned scene contract. A solver failure or missing runtime is an explicit result, never a successful simulation. A successful solver invocation is distinct from a task passing.
- Each run stores its inputs, seed, planned step count, solver identity/version, metrics and outcome. Comparison is restricted to compatible evidence. Equivalence between distinct engines has to be experimentally checked, not assumed.
- A local process is owned by its caller. v0.1 is not a remotely accessible multi-tenant service. A future HTTP deployment must add authentication, tenant isolation, quotas, job cancellation and storage policy prior to exposure. Never make arbitrary shell/Python execution an MCP tool.

## Form model batches

[Form checks](form-batch.md) use a separate receipt store. Each exported model
and its optional motion have their own digests. No caller path, mesh, plugin or
script is accepted. The service rebuilds allowlisted XML, runs each item in a
short-lived worker with a timeout, and records failures alongside successful
solver returns. The scene revision and comparison API continues to apply to
drop tests only. This release does not add remote serving, fabrication output,
a cloth solver or hardware control.

## Initial scientific experiment

A small sphere is dropped under gravity toward a marked target region on a work surface. This is a real rigid-body test of solver execution and an intentionally simple model. It is not a robot, a scoop, a fluid/cloth solver, or a granular material simulation. A first placement misses the target; an edited placement meets the target condition if the measured final state passes the declared criterion. See the actual tests and raw measurements.

This is a minimum reproducible test of the interface, not evidence of real-world accuracy or a claim that the system autonomously designed a robot. The agent or sample client performs edits. Future task-specific adapters must explicitly identify their model assumptions and metrics.

## Staged roadmap (not implemented unless demonstrated by tests)

1. **v0.1 — local protocol and physics:** stable typed operations, scene revisions, one native MuJoCo rigid-body example, baseline/candidate comparison, honest optional Isaac adapter capability boundary.
2. **v0.2 — robot scenes:** versioned assets and safe whitelisted primitive/object/robot composition, model provenance, joint limits, collision, contact, camera and rendering APIs; move beyond the diagnostic sphere with a real manipulator model.
3. **v0.3 — simulation jobs:** remote GPU worker with bounded queued jobs, polling/cancellation, structured results, logs, snapshots, and reproducible seeds; native Isaac Sim smoke validation with an actual GPU. Common scene descriptions map to MJCF/USD with explicit conversion losses; compare only equivalent observables.
4. **v0.4 — design/skill experimentation:** task constraints, reusable atomic skills, controlled parameter searches, held-out validation, failure taxonomy and independent retest. The orchestration loop belongs upstream; the execution layer never silently substitutes models or results.

## References

- [Model Context Protocol specification](https://modelcontextprotocol.io/specification/)
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
- [MuJoCo documentation](https://mujoco.readthedocs.io/en/stable/)
- [NVIDIA Isaac Sim Agent Skills](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/development_tools/agent_skills.html)
- [Reference project: Isaac Sim MCP](https://github.com/omni-mcp/isaac-sim-mcp) (inspiration, not a bundled dependency)
