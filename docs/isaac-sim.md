# Optional Isaac Sim worker (v0.1)

The Wangrove adapter targets NVIDIA Isaac Sim 6.3.x on a supported Linux host.
The MCP server itself does not need Isaac Sim, an RTX GPU, or Omniverse Kit.
The first release intentionally does **not** expose arbitrary Python, USD file
paths, remote asset URLs, extension commands, or hardware controls.

## Status: native runtime not yet validated

The worker's process boundary, input checks, missing-runtime path, and evidence
schema are tested without Isaac Sim. Actual headless Kit startup and native PhysX
execution on an Isaac Sim 6.3 workstation are **not verified**. A configured
launcher is not a health check. If imports or initialization fail, results are
explicitly `unavailable` or `failed` with empty metrics, rather than a fallback
simulation. No MuJoCo or synthetic numbers are passed off as Isaac results.

## Set up a GPU host

1. Install Isaac Sim 6.3 according to the [official instructions](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/index.html). Verify the distribution's own headless standalone examples, drivers, and license terms first. This project does not download or license the simulator automatically.
2. Configure the MCP process environment (not an agent tool input) with the trusted absolute path to Isaac Sim's `python.sh` launcher or a Python executable inside the prepared Isaac Sim runtime:

   ```sh
   export WANGROVE_ISAAC_PYTHON=/opt/isaac-sim/python.sh
   ```

3. Query `backend_status` and run the `drop-test` scene with `simulation_run` using engine `isaac`, an explicit scene revision, `seed=0`, and `steps=1000`. The worker invokes its fixed operation in a fresh subprocess with a 300-second wall-clock bound. Kit's logs are isolated from MCP stdio; inspect the trusted host separately if startup fails.
4. First compare a miss (`drop_x_m=0`, `target_x_m=0.18`) with a corrected drop (`drop_x_m=0.18`). Confirm reported physics timestep, actual steps/time, positions, contact, and task outcome. Repeat identical inputs; compare raw evidence rather than assuming cross-engine numerical equality.

## Scope and contract

The diagnostic is a single rigid sphere under gravity above a flat floor with a
square **marked acceptance region**, not a cup or an articulated robot. It uses
SI meters, kilograms, a seeded ±0.1 mm XY perturbation, a 0.002-second step,
coefficient of friction, contact queries, and measured pose/velocity. The
adapter supports only seven bounded numeric parameters (`drop_x_m`,
`target_x_m`, `target_half_width_m`, `drop_height_m`, `object_radius_m`,
`friction`, `mass_kg`). The sphere's entire footprint must be inside the region,
its measured linear speed must be at most 0.01 m/s, and native floor contact must
be present to pass. A completed simulation with a miss is still a successful
*execution* (`status=succeeded`, `metrics.task_passed=false`). Results include
engine version, solver, requested/actual steps, seed, time, and physical metrics.

The worker uses headless Isaac Sim with PhysX CPU dynamics. A compatible GPU
host is still needed for supported Isaac Sim initialization; this is not a claim
of an Isaac GPU benchmark or of rendering parity. The documented 6.3 physics
manager warms up on initialization; the worker restores the initial pose and
zero velocities before counting measured steps. The worker fails on unexpected
simulated time or an incomplete step count. No user scene, simulation or robot
asset is uploaded or fetched.

## Architecture and guardrails

A local MCP service calls an isolated, operator-selected simulator process. The
subprocess receives a validated JSON numeric request via stdin and writes a
bounded JSON result to a server-selected temporary location. The executable,
script, output destination, and operation are never model-controlled; no shell
command or arbitrary code tool is exposed. This is a process boundary, **not a
complete OS security sandbox**. Keep the GPU worker in a least-privilege
container or dedicated account without production credentials or hardware access;
provide separate authenticated job execution and resource quotas before any
multi-tenant deployment. Do not publish this launcher to the internet.

Sources for the original implementation and API boundary (no upstream code is bundled):

- [omni-mcp/isaac-sim-mcp](https://github.com/omni-mcp/isaac-sim-mcp): architectural reference for simulator tool access.
- [Isaac Sim standalone tutorial](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/core_api_tutorials/tutorial_core_hello_world.html): SimulationApp startup and simulation lifecycle.
- [Isaac Sim physics APIs](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.core.simulation_manager/docs/index.html): scene configuration and explicit physics stepping.
- [Isaac Sim contact snippets](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/python_scripting/environment_setup.html): rigid-body and contact queries.
- [Isaac Sim Newton/PhysX documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/physics/newton_physics.html): backend selection and initialization steps.
