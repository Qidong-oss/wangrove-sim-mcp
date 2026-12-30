# v0.1 acceptance: one real drop-test loop

This document defines the acceptance **criteria**, not a release attestation.
Passing the protocol tests does not itself establish the physical or robot results.

## Run from a clean checkout

Install the MCP service and its native MuJoCo optional dependency with the installation
commands in the project README. Then run:

```sh
python -m unittest discover -s tests -p test_mcp_stdio.py -v
python examples/first_loop.py
```

The integration test launches a new Python subprocess via the official MCP client,
uses stdio JSON-RPC, and calls the public tools rather than importing the service
internals. State is isolated in a temporary directory. The example prints the
baseline and candidate run receipts and their comparison and returns nonzero
if its acceptance criteria fail (`2` specifically means the native runtime is
unavailable). Use `--state-dir ./local-evidence` if you want to keep the example's
evidence. Do not commit evidence generated from private project assets.

## Expected acceptance matrix

| Check | Expected observation |
|---|---|
| Initialize / list tools | MCP handshakes and exposes the advertised scene, simulation, comparison and backend-status tools. |
| Validation | Invalid key, negative mass, zero steps, unknown engine are rejected; scene revision and parameters remain unchanged. |
| Baseline | Native MuJoCo advances the scene at the requested seed and step count. The original drop point is outside the displaced target; physical object settles, native solver completes, task misses. |
| Design change | Patch the drop point to `0.18 m` (the original target center), keep seed `7` and `1000` steps fixed, create a new revision. Old parameters are still accessible. |
| Candidate | Independently advance the updated scene in MuJoCo; actual final object state satisfies the target and settling check. New run ID and revision. |
| Comparison | Compare the two recorded outputs under the same engine, seed and steps; the old run remains a miss. No borrowed result. |
| Persistence | Shut down the server, launch a new server process with the same state directory, retrieve both original run records and old/new scene revisions unchanged. |
| Isaac Sim boundary | Only report real Isaac Sim metrics after actual runtime execution; if not installed or configured, return an explicit unavailable status. An adapter response is not proof that GPU physics ran. |

The starting fixture is a generic SI-unit object drop: drop x `0.0 m`, target x
`0.18 m`, target half-width `0.06 m`, drop height `0.25 m`, object radius `0.015 m`,
friction `0.8`, mass `0.02 kg`. A solver completing normally is different from a
successful task; the baseline solver completes even when the object misses. The
example intentionally changes only the drop position. Its rule-based edit is a
minimal, reviewable caller-side example of the interface, **not** autonomous task
planning or optimization.

## Evidence and limitations

- A passing `test_physical_loop_and_restart` with native MuJoCo installed is required
  for the physical acceptance gate. A `SKIP` due to runtime absence does **not**
  pass that gate. Run the example as an additional executable smoke test.
- The test represents a simple object/target contact and settling problem. It does
  not validate ice granularity, scoop/arm dynamics, sensor fidelity, robot control,
  real-world repeatability, or cross-engine equivalence.
- An actual Isaac Sim host, pinned runtime, GPU, and independent evaluation are
  necessary before declaring any Isaac capability validated. No unavailable result
  may be treated as a successful physical run.
- The repository v0.1 is a local simulation service; no physical robot deployment
  or production web integration is exercised by these acceptance tests.

## Additional v0.1.1 acceptance

The [Form batch checks](form-batch.md) cover native compilation, passive integration, inverse dynamics, model identity and a deliberate short-arm reach failure. Run `python -m pytest -q` with the native backend installed, then `python examples/verify_forms.py`. Native skips do not qualify as passes.
