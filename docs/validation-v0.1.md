# v0.1.0 reference validation

Reference run on 2026-12-30, Linux x86_64, Python 3.12.16, MCP SDK 1.30.0, MuJoCo 4.2.0. This is a CPU rigid-body simulation and software/protocol validation, not hardware verification.

```sh
python -m pytest -q
python examples/first_loop.py
```

- Local suite: **53 passed** (including backend contract, revision storage, real native MuJoCo, and actual stdio MCP client/server tests).
- Sample client: exit code 0; 1000 steps (2 simulated seconds), seed 7 each run.

| Evidence | Baseline revision 1 | Edited revision 2 |
|---|---:|---:|
| Input drop position (m) | 0.00 | 0.18 |
| Final x position (m) | -0.0000352334 | 0.1799647666 |
| Floor-contact steps | 887 | 887 |
| `metrics.task_passed` | false | true |

The candidate had a new ID and revision; before execution it had no verified simulation evidence. The original failure and inputs were preserved. The solver was actually invoked for both runs, with zero reported native warnings. These two selected synthetic scenes do not establish an aggregate success rate, causal generalization across setups, or a robot manipulation outcome.

The optional Isaac Sim process boundary, invalid inputs, unavailable runtime, and result validation passed dedicated tests. Native Kit/PhysX/GPU initialization on a supported Isaac Sim host remains unverified; no Isaac success result is claimed.
