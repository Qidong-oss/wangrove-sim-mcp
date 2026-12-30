"""Bounded schema, integrity, failure isolation and genuine native checks."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys

import pytest

from wangrove_sim_mcp.backends import form_batch
from wangrove_sim_mcp.service import SimulationService

XML = """<mujoco model="pendulum">
<worldbody><body name="link"><joint name="arm" type="hinge" axis="0 1 0"/>
<geom type="box" size=".2 .1 .1" pos=".2 0 0" mass="1"/>
</body></worldbody></mujoco>"""
CASE = {"id": "ok", "xml": XML}


@pytest.mark.parametrize("models,steps", [
    ([], 1), ([CASE] * 13, 1), ([CASE, CASE], 1),
    ([dict(CASE, id="bad/id")], 1), ([{"xml": XML}], 1),
    ([CASE], True), ([CASE], 0), ([CASE], 1001), ([CASE], 1.5),
])
def test_batch_shape_fails_before_evidence(models, steps, tmp_path):
    service = SimulationService(tmp_path)
    with pytest.raises(ValueError):
        service.form_batch_simulate(models, steps)
    assert not list(service.batch_dir.iterdir())


@pytest.mark.parametrize("xml", [
    "", XML[:30], XML * 1000, "<!DOCTYPE mujoco>" + XML,
    XML.replace("<worldbody>", '<include file="item.xml"/><worldbody>'),
    XML.replace("<worldbody>", '<asset><mesh file="part.obj"/></asset><worldbody>'),
    XML.replace("<worldbody>", '<size memory="1G"/><worldbody>'),
    XML.replace("<body ", '<replicate count="24"><body ').replace("</body>", "</body></replicate>"),
    XML.replace('type="box"', 'type="mesh"'), XML.replace('mass="1"', 'mass="1e1000"'),
    XML.replace('mass="1"', 'mass="nan"'), XML.replace('mass="1"', 'file="item.stl"'),
    XML.replace("<body ", "<body>" * 18 + "<body ").replace("</body>", "</body>" * 19),
    XML.replace("pendulum", "foo&amp;bar"), XML.replace("pendulum", "ürdf"),
    XML.replace("<worldbody>", '<option timestep="1"/><worldbody>'),
    XML.replace("<worldbody>", '<extension><plugin plugin="x"/></extension><worldbody>'),
])
def test_unsafe_or_oversized_model_never_reaches_worker(monkeypatch, xml):
    monkeypatch.setattr(form_batch, "_run", lambda *_: pytest.fail("worker must not be invoked"))
    item = form_batch.simulate([{"id": "sample", "xml": xml}], 1)[0]
    assert item["status"] == "rejected" and not item["metrics"]


def test_input_bounds_and_received_fields():
    q = [[0] * 9 for _ in range(108)]
    for change in [
        {"trajectory": q[:100]}, {"trajectory": [[True] * 9] * 108},
        {"trajectory": [[float("inf")] * 9] * 108}, {"trajectory": q, "targets": []},
        {"targets": [[0] * 3] * 108}, {"file": "external.xml"},
    ]:
        assert form_batch.simulate([{**CASE, **change}], 1)[0]["status"] == "rejected"


def test_worker_failure_isolation_and_restart(monkeypatch, tmp_path):
    def worker(*args, **kwargs):
        xml = json.loads(kwargs["input"])["xml"]
        if "timeout" in xml:
            raise subprocess.TimeoutExpired("worker", 8)
        if "crash" in xml:
            raise subprocess.CalledProcessError(1, "worker")
        if "invalid" in xml:
            return subprocess.CompletedProcess([], 0, '{"status":"succeeded","metrics":{}}')
        return subprocess.CompletedProcess([], 0, '{"status":"unavailable","error":"missing engine"}')

    monkeypatch.setattr(subprocess, "run", worker)
    tests = [dict(id=k, xml=XML.replace("pendulum", k)) for k in ("timeout", "crash", "invalid", "missing")]
    record = SimulationService(tmp_path).form_batch_simulate(tests)
    assert record["counts"] == {"succeeded": 0, "failed": 3, "unavailable": 1, "rejected": 0}
    assert all(not item["metrics"] for item in record["results"])
    assert "<mujoco" not in json.dumps(record)
    assert not list((tmp_path / "runs").glob("*.json"))
    later = SimulationService(tmp_path)
    assert later.form_batch_get(record["batch_id"]) == record
    with pytest.raises(ValueError):
        later.form_batch_get("../records")


@pytest.mark.skipif(find_spec("mujoco") is None, reason="native MuJoCo not installed")
def test_native_mixed_batch_and_model_identity(tmp_path):
    broken = XML.replace('mass="1"', 'mass="-2"')
    service = SimulationService(tmp_path)
    batch = service.form_batch_simulate([
        {"id": "bad", "xml": "<mujoco/>"}, {"id": "broken", "xml": broken}, CASE,
    ], 37)
    assert [r["status"] for r in batch["results"]] == ["rejected", "failed", "succeeded"], batch
    ok = batch["results"][-1]
    assert ok["sha256"] == hashlib.sha256(XML.encode()).hexdigest()
    assert ok["engine_version"] and ok["metrics"]["steps_executed"] == 37
    assert ok["metrics"]["final_max_abs_generalized_displacement_si"] > 0.001
    assert ok["metrics"]["simulated_seconds"] == pytest.approx(37 * .002)
    assert "task_passed" not in ok["metrics"]
    second = service.form_batch_simulate([dict(CASE, xml=XML.replace('mass="1"', 'mass="2"'))], 37)
    assert second["batch_id"] != batch["batch_id"]
    assert second["results"][0]["sha256"] != ok["sha256"]
    assert second["results"][0]["metrics"]["total_mass_kg"] == pytest.approx(2)
    assert service.form_batch_get(batch["batch_id"]) == batch


@pytest.mark.skipif(find_spec("mujoco") is None, reason="native MuJoCo not installed")
def test_cli_filters_studio_metadata_and_rechecks_receipts(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "verify_forms.py"
    file = tmp_path / "studio.json"
    batch = {
        "schema": "Wangrove.Draft-ARISE/1", "models": [CASE], "steps": 12,
        "report": {"brief": "private-example-do-not-forward"},
        "simulationOnly": True, "executionAllowed": False,
    }
    file.write_text(json.dumps(batch), encoding="utf-8")
    state = tmp_path / "receipts"
    cli = subprocess.run(
        [sys.executable, str(script), str(file), "--state-dir", str(state)],
        capture_output=True, text=True, check=True, timeout=60,
    )
    receipt = json.loads(cli.stdout)
    assert receipt["counts"]["succeeded"] == 1
    assert receipt["results"][0]["metrics"]["steps_executed"] == 12
    assert "private-example-do-not-forward" not in cli.stdout + cli.stderr
    assert SimulationService(state).form_batch_get(receipt["batch_id"]) == receipt
