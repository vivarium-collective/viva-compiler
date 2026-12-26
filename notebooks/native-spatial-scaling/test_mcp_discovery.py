"""Fresh native discovery through both MCP connectors.

Run next to investigation.py and scale_model.py with their native requirements,
plus the coordinated viva-core/Workbench/viva-mcp branches. No external service
is contacted. The hosted fixture implements the existing compose-api HTTP wire
contract, and a trusted test worker runs the real compiled native campaign.
It is NOT a deployed compose-api worker or a test of production authentication,
SLURM, or environment provisioning.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
from email.parser import BytesParser
from email.policy import default
import hashlib, io, json, os, threading, time, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from fastmcp import Client
from viva_core.experiment_execution import execute_reserved_plan
from viva_core.recorded_investigation import RecordedWorkspace
from viva_mcp import server as hosted
from vivarium_workbench.lib.mcp_server import build_mcp
import investigation as inv
from scale_model import Params, bind_template, compile_model, BUILD

ROOT = Path(os.environ.get("VIVA_MCP_TEST_OUTPUT", "mcp-discovery-evidence")).resolve()
BASE = Params(side=32,grid=32,blocks=8,block=50,gain=0.,gain2=0.,diffusion=.08)
# Deliberately use fresh roots in each mode; never consume the original campaign cache.


class NativeExperimentExecutor:
    native_execution = True

    def __init__(self, root):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=False)
        self.templates = {}
        self.calls=0

    def execute_experiment_plan(self, workspace, planned):
        self.calls += 1
        folder=self.root/f"experiment-{self.calls:02d}"
        def bind(spec, rep, path):
            base=Params(seed=123,**spec["initial_state"])
            # The fixture accepts only an operator-installed, bounded model family.
            if (base.side != BASE.side or base.grid != BASE.grid or base.blocks != BASE.blocks
                or base.block != BASE.block or spec["solver"]!="native-abi-v1"
                or spec["protocol"]!="spatial-cascade-fixed-barrier/v1"
                or spec["horizon"]!=BASE.blocks*BASE.block):
                raise ValueError("Unregistered experimental environment")
            if not set(spec["intervention"]) <= {"gain","gain2","diffusion","rate1","rate2"}:
                raise ValueError("Unknown intervention")
            if spec["model"] not in self.templates:
                _,_,template,_,_=compile_model(base,deferred=True)
                if template.id != spec["model"]:
                    raise ValueError("Remote template identity mismatch")
                self.templates[spec["model"]]=template
            p=replace(base,seed=rep["seed"],**spec["intervention"])
            plan,_=bind_template(p,self.templates[spec["model"]],path,self.root/"initial-assets")
            return plan
        rows=inv.execute_native_batch(planned,host=BUILD/"viva-host",bind=bind,output_dir=folder,
            readout=inv.readout,readout_id=inv.READOUT_ID)
        answer=[]
        for r in rows:
            source=Path(r["artifact_dir"])
            trace=(source/"trajectory.csv").read_text()
            receipt=(source/"plan-receipt.json").read_text()
            # The result crosses the MCP boundary, including the source data and
            # signed-by-hash receipt, not an unusable server filesystem path.
            row={k:v for k,v in r.items() if k!="artifact_dir"}
            row.update(trajectory_csv=trace,receipt_json=receipt)
            answer.append(row)
        return answer


class ComposeFixture:
    """Small HTTP wire-contract test fixture, not a substitute for compose-api."""
    def __init__(self, executor, workspace):
        self.executor=executor;self.workspace=workspace;self.jobs={};self.api_calls=[]
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def send_json(self,x,code=200):
                self.send_data(json.dumps(x).encode(),"application/json",code)
            def send_data(self,blob,kind,code=200):
                self.send_response(code);self.send_header("Content-Type",kind)
                self.send_header("Content-Length",str(len(blob)));self.end_headers();self.wfile.write(blob)
            def authorize(self):
                # The dedicated loopback credential never leaves this fixture.
                if self.headers.get("Authorization")!="Bearer fixture-private-token":
                    self.send_json({"detail":"Unauthorized"},401);return False
                return True
            def do_POST(self):
                if not self.authorize():return
                url=urlsplit(self.path);q=parse_qs(url.query)
                owner.api_calls.append(["POST",url.path])
                try:
                    assert url.path=="/simulation/run" and q["environment"]==["native-fixture"] and q["visibility"]==["private"],q
                    raw=self.rfile.read(int(self.headers["Content-Length"]))
                    message=BytesParser(policy=default).parsebytes(("Content-Type: "+self.headers["Content-Type"]+"\r\nMIME-Version: 1.0\r\n\r\n").encode()+raw)
                    document=json.loads(next(p.get_payload(decode=True) for p in message.iter_parts() if p.get_param("name",header="content-disposition")=="uploaded_file"))
                    step=document["state"]["experiment"]
                    assert step["address"]=="local:NativeExperimentBatch"
                    plan=step["config"]["plan"]
                    rows=execute_reserved_plan(owner.workspace,plan,owner.executor)
                    payload=io.BytesIO()
                    with zipfile.ZipFile(payload,"w",zipfile.ZIP_DEFLATED) as z:
                        z.writestr("records.json",json.dumps(rows,allow_nan=False))
                    i=len(owner.jobs)+1
                    owner.jobs[i]=payload.getvalue()
                    self.send_json({"simulation_database_id":i,"simulator_database_id":1})
                except Exception as e:
                    import traceback;traceback.print_exc()
                    self.send_json({"detail":str(e)},422)
            def do_GET(self):
                if not self.authorize():return
                url=urlsplit(self.path);q=parse_qs(url.query);owner.api_calls.append(["GET",url.path])
                if url.path.startswith("/simulations/"):
                    i=int(url.path.rsplit("/",1)[-1]);assert i in owner.jobs
                    self.send_json({"simulation_id":i,"experiment_id":f"native-{i}","simulator_id":1,
                                    "container_def_hash":"fixture","status":"completed","visibility":"private","mine":True})
                elif url.path=="/results/simulation/status":
                    i=int(q["simulation_id"][0]);assert i in owner.jobs
                    self.send_json({"database_id":i,"slurmjobid":i,"correlation_id":str(i),
                                    "job_type":"simulation","sim_id":i,"simulator_id":1,"status":"completed"})
                elif url.path=="/results/simulation/results/file":
                    i=int(q["simulation_id"][0]);self.send_data(owner.jobs[i],"application/zip")
                else:self.send_json({"detail":"Not found"},404)
        self.http=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.http.serve_forever,daemon=True)
    def __enter__(self):
        self.thread.start();return self
    def __exit__(self,*exc):
        self.http.shutdown();self.thread.join();self.http.server_close()
    @property
    def url(self): return f"http://127.0.0.1:{self.http.server_port}"


def campaign(mode, server, output):
    """Full two-cycle authored policy; every experiment travels through MCP."""
    inv.OUT=output;inv.OUT.mkdir(parents=True,exist_ok=False)
    inv.ALL=[];inv.COMPILES=[]
    rpc=[]
    async def execute(plan):
        async with Client(server) as client:
            if mode=="local":
                caps=(await client.call_tool("orient",{})).data["capabilities"]
                assert caps["native_execution"] and caps["planned_experiment_execution"]
                rows=(await client.call_tool("execute_experiment_plan",{"plan":plan})).data["records"]
                rpc.append({"tool":"execute_experiment_plan","runs":len(rows)})
                return rows
            # Existing hosted tools, not a new direct native execution route.
            caps=(await client.call_tool("orient",{})).data["capabilities"]
            assert caps["compose_submission"] and not caps["native_execution"]
            doc={"state":{"experiment":{"_type":"step","address":"local:NativeExperimentBatch",
                    "config":{"plan":plan},"inputs":{},"outputs":{}}}}
            sub=(await client.call_tool("run_simulation",{"document":json.dumps(doc),"environment":"native-fixture",
                      "visibility":"private"})).data
            i=sub["simulation_id"]
            state=(await client.call_tool("simulation_status",{"simulation_id":i})).data
            assert state["status"]["status"]=="completed",state
            got=(await client.call_tool("fetch_results",{"simulation_id":i,"files":["records.json"]})).data
            assert "download_url" not in got
            entry=next(f for f in got["files"] if f["name"]=="records.json")
            rows=json.loads(entry["content"])
            rpc.append({"tool":"run_simulation → simulation_status → fetch_results","simulation_id":i,"runs":len(rows)})
            return rows

    def run_batch(label,template,base,requests,budget,*,record=True):
        plan=inv.plan_experiments(requests,study_spec={"baseline":[{"params":inv.base_config(base)}],
            "observables":["conversion","alignment1","alignment2"]},budget=budget)
        inv.write(inv.OUT/label/"planner.json",plan)
        rows=asyncio.run(execute(plan))
        for row in rows:
            trace=row.pop("trajectory_csv").encode()
            receipt=row.pop("receipt_json").encode()
            assert hashlib.sha256(trace).hexdigest()==row["trajectory_sha256"]
            assert hashlib.sha256(receipt).hexdigest()==row["receipt_sha256"]
            r=json.loads(receipt)
            assert r["status"]=="completed" and r["execution_id"]==row["execution_id"]
            folder=inv.OUT/label/"runs"/row["record_id"];folder.mkdir(parents=True)
            (folder/"trajectory.csv").write_bytes(trace);(folder/"plan-receipt.json").write_bytes(receipt)
            row.update(artifact_dir=str(folder),batch=label,particles=base.n)
            assert row["reused"] is False and row["source_authority"]=="simulated"
        inv.write(inv.OUT/label/"records.json",rows)
        if record:inv.ALL.extend(rows)
        return rows,plan

    inv.run_batch=run_batch
    base=BASE
    t=inv.setup_template(base,"template-32")
    alts={"dual_guidance":{"params":{"gain":10.,"gain2":10.},"statement":"Substrate guidance increases colocalization","mechanism":"two field-guided catalyst populations"},
          "passive":{"params":{"gain":0.,"gain2":0.},"statement":"Thermal redistribution explains colocalization","mechanism":"passive motion"}}
    c1=inv.cycle("cycle-1",{"id":"q-guidance","question":"When does guidance increase substrate colocalization?","source":"authored"},base,t,
                 measure="alignment1",alternatives=alts,axis="diffusion",levels=[.015,.08,.35,.7])
    assert c1["status"]=="completed",c1["status"]
    nextq={"id":"q-downstream","question":c1["synthesis"]["next_question"],"source":c1["synthesis"]["evidence_fingerprint"],
           "trigger":c1["synthesis"]["next_question_trigger"]}
    base2=replace(base,diffusion=c1["preregistration"]["regime"]["diffusion"])
    alts2={"dual_guidance":{"params":{"gain":10.,"gain2":10.},"statement":"Guidance of both catalysts improves final product","mechanism":"second catalyst follows intermediate B"},
           "first_only":{"params":{"gain":10.,"gain2":0.},"statement":"Only first catalyst guidance explains conversion","mechanism":"second catalyst passive"}}
    c2=inv.cycle("cycle-2",nextq,base2,t,measure="conversion",alternatives=alts2,axis="rate2",levels=[.08,.2,.38,.7,1.2],
                 parents=[v["id"] for v in c1["model_versions"].values()])
    assert c2["status"]=="completed",c2["status"]
    assert c2["question"]["source"]==c1["synthesis"]["evidence_fingerprint"]
    result={"mode":mode,"rpc":rpc,"cycles":[c1,c2],"runs":inv.ALL,"actual_runs":len(inv.ALL),
            "max_mass_error":max(r["measurements"]["relative_mass_error"] for r in inv.ALL)}
    inv.write(output/"summary.json",result)
    print(mode, len(inv.ALL),"fresh runs",[(c["preregistration"]["regime"],c["evaluation"]["effect"]) for c in (c1,c2)],flush=True)
    return result


def main():
    ROOT.mkdir(parents=True,exist_ok=False)
    # Distinct workspaces, distinct native executions. All result files inspected
    # by the scientific driver were returned to it through MCP tool results.
    local_ws=ROOT/"local-workspace";local_ws.mkdir();(local_ws/"workspace.yaml").write_text("name: local-native-test\n")
    remote_ws=ROOT/"remote-workspace";remote_ws.mkdir();(remote_ws/"workspace.yaml").write_text("name: remote-native-test\n")
    local=NativeExperimentExecutor(ROOT/"local-worker")
    remote=NativeExperimentExecutor(ROOT/"hosted-worker")
    a=campaign("local",build_mcp(local_ws,experiment_executor=local),ROOT/"local-client")
    with ComposeFixture(remote,remote_ws) as fixture:
        # Existing hosted rules require private authenticated submissions.
        os.environ.update(COMPOSE_API_URL=fixture.url,COMPOSE_API_TOKEN="fixture-private-token",VIVA_MCP_HOSTED="1",
                          VIVA_MCP_INLINE_MAX_BYTES=str(2*1024*1024))
        b=campaign("hosted",hosted.mcp,ROOT/"hosted-client")
        assert len(fixture.jobs)==4
        assert len(fixture.api_calls)==16,fixture.api_calls
        inv.write(ROOT/"compose-http-calls.json",fixture.api_calls)
    by_a={r["record_id"]:r for r in a["runs"]};by_b={r["record_id"]:r for r in b["runs"]}
    assert by_a.keys()==by_b.keys()
    for rid,ra in by_a.items():
        rb=by_b[rid]
        assert ra["measurements"]==rb["measurements"],rid
        assert ra["trajectory_sha256"]==rb["trajectory_sha256"],rid
    for ca,cb in zip(a["cycles"],b["cycles"]):
        assert ca["synthesis"]["evidence_fingerprint"]==cb["synthesis"]["evidence_fingerprint"]
        assert ca["evaluation"]["verdicts"]==cb["evaluation"]["verdicts"]
    report={"local_runs":len(by_a),"hosted_runs":len(by_b),"exact_trajectory_matches":len(by_a),
            "local_calls":a["rpc"],"hosted_calls":b["rpc"],"compose_api_calls":fixture.api_calls,
            "local_mass_error":a["max_mass_error"],"hosted_mass_error":b["max_mass_error"],
            "cycles":[{"id":c["id"],"regime":c["preregistration"]["regime"],"effect":c["evaluation"]["effect"],
                       "verdicts":c["evaluation"]["verdicts"],"fingerprint":c["synthesis"]["evidence_fingerprint"],
                       "next_question":c["synthesis"]["next_question"]} for c in a["cycles"]]}
    inv.write(ROOT/"parity.json",report)
    print("PASS",json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
