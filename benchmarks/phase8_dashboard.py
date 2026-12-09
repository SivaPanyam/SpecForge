"""Drive the live Streamlit app and its real loopback CPU backend."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import time

import httpx


def wait(client,url,process):
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        try:
            if client.get(url,timeout=2).is_success:
                return
        except httpx.HTTPError:
            time.sleep(.25)
        if process.poll() is not None:
            raise RuntimeError(f"server exited before ready at {url}")
    raise TimeoutError(url)


def run(backend_python,dashboard_python,output):
    if output.exists():
        raise FileExistsError(output)
    env=dict(os.environ,SPECFORGE_API="http://127.0.0.1:8720")
    environ={"env":env,"stderr":subprocess.STDOUT}
    with ExitStack() as stack:
        client=stack.enter_context(httpx.Client(timeout=35,trust_env=False))
        for label,args,health in (
            ("api",[backend_python,"-m","specforge.api","--port","8720"],
             "http://127.0.0.1:8720/api/v1/health/live"),
            ("dashboard",[dashboard_python,"-m","streamlit","run","dashboard.py","--server.port=8721",
                          "--server.headless=true","--server.enableAgentApi=true"],
             "http://127.0.0.1:8721/_stcore/health")):
            logs=stack.enter_context(output.with_suffix(f".{label}.log").open("x",encoding="utf-8"))
            proc=subprocess.Popen(args,stdout=logs,**environ)
            def stop(p=proc):
                p.terminate()
                p.wait(timeout=30)
            stack.callback(stop)
            wait(client,health,proc)
        url="http://127.0.0.1:8721/_stcore/agent"
        client.get(url+"/openapi.json").raise_for_status()
        def interact(**body):
            deadline=time.monotonic()+100
            while time.monotonic()<deadline:
                response=client.post(url+"/interact",json=body)
                if response.is_error:
                    raise RuntimeError(response.text[:1200])
                data=response.json()
                if response.status_code==202:
                    body={"session_id":data["session_id"]}
                    time.sleep(.2)
                    continue
                if data.get("status")!="ready":
                    raise RuntimeError(json.dumps(data)[:3500])
                return data
            raise TimeoutError("Streamlit did not return a ready snapshot")

        initial=interact()
        session=initial["session_id"]
        interact(session_id=session,widget_state={"max_tokens":4},trigger={"key":"start"})
        end=time.monotonic()+120
        for _ in range(240):
            state=client.get("http://127.0.0.1:8720/api/v1/metrics").json()
            if state["counters"]["completed"]:
                break
            if state["counters"]["error"] or time.monotonic()>=end:
                raise RuntimeError(f"playground generation failed: {state}")
            time.sleep(.5)
        else:
            raise RuntimeError("playground generation did not finish")
        generated=interact(session_id=session)
        assert "Committed tokens" in json.dumps(generated)
        for name in ("Benchmarks","Hardware"):
            state=interact(session_id=session,widget_state={"workspace":name})
            title="Benchmark evidence" if name=="Benchmarks" else "Hardware monitor"
            assert title in json.dumps(state), json.dumps(state)[:3500]
            if name=="Benchmarks":
                state=interact(session_id=session,widget_state={"experiment":"Phase 7.1 · v2"})
                assert "phase7-parity-v2" in json.dumps(state)
        output.write_text(json.dumps(dict(playground=True,v1=True,v2=True,hardware=True,
                                          completed=1,agent_api=True),indent=2),encoding="utf-8")
        print(output,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-python",default=".venv-phase1/Scripts/python.exe")
    parser.add_argument("--dashboard-python",default=".venv-dashboard/Scripts/python.exe")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.backend_python,args.dashboard_python,args.output)
