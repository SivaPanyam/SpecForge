"""Live loopback smoke and bounded load test for the pinned models."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter, sleep

import httpx

from benchmarks.phase7_design import digest, json_bytes
from benchmarks.phase7_v2 import ORIGINAL_SHA


def sse(response):
    response.raise_for_status()
    kind = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            kind = line[7:]
        elif line.startswith("data: ") and kind:
            yield kind, json.loads(line[6:])
            kind = None


def wait_idle(client, limit=30):
    end = perf_counter() + limit
    while perf_counter() < end:
        state = client.get("/metrics").json()
        if state["queued"] == state["active"] == 0:
            return state
        sleep(.05)
    raise RuntimeError("serving capacity did not recover")


def run(device, output, archive):
    if output.exists():
        raise FileExistsError(output)
    manifest_bytes = (archive / "manifest.json").read_bytes()
    if digest(manifest_bytes) != ORIGINAL_SHA:
        raise ValueError("original archived manifest digest differs")
    manifest = json.loads(manifest_bytes)
    index = manifest["indexes"]["external"]
    args = [sys.executable, "-m", "specforge.api", "--device", device, "--queue", "1",
            "--index", str(archive / index["file"]), "--index-sha256", index["hash"]]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args += ["--port", str(port)]
    with output.with_suffix(".log").open("x", encoding="utf-8") as logs:
        server = subprocess.Popen(args, stdout=logs, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}/api/v1", timeout=200) as client:
                end = perf_counter() + 180
                while perf_counter() < end:
                    try:
                        if client.get("/health/live", timeout=1).is_success:
                            break
                    except httpx.HTTPError:
                        sleep(.25)
                    if server.poll() is not None:
                        raise RuntimeError("inference server exited during startup")
                else:
                    raise TimeoutError("inference server did not start")

                def generate(**request):
                    response = client.post("/generate", json=request)
                    if not response.is_success:
                        raise RuntimeError(f"{response.status_code}: {response.text}")
                    return response.json()

                body = dict(prompt="A telescope collects light", max_new_tokens=4, ignore_eos=True)
                results = {"cached": generate(**body)}
                for mode in ("speculative", "retrieval", "adaptive", "uncached"):
                    results[mode] = generate(**body, mode=mode, index="local" if mode in ("adaptive", "retrieval") else None,
                                             explore=(mode == "adaptive"))
                    assert results[mode]["token_ids"] == results["cached"]["token_ids"], mode
                with client.stream("POST", "/generate/stream", json=body) as response:
                    events = list(sse(response))
                assert [x["token_id"] for kind,x in events if kind=="token"] == results["cached"]["token_ids"]
                assert events[-1][0]=="completed"
                assert ("".join(x["text_delta"] for kind,x in events if kind=="token")
                        + events[-1][1]["text_delta"] == results["cached"]["text"])
                stochastic = generate(**body, mode="retrieval", do_sample=True, seed=73, top_k=20)
                assert stochastic["fallback_reason"] == "stochastic_retrieval_cached"
                archived_match=None
                if device=="cuda":
                    ids=json.loads((archive/"prompts.json").read_bytes())["dracula-long"]
                    case = next(c for c in manifest["cases"] if c["id"] == "dracula-long")
                    if digest(json_bytes(ids)) != case["hash"]:
                        raise ValueError("archived replay token IDs differ from the manifest")
                    long=dict(input_ids=ids,max_new_tokens=128,ignore_eos=True)
                    base=generate(**long)
                    repaired=generate(**long,mode="adaptive",index="local",explore=True,draft_length=8)
                    expected=json.loads((archive/"raw/dracula-long--00.json").read_bytes())["rows"]["B0"]["output"]
                    assert base["token_ids"] == repaired["token_ids"] == expected
                    archived_match=len(expected)

                long=dict(prompt="A telescope collects light",max_new_tokens=128,ignore_eos=True)
                with ExitStack() as stack:
                    first = sse(stack.enter_context(client.stream("POST","/generate/stream",json=long)))
                    _, active = next(first)
                    second = sse(stack.enter_context(client.stream("POST","/generate/stream",json=long)))
                    _, queued = next(second)
                    rejected=client.post("/generate",json=body)
                    assert rejected.status_code==429
                    assert client.post(f"/requests/{queued['request_id']}/cancel").is_success
                    assert list(second)[-1][0]=="cancelled"
                    started=perf_counter()
                    assert client.post(f"/requests/{active['request_id']}/cancel").is_success
                    assert list(first)[-1][0]=="cancelled"
                    cancellation=perf_counter()-started
                wait_idle(client)
                with client.stream("POST","/generate/stream",json=long) as response:
                    assert next(sse(response))[0]=="started"
                wait_idle(client)
                assert generate(**body)["token_ids"] == results["cached"]["token_ids"]
                runtime=client.get("/runtime").json()
                assert runtime["loads"] == {"target":1,"draft":1,"index":1}
                metrics=wait_idle(client)
                assert metrics["counters"]["cancelled"] >= 3
                report=dict(device=device,runtime=runtime,mode_metrics={k:v["metrics"] for k,v in results.items()},
                            archived_parity_tokens=archived_match,sse=True,stochastic_fallback=True,
                            cancellation_seconds=cancellation,queue_rejection=rejected.status_code,
                            disconnect_cleanup=True,metrics=metrics)
                output.write_text(json.dumps(report,indent=2),encoding="utf-8")
                print(json.dumps(report),flush=True)
        finally:
            server.terminate()
            server.wait(timeout=30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",required=True,choices=("cpu","cuda"))
    parser.add_argument("--archive",type=Path,default=Path("results/phase7-v1"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.device,args.output,args.archive)
