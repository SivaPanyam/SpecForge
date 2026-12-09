"""Streamlit research console backed by the SpecForge localhost HTTP API."""
import os
from queue import Empty

import httpx
import plotly.graph_objects as go
import streamlit as st

from specforge.dashboard_client import StreamJob, get

st.set_page_config(page_title="SpecForge Research Console", layout="wide")
URL = os.environ.get("SPECFORGE_API", "http://127.0.0.1:8000")
MODE_LABELS = {"cached": "Cached target", "uncached": "Uncached target",
               "speculative": "Neural speculation", "retrieval": "Linear retrieval", "adaptive": "Adaptive"}
page = st.sidebar.radio("Workspace", ["Playground", "Benchmarks", "Hardware"], key="workspace")
st.sidebar.caption(URL)


def read(route):
    try:
        return get(URL, route)
    except (ValueError, httpx.HTTPError):
        st.error("Cannot read the local inference service.")
        st.stop()


def number(value, suffix="", digits=2):
    return "Unavailable" if value is None else f"{value:,.{digits}f}{suffix}"


def diagnostic(metrics):
    count = metrics.get("proposed")
    rounds = metrics.get("retrieval_rounds")
    cells = st.columns(3)
    cells[0].metric("Acceptance", number(100 * metrics["accepted"] / count if count else None, "%", 1))
    cells[1].metric("Retrieval hit rate", number(100 * metrics["retrieval_hits"] / rounds if rounds else None, "%", 1))
    cells[2].metric("Verification", number(metrics["verify_seconds"] * 1000
                                         if "verify_seconds" in metrics else None, " ms"))
    fields = ("accepted", "committed", "cache_sync_seconds", "switches", "fallbacks", "strategies")
    detail = {key: metrics[key] for key in fields if key in metrics}
    if detail:
        st.json(detail, expanded=False)


if page == "Playground":
    models = read("/models")
    st.title("Inference playground")
    st.caption("Generate with the pinned SmolLM2 target and inspect each request.")
    settings, output = st.columns([2, 3], gap="large")
    job = st.session_state.get("job")
    active = job is not None and not st.session_state.get("terminal")
    with settings:
        st.subheader("Request")
        prompt = st.text_area("Prompt", value="A telescope collects light from distant stars.", height=150,
                              disabled=active)
        model = st.selectbox("Model", models["models"], disabled=active)
        mode = st.selectbox("Decoding", list(MODE_LABELS), format_func=MODE_LABELS.get, disabled=active)
        max_tokens = st.slider("Maximum new tokens", 1, 128, 32, disabled=active, key="max_tokens")
        request = dict(prompt=prompt, model=model, mode=mode, max_new_tokens=max_tokens)
        with st.expander("Sampling and proposals"):
            request["do_sample"] = st.checkbox("Sample tokens", disabled=active)
            request["temperature"] = st.slider("Temperature", .1, 2., 1., disabled=active)
            request["top_p"] = st.slider("Top-p", .05, 1., 1., disabled=active)
            top_k = st.number_input("Top-k (0 disables)", 0, 49152, 0, disabled=active)
            request["top_k"] = int(top_k) or None
            request["seed"] = int(st.number_input("Seed", 0, 2**31 - 1, 42, disabled=active))
            request["draft_length"] = st.select_slider("Lookahead", [1, 2, 4, 8], 4, disabled=active)
            if mode == "adaptive":
                request["explore"] = st.checkbox("Allow controller exploration", disabled=active)
                request["neural"] = st.checkbox("Enable neural draft", disabled=active)
            if mode in ("retrieval", "adaptive"):
                request["index"] = st.selectbox("Retrieval index", [None, *models["indexes"]],
                                                format_func=lambda v: v or "Off", disabled=active)
        if st.button("Start generation", type="primary", disabled=active or not prompt.strip(), width="stretch", key="start"):
            try:
                st.session_state.update(job=StreamJob(URL, request), terminal=None, text="", token_count=0,
                                        metrics={}, response=None)
                st.rerun()
            except ValueError as error:
                st.error(str(error))

    @st.fragment(run_every=.35 if active else None)
    def transcript():
        st.subheader("Generation")
        job = st.session_state.get("job")
        if job is None:
            st.info("Start a request to see committed output here.")
            return
        was_active = not st.session_state.get("terminal")
        if was_active and st.button("Cancel generation"):
            try:
                job.cancel()
            except httpx.HTTPError:
                st.error("Could not reach the local API to cancel.")
        while True:
            try:
                kind, payload = job.events.get_nowait()
            except Empty:
                break
            if kind == "token":
                st.session_state.text += payload["text_delta"]
                st.session_state.token_count += 1
            elif kind == "metrics":
                st.session_state.metrics = payload
            elif kind == "completed":
                st.session_state.text += payload["text_delta"]
                st.session_state.response = payload
                st.session_state.terminal = "Completed"
            elif kind in ("cancelled", "error"):
                st.session_state.terminal = payload.get("message", "Cancelled")
        if was_active and st.session_state.get("terminal"):
            st.rerun()
        st.caption(st.session_state.get("terminal") or "Receiving committed tokens")
        with st.container(border=True):
            st.text(st.session_state.text or "Waiting for output…")
        data = st.session_state.metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Committed tokens", st.session_state.token_count)
        c2.metric("Latency", number(data.get("seconds"), " s"))
        c3.metric("Throughput", number(data.get("tokens_per_second"), " tok/s"))
        response = st.session_state.response
        if response:
            st.caption(f"{MODE_LABELS[response['executed_mode']]} · {response['device']} · "
                       f"{response['precision']} · {response['termination']}")
            if response.get("fallback_reason"):
                st.warning(response["fallback_reason"])
            with st.expander("Decoding diagnostics"):
                diagnostic(data)
    with output:
        transcript()
elif page == "Benchmarks":
    st.title("Benchmark evidence")
    ids = read("/benchmarks")["experiments"]
    selected = st.radio("Experiment", ids, horizontal=True, key="experiment",
                        format_func=lambda x: "Phase 7 · v1" if x == "phase7" else "Phase 7.1 · v2")
    run = read(f"/benchmarks/{selected or ids[0]}")
    st.caption(f"{run['policy']} · {run['environment']['device']} · {run['environment']['dtype']}")
    if run["failures"]:
        st.warning(f"{len(run['failures'])} recorded invalid arms. Speed estimates use valid pairs.")
    else:
        st.success("No invalid arms in this performance summary.")
    left, right = st.columns(2)
    left.metric("Valid measured arms", f"{run['valid_trials']}/{run['fixed_length_trials']}")
    right.metric("Controller median overhead",
                 number(run["controller"].get("median_overhead_ms"), " ms"))
    columns = {
        "Throughput": ("tps", "tokens/s"), "Paired speedup": ("median", "ratio"),
        "First token": ("ttft_ms", "ms"), "Peak allocated VRAM": ("peak_allocated_mib", "MiB"),
    }
    choice = st.selectbox("Measure", list(columns))
    key, unit = columns[choice]
    rows = [(run["labels"][arm], row) for arm, row in run["methods"].items() if row[key] is not None]
    values = [row[key] for _, row in rows]
    errors = {}
    if key == "median":
        errors = {"array": [max(0, r["interval"][1] - r[key]) if r["interval"] else 0 for _, r in rows],
                  "arrayminus": [max(0, r[key] - r["interval"][0]) if r["interval"] else 0 for _, r in rows],
                  "symmetric": False}
    chart = go.Figure(go.Bar(x=values, y=[x for x, _ in rows], orientation="h", error_x=errors,
                             marker_color="#078477"))
    chart.update_layout(xaxis_title=unit, height=max(330, len(rows)*33), margin=dict(l=12,r=20,t=15,b=20),
                        yaxis=dict(autorange="reversed"))
    if key == "median":
        chart.add_vline(x=1, line_dash="dot")
    st.plotly_chart(chart, width="stretch")
    with st.expander("Benchmark values"):
        st.dataframe([{"Method": label, unit: row[key], "Valid pairs": row["pairs"]}
                      for label, row in rows], hide_index=True)
    with st.expander("Provenance and runtime"):
        st.code(run["provenance"], language=None)
        st.json(run["environment"])
else:
    st.title("Hardware monitor")
    st.caption("VRAM and host readings are captured after each request.")
    st.button("Refresh readings")
    state = read("/metrics")
    runtime = read("/runtime")
    memory = state.get("memory") or {}
    cols = st.columns(3)
    cols[0].metric("Active requests", state["active"])
    cols[1].metric("Queue depth", state["queued"])
    cols[2].metric("Free VRAM", number(memory["free"] / 2**20 if memory.get("free") is not None else None, " MiB"))
    st.dataframe([{"Reading": name, "MiB": number(memory[key] / 2**20 if memory.get(key) is not None else None)}
                  for name,key in (("Torch allocated","allocated"),("Torch reserved","reserved"),("Host RSS","rss"))],
                 hide_index=True)
    st.json(runtime, expanded=False)
