import json
from pathlib import Path
from threading import Event
from time import sleep
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from specforge.api import GenerationRequest, create_app
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.serving import Limits, ModelManager, ServiceError
from test_autoregression import tiny_adapter


class FixtureManager(ModelManager):
    def __init__(self, **limits):
        super().__init__(".", limits=Limits(reserve=0, **limits))
        self.fixture = tiny_adapter()

    def _load(self, role):
        self.loads[role] += 1
        return self.fixture


def parse(response):
    result = []
    for block in response.text.strip().split("\n\n"):
        name, payload = block.splitlines()
        result.append((name.removeprefix("event: "), json.loads(payload.removeprefix("data: "))))
    return result


class ApiTests(TestCase):
    def test_health_schema_allowlisting_and_body_limit(self):
        manager = FixtureManager(body=512)
        with TestClient(create_app(manager)) as api:
            self.assertEqual(api.get("/api/v1/health/live").status_code, 200)
            self.assertFalse(api.get("/api/v1/health/ready").json()["target_resident"])
            for value, expected in (({"model": "../weights"}, "unsupported_model"),
                                    ({"index": "../other"}, "missing_index"),
                                    ({"mode": "tree"}, "unsupported_mode"),
                                    ({"path": "/tmp"}, "invalid_settings")):
                result = api.post("/api/v1/generate", json={"prompt": "a", **value})
                self.assertEqual(result.json()["code"], expected)
            self.assertEqual(api.post("/api/v1/generate", content=b"x" * 513).status_code, 413)
        self.assertEqual(manager.loads["target"], 0)

    def test_sse_and_collected_exact_engine_parity(self):
        manager = FixtureManager()
        prompt = {"input_ids": [2, 3], "max_new_tokens": 5}
        reference = AutoregressiveEngine(manager.fixture).generate_ids(
            (2, 3), GenerationConfig(cache_mode="cached", max_new_tokens=5))
        with TestClient(create_app(manager)) as api:
            collected = api.post("/api/v1/generate", json=prompt).json()
            events = parse(api.post("/api/v1/generate/stream", json=prompt))
            final = events[-1][1]
            tokens = [value for kind, value in events if kind == "token"]
            self.assertEqual([t["token_id"] for t in tokens], list(reference.generated_token_ids))
            self.assertEqual(collected["token_ids"], final["token_ids"])
            self.assertEqual(final["termination"], reference.termination)
            self.assertEqual(final["text"], "".join(t["text_delta"] for t in tokens) + final["text_delta"])
            self.assertEqual([value["sequence"] for _, value in events], list(range(len(events))))
            self.assertEqual([events[0][0], events[-2][0], events[-1][0]], ["started", "metrics", "completed"])
            self.assertEqual(api.post(f"/api/v1/requests/{final['request_id']}/cancel").status_code, 404)
            self.assertEqual(api.get("/api/v1/metrics").json()["counters"]["completed"], 2)
        self.assertEqual(manager.loads["target"], 1)

    def test_utf8_and_eos_stream(self):
        manager = FixtureManager()
        original = manager.fixture.model.forward
        choices = iter([4, 5, 0])
        def scripted(**kwargs):
            result = original(**kwargs)
            result.logits.fill_(-1)
            result.logits[0, -1, next(choices)] = 1
            return result
        with patch.object(manager.fixture.model, "forward", side_effect=scripted), TestClient(create_app(manager)) as api:
            events = parse(api.post("/api/v1/generate/stream", json={"prompt":"a","max_new_tokens":5}))
        tokens = [value for kind,value in events if kind=="token"]
        self.assertEqual([r["token_id"] for r in tokens],[4,5,0])
        self.assertEqual("".join(r["text_delta"] for r in tokens), "é")
        self.assertEqual(events[-1][1]["termination"],"eos")

    def test_context_and_memory_rejection(self):
        manager = FixtureManager(prompt=2)
        manager.target = manager.fixture
        with TestClient(create_app(manager)) as api:
            r = api.post("/api/v1/generate", json={"prompt": "aaa","max_new_tokens":1})
            self.assertEqual((r.status_code,r.json()["code"]),(422,"context_limit"))
            with patch.object(manager,"available",return_value=0):
                r=api.post("/api/v1/generate",json={"prompt":"a","max_new_tokens":1})
            self.assertEqual((r.status_code,r.json()["code"]),(503,"resource_admission"))

    def test_stochastic_retrieval_discloses_cached_fallback(self):
        manager = FixtureManager()
        with TestClient(create_app(manager)) as api:
            r = api.post("/api/v1/generate", json={"prompt":"a","max_new_tokens":4,"mode":"retrieval",
                                                  "do_sample":True,"seed":41})
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()["executed_mode"],"cached")
            self.assertEqual(r.json()["fallback_reason"],"stochastic_retrieval_cached")

    def test_failure_cleanup_and_recovery(self):
        manager = FixtureManager()
        original = manager.prepare
        with TestClient(create_app(manager)) as api:
            with patch.object(manager,"prepare",side_effect=RuntimeError("private filepath")):
                r=api.post("/api/v1/generate",json={"prompt":"a","max_new_tokens":1})
            self.assertEqual(r.json()["code"],"internal_inference_error")
            self.assertNotIn("private",r.text)
            self.assertEqual(api.post("/api/v1/generate",json={"prompt":"a","max_new_tokens":1}).status_code,200)
            self.assertEqual(api.get("/api/v1/metrics").json()["active"],0)

    def test_bounded_queue_active_and_queued_cancellation(self):
        manager=FixtureManager(queue=1)
        app=create_app(manager)
        started, release=Event(),Event()
        original=manager.prepare
        def blocked(req):
            started.set()
            release.wait(5)
            return original(req)
        with TestClient(app) as api, patch.object(manager,"prepare",side_effect=blocked):
            body=GenerationRequest(prompt="a",max_new_tokens=1)
            first=app.state.service.submit(body)
            self.assertTrue(started.wait(2))
            try:
                second=app.state.service.submit(body)
                self.assertEqual(api.get("/api/v1/metrics").json()["queued"],1)
                self.assertEqual(api.post("/api/v1/generate",json=body.model_dump()).status_code,429)
                self.assertEqual(api.post(f"/api/v1/requests/{second.id}/cancel").status_code,200)
                self.assertEqual(api.post(f"/api/v1/requests/{first.id}/cancel").status_code,200)
            finally:
                release.set()
            self.assertEqual(first.future.result(timeout=5)[0],"cancelled")
            self.assertTrue(second.future.cancelled())

    def test_artifacts_separate_and_reject_tampering(self):
        from tempfile import TemporaryDirectory
        from shutil import copytree
        with TemporaryDirectory() as tmp, TestClient(create_app(FixtureManager(),Path(tmp))) as api:
            for name in ("phase7","phase7-v2"):
                copytree(Path("experiments")/name,Path(tmp)/name,ignore=lambda _, names:{"figures"} & set(names))
                r=api.get(f"/api/v1/benchmarks/{name}")
                self.assertEqual(r.status_code,200,r.text)
                self.assertEqual(r.json()["id"],name)
            p=Path(tmp)/"phase7"/"summary.json"
            p.write_bytes(p.read_bytes()+b" ")
            self.assertEqual(api.get("/api/v1/benchmarks/phase7").status_code,503)
            self.assertEqual(api.get("/api/v1/benchmarks/unknown").status_code,404)

    def test_shutdown_cancels_queued_and_signals_active_worker(self):
        from threading import Thread
        manager = FixtureManager(queue=1)
        app = create_app(manager)
        service = app.state.service
        entered, release = Event(), Event()
        original = manager.prepare
        def blocked(req):
            entered.set()
            release.wait(5)
            return original(req)
        with patch.object(manager, "prepare", side_effect=blocked):
            active = service.submit(GenerationRequest(prompt="a"))
            self.assertTrue(entered.wait(2))
            queued = service.submit(GenerationRequest(prompt="a"))
            thread = Thread(target=service.shutdown)
            thread.start()
            try:
                self.assertTrue(active.cancelled.wait(2))
            finally:
                release.set()
                thread.join(5)
            self.assertFalse(thread.is_alive())
        self.assertTrue(queued.future.cancelled())
        self.assertEqual((service.metrics()["active"],service.metrics()["queued"]),(0,0))

    def test_dashboard_event_parser_and_loopback_boundary(self):
        from specforge.dashboard_client import base_url, stream_events
        self.assertEqual(base_url("http://127.0.0.1:8000"),"http://127.0.0.1:8000/api/v1")
        for url in ("http://example.com", "http://127.0.0.1@example.com", "file:///etc/passwd"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                base_url(url)
        values=list(stream_events(["event: token",'data: {"text_delta":"é",','data: "sequence":1}',""]))
        self.assertEqual(values,[("token",{"text_delta":"é","sequence":1})])
