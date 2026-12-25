"""Windows subprocess memory sampler for local Phase 10.3 runs."""

import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import sys
import threading
import time
import psutil

class Performance(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in
        ("commit", "limit", "peak", "physical", "available", "cache", "kernel",
         "paged", "nonpaged", "page")] + [(name, wintypes.DWORD) for name in ("handles", "processes", "threads")]


def main():
    log, mode, *args = sys.argv[1:]
    start = time.monotonic()
    process = psutil.Process()
    stream = Path(log).open("x", encoding="utf-8")
    lock = threading.Lock()

    def sample(stage):
        memory = process.memory_info()
        perf = Performance()
        ok = ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(perf), ctypes.sizeof(perf))
        row = dict(stage=stage, seconds=round(time.monotonic()-start, 3),
                   rss=memory.rss, private=memory.private, available=psutil.virtual_memory().available)
        if ok:
            row.update(commit=perf.commit*perf.page, limit=perf.limit*perf.page)
        torch_module = sys.modules.get("torch")
        if torch_module and hasattr(torch_module, "cuda") and torch_module.cuda.is_initialized():
            row.update(zip(("cuda_free", "cuda_total"), torch_module.cuda.mem_get_info()))
            row.update(cuda_allocated=torch_module.cuda.memory_allocated(),
                       cuda_reserved=torch_module.cuda.memory_reserved())
        with lock:
            stream.write(json.dumps(row) + "\n")
            stream.flush()

    sample("python_start")
    stop = threading.Event()
    def monitor():
        while not stop.wait(.2):
            sample("sample")
    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        import torch
        sample("torch_import")
        if "--device" in args and args[args.index("--device")+1] == "cuda":
            torch.cuda.init()
            sample("cuda_init")
        from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
        sample("transformers_import")
        from benchmarks import phase10_3 as bench
        sample("benchmark_import")
        def observed(cls, label):
            original = cls.from_pretrained
            def wrapped(*params, **kwargs):
                sample("before_"+label)
                result = original(*params, **kwargs)
                sample("after_"+label)
                return result
            cls.from_pretrained = wrapped
        observed(AutoTokenizer, "tokenizer")
        observed(AutoConfig, "config")
        observed(AutoModelForCausalLM, "weights")
        if mode == "environment":
            path = args[args.index("--checkpoint")+1]
            AutoTokenizer.from_pretrained(path, local_files_only=True)
            AutoConfig.from_pretrained(path, local_files_only=True)
            sample("pre_weight_boundary")
        else:
            original = bench.timed
            def run(*params):
                sample("before_generation")
                result = original(*params)
                sample("after_generation")
                return result
            bench.timed = run
            sys.argv[1:] = args
            bench.cli()
    finally:
        stop.set()
        thread.join()
        sample("exit")
        stream.close()


if __name__ == "__main__":
    main()
