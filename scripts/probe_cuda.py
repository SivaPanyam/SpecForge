"""Validate the installed device runtime using small tensor operations."""

import json

import torch


def main() -> int:
    cpu = torch.ones((32, 32))
    torch.testing.assert_close(cpu @ cpu, torch.full_like(cpu, 32))
    report = {"torch": torch.__version__, "runtime": torch.version.cuda,
              "cuda_available": torch.cuda.is_available(), "cpu_matmul": True}
    if not report["cuda_available"]:
        if torch.version.cuda is not None:
            try:
                torch.cuda.init()
            except RuntimeError as error:
                report["cuda_initialization_error"] = str(error)
        print(json.dumps(report, indent=2))
        return 1
    report.update(
        gpu=torch.cuda.get_device_name(),
        compute_capability=torch.cuda.get_device_capability(),
        memory_bytes=torch.cuda.mem_get_info(),
        wheel_architectures=torch.cuda.get_arch_list(),
        bf16_native=torch.cuda.is_bf16_supported(including_emulation=False),
    )
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        if dtype == torch.bfloat16 and not report["bf16_native"]:
            continue
        with torch.inference_mode():
            sample = torch.ones((32, 32), device="cuda", dtype=dtype)
            product = sample @ sample
            torch.cuda.synchronize()
            torch.testing.assert_close(product, torch.full_like(sample, 32))
        report[str(dtype)] = True
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
