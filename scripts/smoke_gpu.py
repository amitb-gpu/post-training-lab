"""GPU smoke test: forward and backward in bf16 on the GPU. Exits non-zero on failure."""
import platform

import torch

assert torch.cuda.is_available(), "no CUDA device"
major, minor = (int(x) for x in torch.version.cuda.split(".")[:2])
assert (major, minor) >= (12, 8), f"need a cu128+ build, got {torch.version.cuda}"
assert torch.cuda.is_bf16_supported()
torch.manual_seed(0)
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
loss = (x @ x).float().mean()
loss.backward()
torch.cuda.synchronize()
assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
props = torch.cuda.get_device_properties(0)
print(f"python {platform.python_version()} | torch {torch.__version__} | cuda {torch.version.cuda}")
print(f"gpu {props.name} | {props.total_memory / 2**30:.1f} GiB | sm_{props.major}{props.minor}")
print("GPU smoke test: PASS")
