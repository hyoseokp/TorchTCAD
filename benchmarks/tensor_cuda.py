"""Separate optional PyTorch CUDA interoperability check."""

import json
import pathlib

import torch

import torchtcad as package
from torchtcad.torch import NanosheetLayer

assert torch.cuda.is_available()
print(torch.__version__, torch.cuda.get_device_name(), flush=True)
model = NanosheetLayer(gate_V=[0.0, 0.35, 0.7], learned=True, closure="balanced")
x = torch.tensor(
    [[20.0, 6.0, 0.0, -0.08], [22.5, 5.0, -0.1, -0.07]],
    dtype=torch.float64,
    device="cuda",
    requires_grad=True,
)
response = model(x)


def fun(y):
    return (
        torch.log(y[:, -1, 0])
        - 0.08 * torch.log(y[:, 0, 0])
        - 0.08 * 1.0e18 * (y[:, -1, 1] - y[:, 0, 1])
    ).sum()


score = fun(response)
score.backward()
torch.cuda.synchronize()
v = torch.tensor([[0.3, -0.2, -0.08, 0.012], [0.2, 0.1, -0.13, -0.004]], dtype=x.dtype, device="cuda")
h = 1.0e-4
with torch.no_grad():
    fd = (fun(model(x + v * h)) - fun(model(x - v * h))) / (2 * h)
    slope = (v * x.grad).sum()
    torch.testing.assert_close(fd, slope, rtol=1e-4, atol=3e-7)
rec = dict(
    torch=torch.__version__,
    device=torch.cuda.get_device_name(),
    version=package.__version__,
    tensor=str(x.device),
    x=x.detach().tolist(),
    observable="drain current (A), gate charge (C)",
    operators="balanced",
    outputs=response.detach().tolist(),
    gradients=x.grad.tolist(),
    fd_step=h,
    direction=v.tolist(),
    finite_difference=fd.item(),
    backward=slope.item(),
    relative_error=abs((slope / fd).item() - 1.0),
)
pathlib.Path("validation").mkdir(exist_ok=True)
pathlib.Path("validation/tensor_cuda.json").write_text(json.dumps(rec, indent=2))
print(rec["relative_error"], flush=True)
