import pytest

torch = pytest.importorskip("torch")
from torchtcad import example  # noqa: E402
from torchtcad.torch import DeviceLayer, NanosheetLayer  # noqa: E402


def resistor(factor):
    d = example("resistor", dim=1)
    d.model.update(mu_n_scale=factor)
    return d


def test_batch_vjp_without_graph_leaks():
    layer = DeviceLayer(resistor, {"factor": 2.0e-5}, [{"drain": 0.1}, {"drain": 0.12}])
    x = torch.tensor([[1.0], [1.1]], requires_grad=True, dtype=torch.float64)
    r = layer(x)
    assert r.shape == (2, 2, 1)
    loss = (r * 1.0e6).sum()
    loss.backward()
    assert x.grad.shape == x.shape
    assert torch.isfinite(x.grad).all() and x.grad.min() > 0.0
    assert torch.autograd.gradcheck(lambda z: 1.0e6 * layer(z), x, eps=2.0e-5, rtol=1.0e-5)
    with torch.no_grad():
        assert layer(x).grad_fn is None
    with pytest.raises(TypeError):
        layer(x.float())


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_implicit_adjoint_with_learned_geometry(backend):
    x = torch.tensor([20.0, 6.0, 0.0, -0.08], dtype=torch.float64, requires_grad=True)
    layer = NanosheetLayer(gate_V=(0.2, 0.7), learned=True, closure="balanced", backend=backend)

    def loss(v):
        y = layer(v)
        return torch.log(y[:, 0]).sum() + 1.0e17 * y[:, 1].sum()

    (grad,) = torch.autograd.grad(loss(x), x)
    direction = torch.tensor([0.3, -0.4, 0.2, 0.01], dtype=x.dtype)
    h = 1.0e-4
    with torch.no_grad():
        estimate = (loss(x + h * direction) - loss(x - h * direction)) / (2 * h)
    assert (grad @ direction).item() == pytest.approx(estimate.item(), rel=8.0e-5, abs=2.0e-6)
    assert tuple(layer.variables) == ("length_nm", "height_nm", "underlap_nm", "workfunction_V")


def test_wire_quantum_device_layer():
    def template(diameter):
        d = example("wire", diameter_nm=diameter, resolution=0.4)
        d.model["quantum"].update(method="bqp", alpha_n=0.3, gamma_n=0.65, gamma_p=0.0)
        return d

    model = DeviceLayer(
        template,
        {"diameter": 1e-4},
        [dict(drain=0.3, gate=0.4)],
        outputs=(("current", "drain"), ("charge", "gate")),
    )
    value = torch.tensor([6.0], dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([1.0e6, 1.0e18], dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x: weights * model(x), value, eps=1.0e-4, rtol=3.0e-5, atol=1.0e-7
    )
