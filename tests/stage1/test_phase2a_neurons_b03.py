"""Sub-fase 2A (B03) tests: LIF and polynomial LNM neurons."""

from __future__ import annotations

import torch

from src.stage1.neurons import LIFNeuron, LNMNeuron


def test_lif_binary_spikes_and_reset_by_subtraction():
    lif = LIFNeuron(beta=0.5, v_th=1.0)
    # Single step with current=1.3 -> u=1.3 >= 1.0 -> spike=1, u_next=0.3
    s, u_next = lif.step(torch.tensor(1.3), torch.tensor(0.0))
    assert s.item() == 1.0
    assert torch.isclose(u_next, torch.tensor(0.3), atol=1e-6)

    cur_seq = torch.randn(6, 4, 8)
    spk, mem = lif(cur_seq)
    assert set(torch.unique(spk).tolist()).issubset({0.0, 1.0})
    assert spk.shape == cur_seq.shape and mem.shape == cur_seq.shape


def test_lnm_horner_equals_direct_polynomial():
    for deg in (1, 2, 3):
        coeffs = [0.1 * (i + 1) for i in range(deg + 1)]
        lnm = LNMNeuron(degree=deg, init_coeffs=coeffs, v_th=1.0)
        u = torch.linspace(-2.0, 2.0, 50)
        y_horner = lnm.eval_poly_horner(u)
        y_direct = lnm.eval_poly_direct(u)
        assert (y_horner - y_direct).abs().max().item() < 1e-5


def test_lnm_degree1_special_case_matches_lif_integration():
    beta = 0.875
    lif = LIFNeuron(beta=beta, v_th=10.0)   # No spikes -> pure integration
    lnm = LNMNeuron(degree=1, init_coeffs=[0.0, beta], v_th=10.0)
    cur_seq = torch.linspace(0.1, 0.5, 5).unsqueeze(-1)
    _, u_lif = lif(cur_seq)
    _, u_lnm = lnm(cur_seq)
    assert (u_lif - u_lnm).abs().max().item() < 1e-6


def test_lnm_surrogate_gradient_and_freeze_coefficients():
    lnm = LNMNeuron(degree=2, init_coeffs=[0.05, 0.8, -0.02], v_th=0.5)
    cur_seq = torch.randn(4, 2, 8, requires_grad=True)
    spk, _ = lnm(cur_seq)
    loss = spk.mean()
    loss.backward()
    assert cur_seq.grad is not None and torch.isfinite(cur_seq.grad).all()
    assert lnm.coeffs.grad is not None and torch.isfinite(lnm.coeffs.grad).all()

    lnm.freeze_coefficients()
    assert lnm.coeffs.requires_grad is False
    assert lnm.frozen is True
