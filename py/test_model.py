from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from model import ActorOnnxWrapper, InkTransformerNet

ROOT = Path(__file__).resolve().parents[2]
AI_DIR = Path(__file__).resolve().parents[1]


def fetch_vocab() -> dict:
    loader_uri = (ROOT / "ink-sanguosha" / "node_modules" / "tsx" / "dist" / "loader.mjs").as_uri()
    vocab_uri = (AI_DIR / "ts" / "vocab.ts").as_uri()
    cmd = [
        "node",
        "--import",
        loader_uri,
        "-e",
        f"import {{VOCAB_SPEC}} from '{vocab_uri}'; console.log(JSON.stringify(VOCAB_SPEC));",
    ]
    out = subprocess.check_output(cmd, text=True, cwd=str(ROOT))
    return json.loads(out.strip())


def main() -> None:
    vocab = fetch_vocab()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing InkTransformerNet v4.1 (cand_attn=True) on {device} ...")

    net = InkTransformerNet(
        vocab, d_model=256, nhead=8, num_layers=6, ffn_mult=4, cand_attn=True, critic_dim=384
    ).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    actor_params = sum(
        p.numel() for n, p in net.named_parameters()
        if not n.startswith(("critic_seat_in.", "critic_layers.", "critic_head."))
    )
    print(f"Total parameters: {n_params:,} (Actor+Belief+Vpub: {actor_params:,}, Privileged Critic: {n_params - actor_params:,})")

    B = 8
    g_f = torch.randn(B, vocab["globalDim"], device=device)
    s_i = torch.zeros(B, vocab["maxSeats"], vocab["seatIntDim"], dtype=torch.long, device=device)
    s_f = torch.zeros(B, vocab["maxSeats"], vocab["seatFloatDim"], device=device)
    s_f[:, :5, 0] = 1.0
    h_i = torch.zeros(B, vocab["maxHand"], vocab["handIntDim"], dtype=torch.long, device=device)
    h_i[:, :4, 0] = 1
    e_i = torch.zeros(B, vocab["maxEvents"], vocab["eventIntDim"], dtype=torch.long, device=device)
    e_i[:, :6, 0] = 2
    o_i = torch.zeros(B, vocab["maxOptions"], vocab["optIntDim"], dtype=torch.long, device=device)
    o_i[:, :, 4] = vocab["maxSeats"]
    o_f = torch.zeros(B, vocab["maxOptions"], vocab["optFloatDim"], device=device)
    o_f[:, :5, 0] = 1.0
    p_f = torch.rand(B, vocab["maxSeats"], vocab["maxSeats"], vocab["pairFloatDim"], device=device)
    omni = torch.randn(B, vocab["maxSeats"], vocab["omniSeatFloatDim"], device=device)

    # Verify v_pub gradient isolation: ONLY v_pub loss -> zero grad on seat_layers & actor params
    net.zero_grad(set_to_none=True)
    out_vpub = net(g_f, s_i, s_f, h_i, e_i, o_i, o_f, omni, pair_floats=p_f)
    out_vpub["v_pub"].mean().backward()
    actor_leak = sum(
        float(p.grad.abs().max().item())
        for n, p in net.named_parameters()
        if n.startswith(("seat_layers.", "seat_proj.", "global_proj.")) and p.grad is not None
    )
    assert actor_leak == 0.0, f"v_pub gradient leaked into actor backbone: {actor_leak}"

    # Verify full forward & finite gradients
    net.zero_grad(set_to_none=True)
    out = net(g_f, s_i, s_f, h_i, e_i, o_i, o_f, omni, pair_floats=p_f)
    assert out["logits"].shape == (B, vocab["maxOptions"])
    assert out["role_logits"].shape == (B, vocab["maxSeats"], 4)
    assert out["v_pub"].shape == (B,)
    assert out["value"].shape == (B,)
    assert torch.all(out["logits"][:, 5:] < -1e8), "Invalid options must be masked!"

    loss = out["logits"][:, :5].mean() + out["role_logits"].mean() + out["value"].mean() + out["v_pub"].mean()
    loss.backward()
    grads = sum(1 for p in net.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grads == sum(1 for _ in net.parameters()), f"Expected all params finite grads, got {grads}/{sum(1 for _ in net.parameters())}"

    net.eval().cpu()
    wrapper = ActorOnnxWrapper(net).eval()
    inputs = (g_f.cpu(), s_i.cpu(), s_f.cpu(), h_i.cpu(), e_i.cpu(), o_i.cpu(), o_f.cpu(), p_f.cpu())
    with torch.no_grad():
        pt_logits, pt_belief, pt_vpub = wrapper(*inputs)

    input_names = ["global_feats", "seat_ints", "seat_floats", "hand_ints", "event_ints", "opt_ints", "opt_floats", "pair_floats"]
    output_names = ["logits", "role_probs", "v_pub"]
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "test_actor_v4_1.onnx"
        torch.onnx.export(
            wrapper,
            inputs,
            str(onnx_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes={name: {0: "batch"} for name in (input_names + output_names)},
            opset_version=17,
            dynamo=False,
        )
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        feed_b8 = {name: t.numpy() for name, t in zip(input_names, inputs)}
        ort_l, ort_b, ort_v = sess.run(None, feed_b8)
        max_diff_l = float(np.max(np.abs(pt_logits.numpy()[:, :5] - ort_l[:, :5])))
        max_diff_b = float(np.max(np.abs(pt_belief.numpy() - ort_b)))
        max_diff_v = float(np.max(np.abs(pt_vpub.numpy() - ort_v)))
        print(f"ONNX export OK! max_diff logits={max_diff_l:.2e}, belief={max_diff_b:.2e}, v_pub={max_diff_v:.2e}")
        assert max_diff_l < 1e-4 and max_diff_b < 1e-4 and max_diff_v < 1e-4

        feed_b1 = {k: v[:1] for k, v in feed_b8.items()}
        for _ in range(15):
            sess.run(None, feed_b1)
        t0 = time.perf_counter()
        for _ in range(250):
            sess.run(None, feed_b1)
        cpu_b1_ms = (time.perf_counter() - t0) * 1000 / 250
        print(f"ONNX CPU b=1 latency: {cpu_b1_ms:.2f}ms (target < 2.50ms)")
        assert cpu_b1_ms < 2.5, f"CPU b=1 latency {cpu_b1_ms:.2f}ms exceeded 2.5ms limit!"

    print("ALL MODEL TESTS PASSED!")


if __name__ == "__main__":
    main()
