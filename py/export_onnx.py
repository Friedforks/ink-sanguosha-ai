from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from model import ActorOnnxWrapper, InkTransformerNet


def export_checkpoint_to_onnx(
    ckpt_path: Path,
    onnx_out: Path,
    vocab_out: Path | None = None,
) -> dict:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = state["vocab"]
    arch = dict(state.get("arch", {"d_model": 256, "nhead": 8, "num_layers": 6, "ffn_mult": 4, "cand_attn": True, "critic_dim": 384}))
    net = InkTransformerNet(vocab, **arch)
    net.load_state_dict(state["model"])
    net.eval()

    wrapper = ActorOnnxWrapper(net).eval()
    B = 1
    pf_dim = int(vocab.get("pairFloatDim", 10))
    inputs = (
        torch.randn(B, vocab["globalDim"]),
        torch.zeros(B, vocab["maxSeats"], vocab["seatIntDim"], dtype=torch.long),
        torch.ones(B, vocab["maxSeats"], vocab["seatFloatDim"]),
        torch.zeros(B, vocab["maxHand"], vocab["handIntDim"], dtype=torch.long),
        torch.zeros(B, vocab["maxEvents"], vocab["eventIntDim"], dtype=torch.long),
        torch.zeros(B, vocab["maxOptions"], vocab["optIntDim"], dtype=torch.long),
        torch.ones(B, vocab["maxOptions"], vocab["optFloatDim"]),
        torch.zeros(B, vocab["maxSeats"], vocab["maxSeats"], pf_dim),
    )
    input_names = [
        "global_feats",
        "seat_ints",
        "seat_floats",
        "hand_ints",
        "event_ints",
        "opt_ints",
        "opt_floats",
        "pair_floats",
    ]
    output_names = ["logits", "role_probs", "v_pub"]
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        inputs,
        str(onnx_out),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes={name: {0: "batch"} for name in (input_names + output_names)},
        opset_version=17,
        dynamo=False,
    )
    vocab_path = vocab_out if vocab_out is not None else (onnx_out.parent / "vocab.json")
    vocab_path.write_text(json.dumps(vocab, indent=2), encoding="utf-8")

    with torch.no_grad():
        pt_l, pt_b, pt_v = wrapper(*inputs)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(onnx_out), sess_options=so, providers=["CPUExecutionProvider"])
    feed = {name: t.numpy() for name, t in zip(input_names, inputs)}

    def _softmax64(x: np.ndarray) -> np.ndarray:
        z = x.astype(np.float64)
        z = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    ort_l, ort_b, ort_v = sess.run(None, feed)
    pt_np = pt_l.numpy()
    diff = float(np.max(np.abs(pt_np - ort_l)))
    rel_diff = diff / max(1.0, float(np.max(np.abs(pt_np))))
    prob_diff = float(np.max(np.abs(_softmax64(pt_np) - _softmax64(ort_l))))
    v_diff = float(np.max(np.abs(pt_v.numpy() - ort_v)))
    assert rel_diff < 1e-4 and prob_diff < 1e-4 and v_diff < 1e-4, (
        f"ONNX mismatch: abs={diff:.3e} rel={rel_diff:.3e} prob={prob_diff:.3e} v_pub={v_diff:.3e}"
    )

    feed_b5 = {k: np.repeat(val, 5, axis=0) for k, val in feed.items()}
    ort_l5, _, _ = sess.run(None, feed_b5)
    diff5 = float(np.max(np.abs(ort_l5[0] - ort_l[0])))
    rel5 = diff5 / max(1.0, float(np.max(np.abs(ort_l[0]))))
    prob5 = float(np.max(np.abs(_softmax64(ort_l5[0]) - _softmax64(ort_l[0]))))
    assert ort_l5.shape[0] == 5 and rel5 < 1e-4 and prob5 < 1e-4, (
        f"Dynamic batch mismatch: abs={diff5:.3e} rel={rel5:.3e} prob={prob5:.3e}"
    )

    for _ in range(10):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(200):
        sess.run(None, feed)
    ms = (time.perf_counter() - t0) * 1000 / 200
    t1 = time.perf_counter()
    for _ in range(40):
        sess.run(None, feed_b5)
    ms5 = (time.perf_counter() - t1) * 1000 / 40
    size_mb = onnx_out.stat().st_size / 1024 / 1024
    msg = (
        f"Exported {onnx_out} ({size_mb:.2f} MB) | "
        f"max_diff={diff:.2e} rel={rel_diff:.2e} prob={prob_diff:.2e} v={v_diff:.2e} | "
        f"CPU b=1: {ms:.2f}ms | b=5(139-draft): {ms5:.2f}ms"
    )
    print(msg, flush=True)
    return {
        "onnx_mb": round(size_mb, 2),
        "max_diff": diff,
        "rel_diff": rel_diff,
        "prob_diff": prob_diff,
        "v_diff": v_diff,
        "cpu_b1_ms": round(ms, 2),
        "cpu_b5_ms": round(ms5, 2),
        "log": msg,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("ink-sanguosha-ai/checkpoints/ppo_best.pt"))
    parser.add_argument("--out", type=Path, default=Path("ink-sanguosha-ai/checkpoints/ink_policy.onnx"))
    parser.add_argument("--vocab-out", type=Path, default=None)
    args = parser.parse_args()
    export_checkpoint_to_onnx(args.ckpt, args.out, args.vocab_out)


if __name__ == "__main__":
    main()
