from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from model import ActorOnnxWrapper, InkTransformerNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("ink-sanguosha-ai/checkpoints/ppo_best.pt"))
    parser.add_argument("--out", type=Path, default=Path("ink-sanguosha-ai/checkpoints/ink_policy.onnx"))
    parser.add_argument("--vocab-out", type=Path, default=None)
    args = parser.parse_args()

    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vocab = state["vocab"]
    arch = state.get("arch", {"d_model": 192, "nhead": 6, "num_layers": 3})
    net = InkTransformerNet(vocab, **arch)
    net.load_state_dict(state["model"])
    net.eval()

    wrapper = ActorOnnxWrapper(net).eval()
    B = 1
    inputs = (
        torch.randn(B, vocab["globalDim"]),
        torch.zeros(B, vocab["maxSeats"], vocab["seatIntDim"], dtype=torch.long),
        torch.ones(B, vocab["maxSeats"], vocab["seatFloatDim"]),
        torch.zeros(B, vocab["maxHand"], vocab["handIntDim"], dtype=torch.long),
        torch.zeros(B, vocab["maxEvents"], vocab["eventIntDim"], dtype=torch.long),
        torch.zeros(B, vocab["maxOptions"], vocab["optIntDim"], dtype=torch.long),
        torch.ones(B, vocab["maxOptions"], vocab["optFloatDim"]),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        inputs,
        str(args.out),
        input_names=["global_feats", "seat_ints", "seat_floats", "hand_ints", "event_ints", "opt_ints", "opt_floats"],
        output_names=["logits", "role_probs"],
        dynamic_axes={
            name: {0: "batch"}
            for name in [
                "global_feats", "seat_ints", "seat_floats", "hand_ints",
                "event_ints", "opt_ints", "opt_floats", "logits", "role_probs",
            ]
        },
        opset_version=17,
        dynamo=False,
    )
    vocab_path = args.vocab_out if args.vocab_out is not None else (args.out.parent / "vocab.json")
    vocab_path.write_text(json.dumps(vocab, indent=2), encoding="utf-8")

    # Verify numerical parity (batch=1 AND dynamic batch=5) & measure optimized CPU latency
    with torch.no_grad():
        pt_l, pt_b = wrapper(*inputs)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(args.out), sess_options=so, providers=["CPUExecutionProvider"])
    feed = {
        "global_feats": inputs[0].numpy(),
        "seat_ints": inputs[1].numpy(),
        "seat_floats": inputs[2].numpy(),
        "hand_ints": inputs[3].numpy(),
        "event_ints": inputs[4].numpy(),
        "opt_ints": inputs[5].numpy(),
        "opt_floats": inputs[6].numpy(),
    }
    ort_l, ort_b = sess.run(None, feed)
    diff = float(np.max(np.abs(pt_l.numpy() - ort_l)))
    assert diff < 1e-4, f"ONNX mismatch: {diff}"

    # Verify dynamic batch=5 (used for single-call 139-hero free-draft scoring)
    feed_b5 = {k: np.repeat(val, 5, axis=0) for k, val in feed.items()}
    ort_l5, _ = sess.run(None, feed_b5)
    assert ort_l5.shape[0] == 5 and float(np.max(np.abs(ort_l5[0] - ort_l[0]))) < 1e-4

    # Benchmark 200 single-decision inferences on CPU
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
    print(
        f"Exported {args.out} ({args.out.stat().st_size / 1024 / 1024:.2f} MB) | "
        f"max_diff={diff:.2e} | CPU b=1: {ms:.2f}ms | b=5(139-draft): {ms5:.2f}ms"
    )


if __name__ == "__main__":
    main()
