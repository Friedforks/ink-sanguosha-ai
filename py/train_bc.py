from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import InkTransformerNet


def load_bc_dataset(data_dir: Path) -> tuple[dict, dict[str, np.ndarray]]:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    v = meta["vocab"]
    n = meta["samples"]

    data = {
        "global_feats": np.fromfile(data_dir / "global_feats.f32", dtype=np.float32).reshape(n, v["globalDim"]),
        "seat_ints": np.fromfile(data_dir / "seat_ints.i16", dtype=np.int16).reshape(n, v["maxSeats"], v["seatIntDim"]),
        "seat_floats": np.fromfile(data_dir / "seat_floats.f32", dtype=np.float32).reshape(n, v["maxSeats"], v["seatFloatDim"]),
        "hand_ints": np.fromfile(data_dir / "hand_ints.i16", dtype=np.int16).reshape(n, v["maxHand"], v["handIntDim"]),
        "event_ints": np.fromfile(data_dir / "event_ints.i16", dtype=np.int16).reshape(n, v["maxEvents"], v["eventIntDim"]),
        "opt_ints": np.fromfile(data_dir / "opt_ints.i16", dtype=np.int16).reshape(n, v["maxOptions"], v["optIntDim"]),
        "opt_floats": np.fromfile(data_dir / "opt_floats.f32", dtype=np.float32).reshape(n, v["maxOptions"], v["optFloatDim"]),
        "true_roles": np.fromfile(data_dir / "true_roles.i8", dtype=np.int8).reshape(n, v["maxSeats"]),
        "omni_seat_floats": np.fromfile(data_dir / "omni_seat_floats.f32", dtype=np.float32).reshape(n, v["maxSeats"], v["omniSeatFloatDim"]),
        "actions": np.fromfile(data_dir / "actions.i16", dtype=np.int16).reshape(n),
        "value_targets": np.fromfile(data_dir / "value_targets.f32", dtype=np.float32).reshape(n),
    }
    return meta, data


def compute_belief_loss_and_acc(
    role_logits: torch.Tensor, true_roles: torch.Tensor, seat_ints: torch.Tensor
) -> tuple[torch.Tensor, float, float]:
    """
    Supervise all existing seats (ignore_index=-1), and also report hidden-seat accuracy
    (seats where vis_role == 0, i.e., non-self, non-Lord, alive opponents!).
    """
    loss = F.cross_entropy(role_logits.reshape(-1, 4), true_roles.reshape(-1), ignore_index=-1)
    with torch.no_grad():
        preds = role_logits.argmax(dim=-1)
        valid = true_roles >= 0
        all_acc = float((preds[valid] == true_roles[valid]).float().mean().item()) if valid.any() else 0.0
        hidden = valid & (seat_ints[:, :, 2] == 0)
        hid_acc = float((preds[hidden] == true_roles[hidden]).float().mean().item()) if hidden.any() else 0.0
    return loss, all_acc, hid_acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("ink-sanguosha-ai/data/bc"))
    parser.add_argument("--out", type=Path, default=Path("ink-sanguosha-ai/checkpoints/bc_latest.pt"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, data = load_bc_dataset(args.data)
    n = meta["samples"]
    vocab = meta["vocab"]
    print(f"Loaded BC dataset: {n:,} samples from {meta['games']} games | device={device}")

    # 95% train / 5% val split
    split = int(n * 0.95)
    net = InkTransformerNet(vocab).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    def to_batch(indices: np.ndarray) -> dict[str, torch.Tensor]:
        return {
            "global_feats": torch.from_numpy(data["global_feats"][indices]).to(device, non_blocking=True),
            "seat_ints": torch.from_numpy(data["seat_ints"][indices]).long().to(device, non_blocking=True),
            "seat_floats": torch.from_numpy(data["seat_floats"][indices]).to(device, non_blocking=True),
            "hand_ints": torch.from_numpy(data["hand_ints"][indices]).long().to(device, non_blocking=True),
            "event_ints": torch.from_numpy(data["event_ints"][indices]).long().to(device, non_blocking=True),
            "opt_ints": torch.from_numpy(data["opt_ints"][indices]).long().to(device, non_blocking=True),
            "opt_floats": torch.from_numpy(data["opt_floats"][indices]).to(device, non_blocking=True),
            "true_roles": torch.from_numpy(data["true_roles"][indices]).long().to(device, non_blocking=True),
            "omni_seat_floats": torch.from_numpy(data["omni_seat_floats"][indices]).to(device, non_blocking=True),
            "actions": torch.from_numpy(data["actions"][indices]).long().to(device, non_blocking=True),
            "value_targets": torch.from_numpy(data["value_targets"][indices]).to(device, non_blocking=True),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        perm = rng.permutation(split)
        tr_act_loss = tr_bel_loss = tr_val_loss = tr_acc = 0.0
        steps = 0

        for start in range(0, split, args.batch_size):
            idx = perm[start : start + args.batch_size]
            if len(idx) < 32:
                continue
            b = to_batch(idx)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = net(
                    b["global_feats"], b["seat_ints"], b["seat_floats"],
                    b["hand_ints"], b["event_ints"], b["opt_ints"], b["opt_floats"],
                    b["omni_seat_floats"],
                )
                act_loss = F.cross_entropy(out["logits"], b["actions"])
                bel_loss, _, _ = compute_belief_loss_and_acc(out["role_logits"], b["true_roles"], b["seat_ints"])
                val_loss = F.mse_loss(out["value"], b["value_targets"])
                loss = act_loss + 0.5 * bel_loss + 0.5 * val_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_act_loss += float(act_loss.item())
            tr_bel_loss += float(bel_loss.item())
            tr_val_loss += float(val_loss.item())
            tr_acc += float((out["logits"].argmax(dim=-1) == b["actions"]).float().mean().item())
            steps += 1

        scheduler.step()

        # Validation
        net.eval()
        val_acc = val_hid_bel = val_act_loss = 0.0
        v_steps = 0
        with torch.no_grad():
            for start in range(split, n, args.batch_size):
                idx = np.arange(start, min(n, start + args.batch_size))
                b = to_batch(idx)
                out = net(
                    b["global_feats"], b["seat_ints"], b["seat_floats"],
                    b["hand_ints"], b["event_ints"], b["opt_ints"], b["opt_floats"],
                    b["omni_seat_floats"],
                )
                val_act_loss += float(F.cross_entropy(out["logits"], b["actions"]).item())
                val_acc += float((out["logits"].argmax(dim=-1) == b["actions"]).float().mean().item())
                _, _, hid_acc = compute_belief_loss_and_acc(out["role_logits"], b["true_roles"], b["seat_ints"])
                val_hid_bel += hid_acc
                v_steps += 1

        dt = time.perf_counter() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"train_act={tr_act_loss/steps:.3f} acc={tr_acc/steps*100:.1f}% bel={tr_bel_loss/steps:.3f} val_mse={tr_val_loss/steps:.3f} | "
            f"val_act={val_act_loss/max(1,v_steps):.3f} val_acc={val_acc/max(1,v_steps)*100:.1f}% hidden_role_acc={val_hid_bel/max(1,v_steps)*100:.1f}%",
            flush=True,
        )

    torch.save({"model": net.state_dict(), "vocab": vocab, "arch": net.arch, "stage": "bc"}, args.out)
    print(f"Saved BC checkpoint to {args.out}")


if __name__ == "__main__":
    main()
