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
        "pair_floats": np.fromfile(data_dir / "pair_floats.f32", dtype=np.float32).reshape(
            n, v["maxSeats"], v["maxSeats"], v.get("pairFloatDim", 10)
        ),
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
    parser.add_argument("--init-backbone", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--belief-coef", type=float, default=0.5)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--ffn-mult", type=int, default=4)
    parser.add_argument("--critic-dim", type=int, default=384)
    parser.add_argument("--no-cand-attn", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, data = load_bc_dataset(args.data)
    n = meta["samples"]
    vocab = meta["vocab"]
    print(f"Loaded BC dataset: {n:,} samples from {meta['games']} games | device={device}")

    # 95% train / 5% val split
    split = int(n * 0.95)
    net = InkTransformerNet(
        vocab,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        ffn_mult=args.ffn_mult,
        cand_attn=not args.no_cand_attn,
        critic_dim=args.critic_dim,
    ).to(device)
    if args.init_backbone and args.init_backbone.exists():
        src = torch.load(args.init_backbone, map_location=device, weights_only=False)
        src_sd = src["model"]
        cur_sd = net.state_dict()
        loaded = 0
        for k, val in src_sd.items():
            if k in cur_sd and cur_sd[k].shape == val.shape and cur_sd[k].dtype == val.dtype:
                cur_sd[k] = val.to(device)
                loaded += 1
        net.load_state_dict(cur_sd)
        print(f"BC initialized {loaded} shape-matched backbone tensors from {args.init_backbone}", flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def to_batch(indices: np.ndarray) -> dict[str, torch.Tensor]:
        return {
            "global_feats": torch.from_numpy(data["global_feats"][indices]).to(device, non_blocking=True),
            "seat_ints": torch.from_numpy(data["seat_ints"][indices]).long().to(device, non_blocking=True),
            "seat_floats": torch.from_numpy(data["seat_floats"][indices]).to(device, non_blocking=True),
            "hand_ints": torch.from_numpy(data["hand_ints"][indices]).long().to(device, non_blocking=True),
            "event_ints": torch.from_numpy(data["event_ints"][indices]).long().to(device, non_blocking=True),
            "opt_ints": torch.from_numpy(data["opt_ints"][indices]).long().to(device, non_blocking=True),
            "opt_floats": torch.from_numpy(data["opt_floats"][indices]).to(device, non_blocking=True),
            "pair_floats": torch.from_numpy(data["pair_floats"][indices]).to(device, non_blocking=True),
            "true_roles": torch.from_numpy(data["true_roles"][indices]).long().to(device, non_blocking=True),
            "omni_seat_floats": torch.from_numpy(data["omni_seat_floats"][indices]).to(device, non_blocking=True),
            "actions": torch.from_numpy(data["actions"][indices]).long().to(device, non_blocking=True),
            "value_targets": torch.from_numpy(data["value_targets"][indices]).to(device, non_blocking=True),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    best_val_loss = float("inf")
    best_sd: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        perm = rng.permutation(split)
        tr_act_loss = tr_bel_loss = tr_val_loss = tr_acc = 0.0
        steps = 0

        for step_i, start in enumerate(range(0, split, args.batch_size)):
            idx = perm[start : start + args.batch_size]
            if len(idx) < 32:
                continue
            if epoch == 1 and step_i < 150:
                warm = float(step_i + 1) / 150.0
                for pg in optimizer.param_groups:
                    pg["lr"] = args.lr * warm
            b = to_batch(idx)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out = net(
                    b["global_feats"], b["seat_ints"], b["seat_floats"],
                    b["hand_ints"], b["event_ints"], b["opt_ints"], b["opt_floats"],
                    b["omni_seat_floats"], pair_floats=b["pair_floats"],
                )
                act_loss = F.cross_entropy(out["logits"], b["actions"])
                val_loss = (
                    F.mse_loss(out["value"], b["value_targets"])
                    + 0.5 * F.mse_loss(out["v_pub"], b["value_targets"])
                    + 0.5 * F.mse_loss(out["v_pub"], out["value"].detach())
                )
                valid_m = b["opt_floats"][:, :, 0] > 0.5
                z_loss = 1e-4 * out["logits"][valid_m].pow(2).mean() if valid_m.any() else torch.zeros((), device=device)
                if args.belief_coef > 0:
                    bel_loss, _, _ = compute_belief_loss_and_acc(out["role_logits"], b["true_roles"], b["seat_ints"])
                    loss = act_loss + args.belief_coef * bel_loss + 0.5 * val_loss + z_loss
                else:
                    bel_loss = torch.zeros((), device=device)
                    loss = act_loss + 0.5 * val_loss + z_loss

            if not torch.isfinite(loss):
                continue

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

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
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    out = net(
                        b["global_feats"], b["seat_ints"], b["seat_floats"],
                        b["hand_ints"], b["event_ints"], b["opt_ints"], b["opt_floats"],
                        b["omni_seat_floats"], pair_floats=b["pair_floats"],
                    )
                    v_ce = F.cross_entropy(out["logits"], b["actions"])
                if not torch.isfinite(v_ce):
                    continue
                val_act_loss += float(v_ce.item())
                val_acc += float((out["logits"].argmax(dim=-1) == b["actions"]).float().mean().item())
                _, _, hid_acc = compute_belief_loss_and_acc(out["role_logits"], b["true_roles"], b["seat_ints"])
                val_hid_bel += hid_acc
                v_steps += 1

        dt = time.perf_counter() - t0
        denom_tr = max(1, steps)
        denom_v = max(1, v_steps)
        mean_val = val_act_loss / denom_v
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"train_act={tr_act_loss/denom_tr:.3f} acc={tr_acc/denom_tr*100:.1f}% bel={tr_bel_loss/denom_tr:.3f} val_mse={tr_val_loss/denom_tr:.3f} | "
            f"val_act={mean_val:.3f} val_acc={val_acc/denom_v*100:.1f}% hidden_role_acc={val_hid_bel/denom_v*100:.1f}%",
            flush=True,
        )
        if v_steps > 0 and np.isfinite(mean_val) and mean_val < best_val_loss:
            best_val_loss = mean_val
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    save_sd = best_sd if best_sd is not None else net.state_dict()
    torch.save({"model": save_sd, "vocab": vocab, "arch": net.arch, "stage": "bc"}, args.out)
    print(f"Saved BC checkpoint to {args.out} (best_val_act={best_val_loss:.4f})")


if __name__ == "__main__":
    main()
