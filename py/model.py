from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BiasedSelfAttentionBlock(nn.Module):
    """Pre-LN Transformer block supporting optional additive pairwise attention bias [B, H, L, L]."""

    def __init__(self, d_model: int, nhead: int, ffn_mult: int = 4):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        h_in = self.norm1(x)
        qkv = self.qkv(h_in).reshape(B, L, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # [B, H, L, Hd]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias.float()
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class InkTransformerNet(nn.Module):
    """
    Ink Sanguosha v4.1 Architecture:
      - No Actor Oracle crutch: pure public/legal reasoning from epoch 1
      - Deep 6-layer Pairwise-Biased Seat Transformer (d=256, ffn_mult=4, ~6M Actor params)
      - Gradient-isolated Public Value Head V_pub (uses detached backbone representations)
      - Independent 2-layer Transformer + Wide MLP (d=384) Privileged CTDE Critic V_omni (stripped at ONNX)
      - Structured Hero Mechanism Attrs + Event Chronology GRU + Enhanced Candidate Cross-Attention
    """

    def __init__(
        self,
        vocab: dict,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        ffn_mult: int = 4,
        cand_attn: bool = True,
        critic_dim: int = 384,
    ):
        super().__init__()
        self.vocab = vocab
        self.cand_attn_enabled = cand_attn
        self.arch = {
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "ffn_mult": ffn_mult,
            "cand_attn": cand_attn,
            "critic_dim": critic_dim,
        }
        self.d_model = d_model
        self.nhead = nhead
        self.critic_dim = critic_dim
        self.max_seats = int(vocab["maxSeats"])
        self.max_hand = int(vocab["maxHand"])
        self.max_events = int(vocab["maxEvents"])
        self.max_options = int(vocab["maxOptions"])
        self.pair_dim = int(vocab.get("pairFloatDim", 0))
        self.hero_attr_dim = int(vocab.get("heroAttrDim", 20))
        self.global_dim = int(vocab["globalDim"])

        # Structured hero mechanism attributes buffer
        raw_attr = vocab.get("heroAttrTable")
        num_hero_rows = int(vocab["numHeroes"]) + 2
        attr_buf = torch.zeros(num_hero_rows, self.hero_attr_dim, dtype=torch.float32)
        if raw_attr:
            src = torch.tensor(raw_attr, dtype=torch.float32)
            rows = min(len(raw_attr), num_hero_rows)
            cols = min(src.shape[1] if src.ndim == 2 else 0, self.hero_attr_dim)
            if rows > 0 and cols > 0:
                attr_buf[:rows, :cols] = src[:rows, :cols]
        self.register_buffer("hero_attr_table", attr_buf)

        # Shared semantic embeddings
        self.hero_emb = nn.Embedding(num_hero_rows, 48, padding_idx=0)
        self.hero_attr_proj = nn.Linear(self.hero_attr_dim, 48)
        self.card_emb = nn.Embedding(vocab["numCards"] + 2, 32, padding_idx=0)
        self.symbol_emb = nn.Embedding(vocab["numSymbols"] + 2, 32, padding_idx=0)
        self.faction_emb = nn.Embedding(vocab["numFactions"] + 1, 12, padding_idx=0)
        self.vis_role_emb = nn.Embedding(6, 16, padding_idx=0)
        self.suit_emb = nn.Embedding(vocab["numSuits"] + 1, 8, padding_idx=0)
        self.card_type_emb = nn.Embedding(vocab["numCardTypes"] + 1, 12, padding_idx=0)
        self.ev_type_emb = nn.Embedding(vocab["numEventTypes"] + 1, 16, padding_idx=0)
        self.ev_stage_emb = nn.Embedding(vocab["numEventStages"] + 1, 12, padding_idx=0)
        self.prefix_emb = nn.Embedding(vocab["numPrefixes"] + 2, 24)
        self.prompt_emb = nn.Embedding(vocab["numPrompts"] + 2, 24)
        self.rel_seat_emb = nn.Embedding(self.max_seats + 1, 16)

        # 1. Event history encoder (GRU + per-seat action aggregation)
        ev_in_dim = 16 + 16 + 16 + 32 + 12 + 1
        self.ev_proj = nn.Linear(ev_in_dim, 96)
        self.ev_gru = nn.GRU(96, 128, num_layers=1, batch_first=True)
        self.ev_to_seat = nn.Linear(128, 48)
        self.ev_global_proj = nn.Linear(128, d_model)

        # 2. Hand encoder (set attention pooling)
        hand_in_dim = 32 + 12 + 8 + 1
        self.hand_mlp = nn.Sequential(
            nn.Linear(hand_in_dim, 96),
            nn.GELU(),
            nn.Linear(96, d_model),
        )
        self.hand_attn_score = nn.Linear(d_model, 1)

        # 3. Seat token projection (+ actor pairwise summary)
        self.has_deputy = int(vocab.get("seatIntDim", 9)) >= 10
        hero_dim = 96 if self.has_deputy else 48
        pair_seat_dim = 32 if self.pair_dim > 0 else 0
        if self.pair_dim > 0:
            self.pair_seat_proj = nn.Sequential(
                nn.Linear(self.pair_dim * 2, 32),
                nn.GELU(),
            )
            self.pair_attn_bias = nn.Linear(self.pair_dim, nhead)
        seat_in_dim = hero_dim + 12 + 16 + 6 * 32 + int(vocab["seatFloatDim"]) + 16 + 48 + 48 + pair_seat_dim
        self.seat_proj = nn.Sequential(
            nn.Linear(seat_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Global token projection
        self.global_proj = nn.Sequential(
            nn.Linear(self.global_dim + d_model + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 4. Deep Pairwise-Biased Seat Transformer Encoder over [GLOBAL, SEAT_0..SEAT_7]
        self.seat_layers = nn.ModuleList(
            [BiasedSelfAttentionBlock(d_model=d_model, nhead=nhead, ffn_mult=ffn_mult) for _ in range(num_layers)]
        )

        # 5. Auxiliary Role-Belief Head (predicts P(主/忠/反/内) or P(魏/蜀/吴/群) per seat)
        self.belief_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
        )

        # 6. Gradient-isolated Public Legal Value Head V_pub (fed strictly detached backbone features)
        self.pub_value_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # 7. Enhanced Candidate-Conditioned Action Scorer
        self.has_prompt_skill = int(vocab.get("optIntDim", 7)) >= 8
        cand_ctx_mult = 4 if cand_attn else 3
        prompt_skill_dim = 32 if self.has_prompt_skill else 0
        cand_pair_dim = self.pair_dim * 2 if self.pair_dim > 0 else 0
        cand_in_dim = (
            24
            + 32
            + 8
            + 1
            + 32
            + 24
            + prompt_skill_dim
            + int(vocab["optFloatDim"])
            + d_model * cand_ctx_mult
            + 4
            + cand_pair_dim
        )
        if cand_attn:
            self.cand_in_proj = nn.Sequential(
                nn.Linear(cand_in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.cand_attn = BiasedSelfAttentionBlock(d_model=d_model, nhead=nhead, ffn_mult=2)
            self.cand_out = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )
        else:
            self.cand_scorer = nn.Sequential(
                nn.Linear(cand_in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )

        # 8. Large Independent Asymmetric Privileged CTDE Critic (stripped at ONNX export -> 0ms inference cost)
        omni_dim = int(vocab["omniSeatFloatDim"])
        self.critic_seat_in = nn.Sequential(
            nn.Linear(d_model + omni_dim + self.global_dim, critic_dim),
            nn.LayerNorm(critic_dim),
            nn.GELU(),
        )
        self.critic_layers = nn.ModuleList(
            [BiasedSelfAttentionBlock(d_model=critic_dim, nhead=8, ffn_mult=2) for _ in range(2)]
        )
        self.critic_head = nn.Sequential(
            nn.Linear(critic_dim * 3, critic_dim),
            nn.LayerNorm(critic_dim),
            nn.GELU(),
            nn.Linear(critic_dim, 1),
        )

    def _encode_hero(self, hero_ids: torch.Tensor) -> torch.Tensor:
        h_idx = hero_ids.clamp(0, self.vocab["numHeroes"] + 1)
        return self.hero_emb(h_idx) + F.gelu(self.hero_attr_proj(self.hero_attr_table[h_idx]))

    def encode_actor(
        self,
        global_feats: torch.Tensor,
        seat_ints: torch.Tensor,
        seat_floats: torch.Tensor,
        hand_ints: torch.Tensor,
        event_ints: torch.Tensor,
        opt_ints: torch.Tensor,
        opt_floats: torch.Tensor,
        pair_floats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = global_feats.shape[0]
        device = global_feats.device

        # --- Events ---
        ev_type = event_ints[:, :, 0].clamp(0, self.vocab["numEventTypes"])
        ev_from = event_ints[:, :, 1].clamp(0, self.max_seats)
        ev_to = event_ints[:, :, 2].clamp(0, self.max_seats)
        ev_sym = event_ints[:, :, 3].clamp(0, self.vocab["numSymbols"])
        ev_stage = event_ints[:, :, 4].clamp(0, self.vocab["numEventStages"])
        ev_amt = (event_ints[:, :, 5].float() / 5.0).unsqueeze(-1)

        ev_x = torch.cat(
            [
                self.ev_type_emb(ev_type),
                self.rel_seat_emb(ev_from),
                self.rel_seat_emb(ev_to),
                self.symbol_emb(ev_sym),
                self.ev_stage_emb(ev_stage),
                ev_amt,
            ],
            dim=-1,
        )
        if not torch.onnx.is_in_onnx_export():
            self.ev_gru.flatten_parameters()
        ev_seq, ev_last = self.ev_gru(F.gelu(self.ev_proj(ev_x)))
        ev_global = self.ev_global_proj(ev_last.squeeze(0))

        ev_valid = (ev_type > 0).float().unsqueeze(-1)
        ev_feat = self.ev_to_seat(ev_seq) * ev_valid
        seat_ids = torch.arange(self.max_seats, device=device)
        from_mask = (ev_from.unsqueeze(-1) == seat_ids).float()
        to_mask = (ev_to.unsqueeze(-1) == seat_ids).float()
        from_denom = from_mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        to_denom = to_mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        from_hist = torch.bmm(from_mask.transpose(1, 2), ev_feat) / from_denom
        to_hist = torch.bmm(to_mask.transpose(1, 2), ev_feat) / to_denom

        # --- Own Hand ---
        h_card = hand_ints[:, :, 0].clamp(0, self.vocab["numCards"])
        h_type = hand_ints[:, :, 1].clamp(0, self.vocab["numCardTypes"])
        h_suit = hand_ints[:, :, 2].clamp(0, self.vocab["numSuits"])
        h_rank = (hand_ints[:, :, 3].float() / 13.0).unsqueeze(-1)
        h_x = torch.cat(
            [self.card_emb(h_card), self.card_type_emb(h_type), self.suit_emb(h_suit), h_rank],
            dim=-1,
        )
        h_tok = self.hand_mlp(h_x)
        h_mask = h_card > 0
        h_scores = self.hand_attn_score(h_tok).squeeze(-1).float().masked_fill(~h_mask, -1e4)
        h_weights = torch.softmax(h_scores, dim=-1) * h_mask.float()
        hand_ctx = torch.bmm(h_weights.to(h_tok.dtype).unsqueeze(1), h_tok).squeeze(1)

        # --- Seat Tokens (+ Hero Mechanism Attrs + Pairwise Matrix) ---
        rel_idx = seat_ids.unsqueeze(0).expand(B, self.max_seats)
        seat_parts = [self._encode_hero(seat_ints[:, :, 0])]
        if self.has_deputy:
            seat_parts.append(self._encode_hero(seat_ints[:, :, 9]))
        seat_parts.extend(
            [
                self.faction_emb(seat_ints[:, :, 1].clamp(0, self.vocab["numFactions"])),
                self.vis_role_emb(seat_ints[:, :, 2].clamp(0, 5)),
                self.card_emb(seat_ints[:, :, 3].clamp(0, self.vocab["numCards"])),
                self.card_emb(seat_ints[:, :, 4].clamp(0, self.vocab["numCards"])),
                self.card_emb(seat_ints[:, :, 5].clamp(0, self.vocab["numCards"])),
                self.card_emb(seat_ints[:, :, 6].clamp(0, self.vocab["numCards"])),
                self.card_emb(seat_ints[:, :, 7].clamp(0, self.vocab["numCards"])),
                self.card_emb(seat_ints[:, :, 8].clamp(0, self.vocab["numCards"])),
                seat_floats,
                self.rel_seat_emb(rel_idx),
                from_hist,
                to_hist,
            ]
        )

        attn_bias: torch.Tensor | None = None
        if self.pair_dim > 0:
            if pair_floats is None:
                pair_floats = torch.zeros(
                    (B, self.max_seats, self.max_seats, self.pair_dim),
                    device=device,
                    dtype=seat_floats.dtype,
                )
            p_from_me = pair_floats[:, 0, :, :]
            p_to_me = pair_floats[:, :, 0, :]
            seat_parts.append(self.pair_seat_proj(torch.cat([p_from_me, p_to_me], dim=-1)))
            pb = self.pair_attn_bias(pair_floats).permute(0, 3, 1, 2)  # [B, H, 8, 8]
            attn_bias = torch.zeros((B, self.nhead, 1 + self.max_seats, 1 + self.max_seats), device=device, dtype=pb.dtype)
            attn_bias[:, :, 1:, 1:] = pb

        s_x = torch.cat(seat_parts, dim=-1)
        seat_tok = self.seat_proj(s_x)
        global_tok = self.global_proj(torch.cat([global_feats, hand_ctx, ev_global], dim=-1)).unsqueeze(1)
        tokens = torch.cat([global_tok, seat_tok], dim=1)  # [B, 9, D]
        seat_exists = seat_floats[:, :, 0] > 0.5
        pad_mask = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=device), ~seat_exists],
            dim=1,
        )
        for layer in self.seat_layers:
            tokens = layer(tokens, key_padding_mask=pad_mask, attn_bias=attn_bias)

        global_h = tokens[:, 0, :]
        seat_h = tokens[:, 1:, :]
        self_h = seat_h[:, 0, :]

        # --- Auxiliary Role-Belief Head ---
        role_logits = self.belief_head(seat_h)
        role_probs = torch.softmax(role_logits, dim=-1)

        # --- Gradient-isolated Public Value Head V_pub (no gradient into Actor backbone) ---
        seat_mask_f = seat_exists.float().unsqueeze(-1)
        seat_mean_det = (seat_h.detach() * seat_mask_f).sum(dim=1) / seat_mask_f.sum(dim=1).clamp_min(1.0)
        v_pub = self.pub_value_head(
            torch.cat([global_h.detach(), self_h.detach(), seat_mean_det], dim=-1)
        ).squeeze(-1)

        # --- Candidate Cross-Attention Action Scorer ---
        zero_seat = torch.zeros((B, 1, self.d_model), device=device, dtype=seat_h.dtype)
        zero_belief = torch.zeros((B, 1, 4), device=device, dtype=role_probs.dtype)
        seat_h_ext = torch.cat([seat_h, zero_seat], dim=1)
        role_p_ext = torch.cat([role_probs, zero_belief], dim=1)

        t_idx = opt_ints[:, :, 4].clamp(0, self.max_seats)
        t_seat_h = torch.gather(seat_h_ext, 1, t_idx.unsqueeze(-1).expand(-1, -1, self.d_model))
        t_belief = torch.gather(role_p_ext, 1, t_idx.unsqueeze(-1).expand(-1, -1, 4))

        opt_parts = [
            self.prefix_emb(opt_ints[:, :, 0].clamp(0, self.vocab["numPrefixes"])),
            self.card_emb(opt_ints[:, :, 1].clamp(0, self.vocab["numCards"])),
            self.suit_emb(opt_ints[:, :, 2].clamp(0, self.vocab["numSuits"])),
            (opt_ints[:, :, 3].float() / 13.0).unsqueeze(-1),
            self.symbol_emb(opt_ints[:, :, 5].clamp(0, self.vocab["numSymbols"])),
            self.prompt_emb(opt_ints[:, :, 6].clamp(0, self.vocab["numPrompts"])),
            opt_floats,
            global_h.unsqueeze(1).expand(-1, self.max_options, -1),
            self_h.unsqueeze(1).expand(-1, self.max_options, -1),
        ]
        if self.has_prompt_skill:
            opt_parts.append(self.symbol_emb(opt_ints[:, :, 7].clamp(0, self.vocab["numSymbols"])))
        if self.cand_attn_enabled:
            opt_parts.append(hand_ctx.unsqueeze(1).expand(-1, self.max_options, -1))
        opt_parts.extend([t_seat_h, t_belief])
        if self.pair_dim > 0 and pair_floats is not None:
            zero_p = torch.zeros((B, 1, self.pair_dim), device=device, dtype=pair_floats.dtype)
            pf_out_ext = torch.cat([pair_floats[:, 0, :, :], zero_p], dim=1)
            pf_in_ext = torch.cat([pair_floats[:, :, 0, :], zero_p], dim=1)
            t_pair_out = torch.gather(pf_out_ext, 1, t_idx.unsqueeze(-1).expand(-1, -1, self.pair_dim))
            t_pair_in = torch.gather(pf_in_ext, 1, t_idx.unsqueeze(-1).expand(-1, -1, self.pair_dim))
            opt_parts.extend([t_pair_out, t_pair_in])
        opt_x = torch.cat(opt_parts, dim=-1)

        opt_valid = opt_floats[:, :, 0] > 0.5
        if self.cand_attn_enabled:
            cand_tok = self.cand_in_proj(opt_x) * opt_valid.unsqueeze(-1).to(opt_x.dtype)
            attn_valid = torch.cat(
                [torch.ones((B, 1), dtype=torch.bool, device=device), opt_valid[:, 1:]],
                dim=1,
            )
            cand_h = self.cand_attn(cand_tok, key_padding_mask=~attn_valid)
            raw_logits = self.cand_out(cand_h).squeeze(-1).float()
        else:
            raw_logits = self.cand_scorer(opt_x).squeeze(-1).float()
        logits = raw_logits.masked_fill(~opt_valid, -1e9)

        return logits, role_logits, v_pub, global_h, seat_h

    def forward_critic(
        self,
        global_feats: torch.Tensor,
        seat_h: torch.Tensor,
        seat_floats: torch.Tensor,
        omni_seat_floats: torch.Tensor,
    ) -> torch.Tensor:
        seat_exists = seat_floats[:, :, 0] > 0.5  # [B, 8]
        g_exp = global_feats.unsqueeze(1).expand(-1, self.max_seats, -1)
        c_in = torch.cat([seat_h.detach(), omni_seat_floats, g_exp], dim=-1)
        c_tok = self.critic_seat_in(c_in)
        pad_mask = ~seat_exists
        for layer in self.critic_layers:
            c_tok = layer(c_tok, key_padding_mask=pad_mask)
        mask_f = seat_exists.float().unsqueeze(-1)
        c_masked = c_tok * mask_f
        c_mean = c_masked.sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        c_max = c_tok.masked_fill(pad_mask.unsqueeze(-1), -1e4).max(dim=1).values
        c_self = c_tok[:, 0, :]
        return self.critic_head(torch.cat([c_self, c_mean, c_max], dim=-1)).squeeze(-1)

    def forward(
        self,
        global_feats: torch.Tensor,
        seat_ints: torch.Tensor,
        seat_floats: torch.Tensor,
        hand_ints: torch.Tensor,
        event_ints: torch.Tensor,
        opt_ints: torch.Tensor,
        opt_floats: torch.Tensor,
        omni_seat_floats: torch.Tensor | None = None,
        pair_floats: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits, role_logits, v_pub, _, seat_h = self.encode_actor(
            global_feats,
            seat_ints,
            seat_floats,
            hand_ints,
            event_ints,
            opt_ints,
            opt_floats,
            pair_floats=pair_floats,
        )
        out = {"logits": logits, "role_logits": role_logits, "v_pub": v_pub}
        if omni_seat_floats is not None:
            out["value"] = self.forward_critic(global_feats, seat_h, seat_floats, omni_seat_floats)
        return out


class ActorOnnxWrapper(nn.Module):
    """Strips privileged CTDE Critic; exports pure-legal (logits, role_probs, v_pub)."""

    def __init__(self, net: InkTransformerNet):
        super().__init__()
        self.net = net

    def forward(
        self,
        global_feats: torch.Tensor,
        seat_ints: torch.Tensor,
        seat_floats: torch.Tensor,
        hand_ints: torch.Tensor,
        event_ints: torch.Tensor,
        opt_ints: torch.Tensor,
        opt_floats: torch.Tensor,
        pair_floats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, role_logits, v_pub, _, _ = self.net.encode_actor(
            global_feats,
            seat_ints,
            seat_floats,
            hand_ints,
            event_ints,
            opt_ints,
            opt_floats,
            pair_floats=pair_floats,
        )
        return logits, torch.softmax(role_logits, dim=-1), v_pub
