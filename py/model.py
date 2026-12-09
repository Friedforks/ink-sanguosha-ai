from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InkTransformerNet(nn.Module):
    """
    Seat-Aware Transformer + Event Chronology GRU + Role-Belief Auxiliary Head
    + Candidate Cross-Attention Action Scorer (v3) + Asymmetric Centralized Critic (CTDE).
    """

    def __init__(
        self,
        vocab: dict,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        cand_attn: bool = True,
    ):
        super().__init__()
        self.vocab = vocab
        self.cand_attn_enabled = cand_attn
        self.arch = {
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "cand_attn": cand_attn,
        }
        self.d_model = d_model
        self.max_seats = int(vocab["maxSeats"])
        self.max_hand = int(vocab["maxHand"])
        self.max_events = int(vocab["maxEvents"])
        self.max_options = int(vocab["maxOptions"])

        # Shared semantic embeddings
        self.hero_emb = nn.Embedding(vocab["numHeroes"] + 2, 48, padding_idx=0)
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
        ev_in_dim = 16 + 16 + 16 + 32 + 12 + 1  # type, from, to, symbol, stage, amount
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

        # 3. Seat token projection
        # hero(48) [+ deputy_hero(48) for kingdoms] + faction(12) + vis_role(16) + 4*equip(128) + 2*judge(64)
        # + seat_floats + rel_seat_emb(16) + from_hist(48) + to_hist(48)
        self.has_deputy = int(vocab.get("seatIntDim", 9)) >= 10
        hero_dim = 96 if self.has_deputy else 48
        seat_in_dim = hero_dim + 12 + 16 + 6 * 32 + int(vocab["seatFloatDim"]) + 16 + 48 + 48
        self.seat_proj = nn.Sequential(
            nn.Linear(seat_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Global token projection
        self.global_proj = nn.Sequential(
            nn.Linear(int(vocab["globalDim"]) + d_model + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 4. Seat-Aware Transformer Encoder over [GLOBAL, SEAT_0..SEAT_7]
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.seat_transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # 5. Auxiliary Role-Belief Head (predicts P(主/忠/反/内) per relative seat)
        self.belief_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
        )

        # 6. Candidate-Conditioned Action Scorer
        # v3 adds hand_ctx (+d_model) + Masked Transformer Cross-Attention across legal options.
        cand_ctx_mult = 4 if cand_attn else 3
        cand_in_dim = 24 + 32 + 8 + 1 + 32 + 24 + int(vocab["optFloatDim"]) + d_model * cand_ctx_mult + 4
        if cand_attn:
            self.cand_in_proj = nn.Sequential(
                nn.Linear(cand_in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.cand_attn = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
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

        # 7. Asymmetric Centralized Critic (training only; receives privileged omni_seat_floats)
        omni_dim = int(vocab["omniSeatFloatDim"])
        self.critic_seat_mlp = nn.Sequential(
            nn.Linear(d_model + omni_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def encode_actor(
        self,
        global_feats: torch.Tensor,   # [B, 28]
        seat_ints: torch.Tensor,      # [B, 8, 9]
        seat_floats: torch.Tensor,    # [B, 8, 16]
        hand_ints: torch.Tensor,      # [B, 16, 4]
        event_ints: torch.Tensor,     # [B, 48, 6]
        opt_ints: torch.Tensor,       # [B, 32, 7]
        opt_floats: torch.Tensor,     # [B, 32, 4]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        ev_global = self.ev_global_proj(ev_last.squeeze(0))  # [B, d_model]

        # Aggregate event embeddings onto each relative seat (who acted & who was targeted)
        ev_valid = (ev_type > 0).float().unsqueeze(-1)  # [B, 48, 1]
        ev_feat = self.ev_to_seat(ev_seq) * ev_valid    # [B, 48, 48]
        seat_ids = torch.arange(self.max_seats, device=device)  # [8]
        from_mask = (ev_from.unsqueeze(-1) == seat_ids).float()  # [B, 48, 8]
        to_mask = (ev_to.unsqueeze(-1) == seat_ids).float()      # [B, 48, 8]
        from_denom = from_mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1)  # [B, 8, 1]
        to_denom = to_mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        from_hist = torch.bmm(from_mask.transpose(1, 2), ev_feat) / from_denom  # [B, 8, 48]
        to_hist = torch.bmm(to_mask.transpose(1, 2), ev_feat) / to_denom        # [B, 8, 48]

        # --- Own Hand ---
        h_card = hand_ints[:, :, 0].clamp(0, self.vocab["numCards"])
        h_type = hand_ints[:, :, 1].clamp(0, self.vocab["numCardTypes"])
        h_suit = hand_ints[:, :, 2].clamp(0, self.vocab["numSuits"])
        h_rank = (hand_ints[:, :, 3].float() / 13.0).unsqueeze(-1)
        h_x = torch.cat(
            [self.card_emb(h_card), self.card_type_emb(h_type), self.suit_emb(h_suit), h_rank],
            dim=-1,
        )
        h_tok = self.hand_mlp(h_x)  # [B, 16, d_model]
        h_mask = h_card > 0         # [B, 16]
        h_scores = self.hand_attn_score(h_tok).squeeze(-1).float()
        h_scores = h_scores.masked_fill(~h_mask, -1e4)
        h_weights = torch.softmax(h_scores, dim=-1) * h_mask.float()
        hand_ctx = torch.bmm(h_weights.to(h_tok.dtype).unsqueeze(1), h_tok).squeeze(1)  # [B, d_model]

        # --- Seat Tokens ---
        rel_idx = seat_ids.unsqueeze(0).expand(B, self.max_seats)
        seat_parts = [
            self.hero_emb(seat_ints[:, :, 0].clamp(0, self.vocab["numHeroes"])),
        ]
        if self.has_deputy:
            seat_parts.append(self.hero_emb(seat_ints[:, :, 9].clamp(0, self.vocab["numHeroes"])))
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
        s_x = torch.cat(seat_parts, dim=-1)
        seat_tok = self.seat_proj(s_x)  # [B, 8, d_model]
        global_tok = self.global_proj(torch.cat([global_feats, hand_ctx, ev_global], dim=-1)).unsqueeze(1)

        tokens = torch.cat([global_tok, seat_tok], dim=1)  # [B, 9, d_model]
        # Mask non-existent padded seats (keep global token always valid)
        seat_exists = seat_floats[:, :, 0] > 0.5  # [B, 8]
        pad_mask = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=device), ~seat_exists],
            dim=1,
        )
        enc = self.seat_transformer(tokens, src_key_padding_mask=pad_mask)
        global_h = enc[:, 0, :]       # [B, d_model]
        seat_h = enc[:, 1:, :]        # [B, 8, d_model]
        self_h = seat_h[:, 0, :]      # [B, d_model]

        # --- Auxiliary Role-Belief Head ---
        role_logits = self.belief_head(seat_h)            # [B, 8, 4]
        role_probs = torch.softmax(role_logits, dim=-1)   # [B, 8, 4]

        # --- Candidate Action Scorer ---
        # Append a zero slot at index 8 for options without a target seat
        zero_seat = torch.zeros((B, 1, self.d_model), device=device, dtype=seat_h.dtype)
        zero_belief = torch.zeros((B, 1, 4), device=device, dtype=role_probs.dtype)
        seat_h_ext = torch.cat([seat_h, zero_seat], dim=1)            # [B, 9, d_model]
        role_p_ext = torch.cat([role_probs, zero_belief], dim=1)      # [B, 9, 4]

        t_idx = opt_ints[:, :, 4].clamp(0, self.max_seats)  # [B, 32]
        t_seat_h = torch.gather(
            seat_h_ext, 1, t_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        )  # [B, 32, d_model]
        t_belief = torch.gather(
            role_p_ext, 1, t_idx.unsqueeze(-1).expand(-1, -1, 4)
        )  # [B, 32, 4]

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
        if self.cand_attn_enabled:
            opt_parts.append(hand_ctx.unsqueeze(1).expand(-1, self.max_options, -1))
        opt_parts.extend([t_seat_h, t_belief])
        opt_x = torch.cat(opt_parts, dim=-1)

        opt_valid = opt_floats[:, :, 0] > 0.5
        if self.cand_attn_enabled:
            cand_tok = self.cand_in_proj(opt_x) * opt_valid.unsqueeze(-1).to(opt_x.dtype)
            # Keep slot 0 unmasked in attention so all-pad dummy ONNX calls never produce NaN softmax.
            attn_valid = torch.cat(
                [torch.ones((B, 1), dtype=torch.bool, device=device), opt_valid[:, 1:]],
                dim=1,
            )
            cand_h = self.cand_attn(cand_tok, src_key_padding_mask=~attn_valid)
            raw_logits = self.cand_out(cand_h).squeeze(-1).float()
        else:
            raw_logits = self.cand_scorer(opt_x).squeeze(-1).float()  # [B, 32]
        logits = raw_logits.masked_fill(~opt_valid, -1e9)

        return logits, role_logits, global_h, seat_h

    def forward_critic(
        self,
        global_h: torch.Tensor,
        seat_h: torch.Tensor,
        seat_floats: torch.Tensor,
        omni_seat_floats: torch.Tensor,
    ) -> torch.Tensor:
        seat_exists = (seat_floats[:, :, 0] > 0.5).float().unsqueeze(-1)  # [B, 8, 1]
        c_seat = self.critic_seat_mlp(torch.cat([seat_h, omni_seat_floats], dim=-1)) * seat_exists
        denom = seat_exists.sum(dim=1).clamp_min(1.0)
        c_mean = c_seat.sum(dim=1) / denom
        c_self = c_seat[:, 0, :]
        val = self.critic_head(torch.cat([global_h, c_self, c_mean], dim=-1)).squeeze(-1)
        return val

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
    ) -> dict[str, torch.Tensor]:
        logits, role_logits, global_h, seat_h = self.encode_actor(
            global_feats, seat_ints, seat_floats, hand_ints, event_ints, opt_ints, opt_floats
        )
        out = {"logits": logits, "role_logits": role_logits}
        if omni_seat_floats is not None:
            out["value"] = self.forward_critic(global_h, seat_h, seat_floats, omni_seat_floats)
        return out


class ActorOnnxWrapper(nn.Module):
    """Strips the privileged Critic; exports strictly legal Actor logits + role belief probs."""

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, role_logits, _, _ = self.net.encode_actor(
            global_feats, seat_ints, seat_floats, hand_ints, event_ints, opt_ints, opt_floats
        )
        return logits, torch.softmax(role_logits, dim=-1)
