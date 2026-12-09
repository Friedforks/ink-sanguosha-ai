from __future__ import annotations

import hmac
import json
import os
import re
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from online_learner import LiveOnlineLearner, make_optimized_ort_session
from trajectory_log import TrajectoryLogger

AI_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ONNX = Path(os.environ.get("INK_ONNX_PATH", str(AI_DIR / "checkpoints" / "ink_policy.onnx")))
DEFAULT_VOCAB = DEFAULT_ONNX.parent / "vocab.json"
DEFAULT_MAPS = DEFAULT_ONNX.parent / "vocab_maps.json"
STANDARD_ONNX = DEFAULT_ONNX.parent / "ink_policy_standard.onnx"
MILITARY8_ONNX = DEFAULT_ONNX.parent / "ink_policy_military8.onnx"
KINGDOMS_ONNX = DEFAULT_ONNX.parent / "ink_policy_kingdoms.onnx"
KINGDOMS_VOCAB = DEFAULT_ONNX.parent / "vocab_kingdoms.json"
KINGDOMS_MAPS = DEFAULT_ONNX.parent / "vocab_maps_kingdoms.json"
DUEL1V1_ONNX = DEFAULT_ONNX.parent / "ink_policy_duel1v1.onnx"
TEAM2V2_ONNX = DEFAULT_ONNX.parent / "ink_policy_team2v2.onnx"
TEAM3V3_ONNX = DEFAULT_ONNX.parent / "ink_policy_team3v3.onnx"
COMP_VOCAB = DEFAULT_ONNX.parent / "vocab_competitive.json"
COMP_MAPS = DEFAULT_ONNX.parent / "vocab_maps_competitive.json"

ALL_ROUTES = ("standard", "identity", "military8", "kingdoms", "duel1v1", "team2v2", "team3v3")

app = FastAPI(title="Ink Sanguosha RL Inference Server", version="5.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$|^https://[a-z0-9-]+\.trycloudflare\.com$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_sess_lock = threading.RLock()
_sessions: dict[str, ort.InferenceSession] = {}
_vocabs: dict[str, dict[str, Any]] = {}
_maps_by_key: dict[str, dict[str, Any]] = {}


def _swap_session(route_key: str, new_sess: ort.InferenceSession) -> None:
    with _sess_lock:
        _sessions[route_key] = new_sess


_online_learner = LiveOnlineLearner(on_swap=_swap_session)
_trajectory_log = TrajectoryLogger()

# Management endpoints are reachable through public tunnels (cloudflared), so
# source IP checks are meaningless; an explicit bearer token is required.
ADMIN_TOKEN = os.environ.get("INK_ADMIN_TOKEN", "")


def _require_admin(authorization: str | None) -> None:
    if not ADMIN_TOKEN:
        raise HTTPException(status_code=503, detail="管理接口未配置（设置 INK_ADMIN_TOKEN）。")
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token:
        raise HTTPException(status_code=401, detail="缺少管理令牌。")
    if not hmac.compare_digest(token, ADMIN_TOKEN):
        raise HTTPException(status_code=403, detail="管理令牌有误。")


# Per-seat anti-cancel-loop memory for live OpenAI requests
_cancel_guards: dict[str, dict[str, Any]] = {}
_schema_logged = False

CONSERVATIVE_PREFIXES = {"pass", "end", "cancel", "done"}
AGGRESSIVE_CARDS = {
    "杀", "火杀", "雷杀", "决斗", "南蛮入侵", "万箭齐发", "火攻",
    "过河拆桥", "顺手牵羊", "借刀杀人", "乐不思蜀", "兵粮寸断",
}
DEFENSIVE_CARDS = {
    "闪", "桃", "酒", "无懈可击", "桃园结义", "八卦阵", "仁王盾",
    "藤甲", "白银狮子", "的卢", "绝影", "爪黄飞电", "骅骝",
}
CARD_OPT_RE = re.compile(
    r"^(?:card|wusheng|longdan|qixi|guose|liuli|discard|axe|spear|add|top|bottom|recast|pick|visible):(\d+)$"
)
TARGET_SEAT_RE = re.compile(r"^(?:seat|target|unit|opening):(\d+)$")
TAIL_NUM_RE = re.compile(r":(\d+)$")


def _route_files(model_key: str) -> tuple[str, Path, Path, Path]:
    if model_key == "kingdoms" and KINGDOMS_ONNX.exists() and KINGDOMS_MAPS.exists():
        return "kingdoms", KINGDOMS_ONNX, KINGDOMS_VOCAB, KINGDOMS_MAPS
    if model_key == "duel1v1" and DUEL1V1_ONNX.exists() and COMP_MAPS.exists():
        return "duel1v1", DUEL1V1_ONNX, COMP_VOCAB, COMP_MAPS
    if model_key == "team2v2" and TEAM2V2_ONNX.exists() and COMP_MAPS.exists():
        return "team2v2", TEAM2V2_ONNX, COMP_VOCAB, COMP_MAPS
    if model_key == "team3v3" and TEAM3V3_ONNX.exists() and COMP_MAPS.exists():
        return "team3v3", TEAM3V3_ONNX, COMP_VOCAB, COMP_MAPS
    if model_key == "military8" and MILITARY8_ONNX.exists():
        return "military8", MILITARY8_ONNX, DEFAULT_VOCAB, DEFAULT_MAPS
    if model_key == "standard" and STANDARD_ONNX.exists():
        return "standard", STANDARD_ONNX, DEFAULT_VOCAB, DEFAULT_MAPS
    if model_key in ("identity", "standard"):
        resolved = model_key if DEFAULT_ONNX.exists() and model_key == "identity" else ("identity" if DEFAULT_ONNX.exists() else model_key)
        return resolved, DEFAULT_ONNX, DEFAULT_VOCAB, DEFAULT_MAPS
    return "identity", DEFAULT_ONNX, DEFAULT_VOCAB, DEFAULT_MAPS


def get_runtime(model_key: str = "identity") -> tuple[ort.InferenceSession, dict[str, Any], dict[str, Any]]:
    with _sess_lock:
        resolved_key, onnx_path, vocab_path, maps_path = _route_files(model_key)
        if resolved_key not in _sessions:
            if not onnx_path.exists():
                raise HTTPException(status_code=503, detail=f"ONNX model not found at {onnx_path}")
            _vocabs[resolved_key] = json.loads(vocab_path.read_text(encoding="utf-8"))
            _maps_by_key[resolved_key] = json.loads(maps_path.read_text(encoding="utf-8")) if maps_path.exists() else {}
            _sessions[resolved_key] = make_optimized_ort_session(onnx_path)
            print(f"[ONNX] Loaded optimized model '{resolved_key}' from {onnx_path.name}", flush=True)
        return _sessions[resolved_key], _vocabs[resolved_key], _maps_by_key[resolved_key]


@app.on_event("startup")
def _preload_models() -> None:
    for key in ALL_ROUTES:
        try:
            get_runtime(key)
        except Exception as exc:
            print(f"[ONNX] Preload skip '{key}': {exc}", flush=True)


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else float(v)


_RANK_MAP = {"A": 1, "J": 11, "Q": 12, "K": 13}


def _parse_rank(val: Any) -> int:
    if isinstance(val, int):
        return max(0, min(13, val))
    s = str(val or "").strip().upper()
    if s in _RANK_MAP:
        return _RANK_MAP[s]
    try:
        return max(0, min(13, int(s)))
    except Exception:
        return 0


def _classify_prompt(prompt: str) -> int:
    if not prompt:
        return 0
    if any(k in prompt for k in ("选择你的武将", "选将", "轮选", "出场武将", "布阵", "先后")):
        return 1
    if "转移" in prompt or "流离" in prompt:
        return 19
    if "多张" in prompt or "任意张" in prompt or ("选择手牌" in prompt and "确定" in prompt):
        return 20
    if "限定技" in prompt or "觉醒" in prompt:
        return 21
    if "拼点" in prompt:
        return 22
    if "重铸" in prompt or "铁索" in prompt:
        return 23
    if "出牌阶段" in prompt:
        return 2
    if any(k in prompt for k in ("选择目标", "指定", "目标", "行动权", "先行动")):
        return 3
    if "闪" in prompt:
        return 4
    if "决斗" in prompt:
        return 17
    if "濒死" in prompt or "求桃" in prompt:
        return 18
    if "桃" in prompt:
        return 6
    if "无懈" in prompt:
        return 7
    if "弃牌" in prompt or "弃置" in prompt:
        return 8
    if "观星" in prompt:
        return 10
    if "五谷丰登" in prompt:
        return 11
    if any(k in prompt for k in ("获得", "抽", "顺手", "过河")):
        return 12
    if "改判" in prompt or "判定" in prompt:
        return 13
    if any(k in prompt for k in ("交给", "仁德", "遗计")):
        return 14
    if "花色" in prompt:
        return 15
    if "势力" in prompt:
        return 16
    if "打出" in prompt and "杀" in prompt:
        return 5
    if "发动" in prompt or "是否" in prompt:
        return 9
    return 0


def _is_known_identity_ally(self_role: str, target_role: str, same_seat: bool) -> bool:
    if same_seat:
        return True
    if not self_role or not target_role:
        return False
    if self_role in ("主公", "忠臣"):
        return target_role in ("主公", "忠臣")
    if self_role == "反贼":
        return target_role == "反贼"
    return False


def _is_known_identity_enemy(self_role: str, target_role: str, same_seat: bool) -> bool:
    if same_seat or not self_role or not target_role:
        return False
    if self_role in ("主公", "忠臣"):
        return target_role in ("反贼", "内奸")
    if self_role == "反贼":
        return target_role in ("主公", "忠臣")
    if self_role == "内奸":
        return True
    return False


_ALIGN_ATTACK_CARDS = {
    "杀", "火杀", "雷杀", "决斗", "火攻", "乐不思蜀", "兵粮寸断", "顺手牵羊", "过河拆桥", "铁索连环",
}
_ALIGN_HELPFUL_SKILLS = {
    "仁德", "青囊", "结姻", "护驾", "激将", "救援", "黄天", "颂威", "暴虐",
    "遗计", "节命", "补益", "举荐", "安恤", "直谏", "好施", "恩怨", "甘露", "明策", "授印",
}


def _compute_public_alignment(
    pub_events: list[dict[str, Any]],
    players: list[dict[str, Any]],
    self_seat: int,
) -> tuple[list[float], list[float]]:
    n = len(players)
    lord_align = [0.0] * n
    lord = next((i for i, p in enumerate(players) if str(p.get("role") or "") == "主公"), -1)
    if lord >= 0:
        lord_align[lord] = 1.0

    for ev in pub_events:
        efrom = ev.get("from")
        eto = ev.get("to")
        if not isinstance(efrom, int) or not isinstance(eto, int) or efrom == eto or not (0 <= efrom < n and 0 <= eto < n):
            continue
        etype = str(ev.get("type") or "")
        lbl = str(ev.get("label") or "")
        stage = str(ev.get("stage") or "")
        if etype == "damage":
            if eto == lord:
                lord_align[efrom] -= 0.75
            elif lord_align[eto] <= -0.3:
                lord_align[efrom] += 0.38
            elif lord_align[eto] >= 0.3 and efrom != lord:
                lord_align[efrom] -= 0.30
        elif etype == "heal":
            if eto == lord:
                lord_align[efrom] += 0.80
            elif lord_align[eto] <= -0.3:
                lord_align[efrom] -= 0.50
            elif lord_align[eto] >= 0.35:
                lord_align[efrom] += 0.35
        elif etype == "card" and lbl in _ALIGN_ATTACK_CARDS:
            if stage and stage != "target":
                continue
            if eto == lord:
                lord_align[efrom] -= 0.55
            elif lord_align[eto] <= -0.3:
                lord_align[efrom] += 0.25
            elif lord_align[eto] >= 0.35 and efrom != lord:
                lord_align[efrom] -= 0.20
        elif etype == "skill":
            if lbl in _ALIGN_HELPFUL_SKILLS:
                if eto == lord:
                    lord_align[efrom] += 0.50
                elif lord_align[eto] <= -0.3:
                    lord_align[efrom] -= 0.35
                elif lord_align[eto] >= 0.35:
                    lord_align[efrom] += 0.25
            else:
                if eto == lord:
                    lord_align[efrom] -= 0.45
                elif lord_align[eto] <= -0.3:
                    lord_align[efrom] += 0.22

    for i, p in enumerate(players):
        vr = str(p.get("role") or "")
        if vr in ("主公", "忠臣"):
            lord_align[i] = 1.0
        elif vr == "反贼":
            lord_align[i] = -1.0
        elif vr == "内奸":
            lord_align[i] = -0.15
        else:
            lord_align[i] = max(-1.0, min(1.0, lord_align[i]))

    my_role = str(players[self_seat].get("role") or "") if 0 <= self_seat < n else ""
    if my_role in ("主公", "忠臣"):
        lord_align[self_seat] = 1.0
    elif my_role == "反贼":
        lord_align[self_seat] = -1.0

    rel_align = [0.0] * n
    alive_others = sum(1 for i, p in enumerate(players) if i != self_seat and p.get("alive"))
    lord_hp = float(players[lord].get("hp", 0)) if lord >= 0 else 5.0
    for i in range(n):
        if i == self_seat:
            rel_align[i] = 1.0
        elif my_role in ("主公", "忠臣"):
            rel_align[i] = lord_align[i]
        elif my_role == "反贼":
            rel_align[i] = -lord_align[i]
        elif alive_others <= 1:
            rel_align[i] = -1.0
        elif i == lord:
            rel_align[i] = 0.8 if lord_hp <= 2 else -0.15
        else:
            rel_align[i] = -abs(lord_align[i]) * 0.5 - 0.1
    return lord_align, rel_align


def _extract_prompt_skill_id(
    prompt: str, skill_to_id: dict[str, Any], lookup_sym: Any
) -> int:
    if not prompt or not skill_to_id:
        return 0
    head = re.split(r"[ ·：:（(]", prompt, maxsplit=1)[0]
    if head in skill_to_id:
        return int(lookup_sym(head))
    m = re.search(r"发动([^\s，,。：:·（(？?！!]{2,6})", prompt)
    skills_by_len = sorted(skill_to_id.keys(), key=len, reverse=True)
    if m:
        chunk = m.group(1)
        for s in skills_by_len:
            if s in chunk:
                return int(lookup_sym(s))
    for s in skills_by_len:
        if len(s) >= 2 and s in prompt:
            return int(lookup_sym(s))
    return 0


_PAIR_OFFENSIVE_CARDS = {"杀", "火杀", "雷杀", "决斗", "火攻"}
_PAIR_CONTROL_CARDS = {"过河拆桥", "顺手牵羊", "知己知彼", "乐不思蜀", "兵粮寸断", "借刀杀人", "铁索连环"}
_PUBLIC_DEFENSE_NAMES = {"桃", "闪", "无懈可击", "无懈可击·国", "酒"}
_SPENT_FLAG_KEYS = (
    "nirvanaUsed", "chaosUsed", "infernoUsed", "xiong", "blazeUsed",
    "kingdomXiongyi", "mobileAidUsed", "mobileStall", "btFenwei",
)
_AWAKENED_FLAG_KEYS = (
    "凿险", "魂姿", "若愚", "志继", "拜印", "hongju", "poshi",
    "mobileAwake", "bt勤学", "bt潜心", "jieChengzhang",
)


def _player_limited_used(p: dict[str, Any]) -> bool:
    if p.get("limitedUsed"):
        return True
    flags = p.get("flags") or {}
    if isinstance(flags, dict) and any(flags.get(k) for k in _SPENT_FLAG_KEYS):
        return True
    return False


def _player_awakened(p: dict[str, Any]) -> bool:
    if p.get("awakened"):
        return True
    flags = p.get("flags") or {}
    if isinstance(flags, dict) and any(flags.get(k) for k in _AWAKENED_FLAG_KEYS):
        return True
    for st in (p.get("statuses") or []):
        if isinstance(st, dict) and str(st.get("id", "")).startswith("awakened-"):
            return True
    return False


def _fit_feed_to_session(feed: dict[str, np.ndarray], sess: ort.InferenceSession) -> dict[str, np.ndarray]:
    """Ensure encoded tensor dims match loaded ONNX session inputs (supports v2/v3/v4 checkpoints)."""
    expected = {inp.name: inp.shape for inp in sess.get_inputs()}
    out = {}
    for k, arr in feed.items():
        if k not in expected:
            continue
        shp = expected[k]
        if len(shp) == arr.ndim:
            slices: list[Any] = [slice(None)]
            changed = False
            for d_idx in range(1, arr.ndim):
                dim_exp = shp[d_idx]
                if isinstance(dim_exp, int) and dim_exp < arr.shape[d_idx]:
                    slices.append(slice(0, dim_exp))
                    changed = True
                else:
                    slices.append(slice(None))
            arr_sub = arr[tuple(slices)].copy() if changed else arr
            if k == "opt_ints" and arr_sub.shape[-1] == 7:
                if arr_sub is arr:
                    arr_sub = arr_sub.copy()
                arr_sub[:, :, 6] = np.where(arr_sub[:, :, 6] >= 19, 0, arr_sub[:, :, 6])
            out[k] = arr_sub
        else:
            out[k] = arr
    return out


def _encode_from_openai_payload(
    table: dict[str, Any],
    decision: dict[str, Any],
    maps: dict[str, Any],
    options_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    v = maps["vocab"]
    max_seats = v["maxSeats"]
    max_hand = v["maxHand"]
    max_events = v["maxEvents"]
    max_options = v["maxOptions"]

    players: list[dict[str, Any]] = table.get("players", [])
    n = len(players)
    seat = int(decision.get("seat", table.get("yourSeat", 0)))
    self_p = players[seat] if 0 <= seat < n else {}
    prompt = str(decision.get("prompt", ""))
    prompt_type = _classify_prompt(prompt)

    phases = maps["phases"]
    factions = {f: i for i, f in enumerate(maps["factions"])}
    roles = {r: i for i, r in enumerate(maps["roles"])}
    suits = {s: i for i, s in enumerate(maps["suits"])}
    card_types = {t: i for i, t in enumerate(maps["cardTypes"])}
    ev_types = {t: i for i, t in enumerate(maps["eventTypes"])}
    ev_stages = {s: i for i, s in enumerate(maps["eventStages"])}
    prefixes = {p: i for i, p in enumerate(maps["actionPrefixes"])}
    hero_to_id = maps["heroToId"]
    card_to_id = maps["cardNameToId"]
    skill_to_id = maps["skillToId"]
    card_meta_type = maps["cardMetaType"]
    card_meta_range = maps["cardMetaRange"]
    hero_off = int(maps["heroOffset"])
    skill_off = int(maps["skillOffset"])

    def lookup_sym(name: str | None) -> int:
        if not name:
            return 0
        if name in card_to_id:
            return int(card_to_id[name])
        if name in hero_to_id:
            return hero_off + int(hero_to_id[name]) - 1
        if name in skill_to_id:
            return skill_off + int(skill_to_id[name]) - 1
        return 0

    def rel_seat(abs_s: Any) -> int:
        if not isinstance(abs_s, int) or abs_s < 0 or abs_s >= n or n <= 0:
            return max_seats
        r = (abs_s - seat + n) % n
        return r if r < max_seats else max_seats

    # Helper to safely normalize card lists: supports full dicts, dict-of-slots, AND compactProjectedTurn tuples [id, name, suit, rank(, printedName)]
    def _card_list(obj: Any) -> list[dict[str, Any]]:
        if isinstance(obj, dict):
            return [x for x in obj.values() if isinstance(x, dict)]
        if not isinstance(obj, list):
            return []
        out: list[dict[str, Any]] = []
        for x in obj:
            if isinstance(x, dict):
                out.append(x)
            elif isinstance(x, list) and len(x) >= 4:
                out.append({"id": x[0], "name": x[1], "suit": x[2], "rank": x[3]})
        return out

    # Anti-loop guard per (seat, round, active) keyed by board state signature
    hand_ids = [c.get("id") for c in _card_list(self_p.get("hand"))]
    eq_ids = [c.get("id") for c in _card_list(self_p.get("equip"))]
    state_sig = f"{hand_ids}|{eq_ids}|{self_p.get('hp')}|{table.get('deckCount')}|{table.get('discardCount')}"
    g_key = f"{seat}:{table.get('round', 0)}:{table.get('active', -1)}"
    guard = _cancel_guards.get(g_key)
    if guard is None or guard["hand_sig"] != state_sig:
        guard = {"hand_sig": state_sig, "last_play": None, "blocked": set(), "play_counts": {}}
        _cancel_guards[g_key] = guard
        if len(_cancel_guards) > 200:
            _cancel_guards.clear()

    # Resolution
    resolving_raw = table.get("resolving")
    if isinstance(resolving_raw, list):
        res_stack = [x for x in resolving_raw if isinstance(x, dict)]
        res = res_stack[-1] if res_stack else None
    elif isinstance(resolving_raw, dict):
        res_stack = [resolving_raw]
        res = resolving_raw
    else:
        res_stack = []
        res = None

    mode_str = str(table.get("mode", ""))
    is_kg = int(v.get("seatIntDim", 9)) >= 10
    is_comp = (not is_kg) and (
        mode_str in ("duel1v1", "team2v2", "team3v3") or int(v.get("seatFloatDim", 16)) >= 28
    )
    hero_faction = maps.get("heroFaction") or {}
    if is_kg:
        if "选择主将" in prompt or "选择同势力副将" in prompt:
            prompt_type = 1
        elif "是否明置" in prompt:
            prompt_type = 16
        elif "选择奖励" in prompt:
            prompt_type = 9

    self_kg = self_p.get("kingdom") if isinstance(self_p.get("kingdom"), dict) else {}
    my_priv_fac = str(hero_faction.get(str(self_kg.get("head") or ""), "")) if is_kg else ""
    self_role_str = str(self_p.get("role") or "")
    my_eff_side = self_role_str or my_priv_fac
    i_am_amb = is_kg and self_role_str.startswith("野心家")

    comp = table.get("competition") if isinstance(table.get("competition"), dict) else {}
    comp_rosters = comp.get("rosters") if isinstance(comp.get("rosters"), list) else []
    comp_lineup = comp.get("lineup") if isinstance(comp.get("lineup"), list) else []
    acted_set = set(comp.get("acted") or [])
    is_duel = mode_str == "duel1v1"
    is_3v3 = mode_str == "team3v3"

    def _is_cmd(idx: int) -> bool:
        return is_3v3 and idx in (1, 4)

    def _reserves(idx: int) -> int:
        if 0 <= idx < len(comp_rosters) and isinstance(comp_rosters[idx], dict) and "remaining" in comp_rosters[idx]:
            return int(comp_rosters[idx].get("remaining") or 0)
        if 0 <= idx < len(comp_lineup) and isinstance(comp_lineup[idx], list):
            return len(comp_lineup[idx])
        return 0

    # 1. Global features [40]
    gf = np.zeros((1, v["globalDim"]), dtype=np.float32)
    phase_str = str(table.get("phase", ""))
    p_idx = phases.index(phase_str) if phase_str in phases else 7
    gf[0, p_idx] = 1.0
    gf[0, 8] = _clamp01(float(table.get("round", 0)) / 25.0)
    gf[0, 9] = _clamp01(float(table.get("deckCount", 0)) / 108.0)
    gf[0, 10] = _clamp01(float(table.get("discardCount", 0)) / 108.0)
    gf[0, 11] = n / max_seats
    alive_list = [i for i, p in enumerate(players) if p.get("alive")]
    alive_count = len(alive_list)
    gf[0, 12] = alive_count / max_seats

    revealed_cnt = same_fac_rev = 0
    dead_reb = dead_loy = dead_ren = 0
    lord_hp_ratio = 0.0
    ally_hp_sum = enemy_hp_sum = 0.0
    unacted_allies = alive_allies = 0
    for idx_p, p in enumerate(players):
        pr = str(p.get("role") or "")
        hp_val = float(max(0, int(p.get("hp", 0)))) if p.get("alive") else 0.0
        if is_comp:
            if pr and pr == self_role_str:
                ally_hp_sum += hp_val
                if p.get("alive"):
                    alive_allies += 1
                    if idx_p not in acted_set:
                        unacted_allies += 1
            else:
                enemy_hp_sum += hp_val
        elif is_kg:
            if pr:
                revealed_cnt += 1
                if my_priv_fac and pr == my_priv_fac:
                    same_fac_rev += 1
        elif p.get("alive"):
            if pr == "主公" and p.get("maxHp"):
                lord_hp_ratio = _clamp01(float(p.get("hp", 0)) / float(p["maxHp"]))
        else:
            if pr == "反贼":
                dead_reb += 1
            elif pr == "忠臣":
                dead_loy += 1
            elif pr == "内奸":
                dead_ren += 1

    if is_comp:
        gf[0, 13] = 1.0 if self_role_str == "暖色" else 0.0
        gf[0, 14] = 1.0 if self_role_str == "冷色" else 0.0
        gf[0, 15] = 1.0 if is_duel else 0.0
        gf[0, 16] = 1.0 if is_3v3 else 0.0
    elif is_kg:
        my_f = roles.get(my_priv_fac)
        if my_f is not None:
            gf[0, 13 + my_f] = 1.0
    else:
        my_r = roles.get(self_role_str)
        if my_r is not None:
            gf[0, 13 + my_r] = 1.0

    active_seat = table.get("active")
    gf[0, 17] = 1.0 if active_seat == seat else 0.0
    gf[0, 18] = rel_seat(active_seat) / max_seats
    gf[0, 19] = 1.0 if res and res.get("phase") == "resolving" else 0.0
    gf[0, 20] = 1.0 if res and res.get("source") == seat else 0.0
    gf[0, 21] = 1.0 if res and res.get("currentTarget") == seat else 0.0
    gf[0, 22] = 1.0 if res and res.get("counter") else 0.0
    gf[0, 23] = min(1.5, prompt_type / 18.0)
    if is_comp:
        gf[0, 24] = 1.0 if _is_cmd(seat) else 0.0
        gf[0, 25] = _clamp01(_reserves(seat) / 2.0) if is_duel else 0.0
        gf[0, 26] = _clamp01(_reserves(1 - seat) / 2.0) if is_duel and n >= 2 else 0.0
        gf[0, 27] = (unacted_allies / alive_allies) if alive_allies > 0 else 0.0
    elif is_kg:
        gf[0, 24] = 1.0 if i_am_amb else 0.0
        gf[0, 25] = (revealed_cnt / n) if n > 0 else 0.0
        gf[0, 26] = (same_fac_rev / n) if n > 0 else 0.0
        gf[0, 27] = 1.0 if revealed_cnt > 0 else 0.0
    else:
        gf[0, 24] = 1.0 if decision.get("privateResponse") else 0.0
        gf[0, 25] = dead_reb / 4.0
        gf[0, 26] = dead_loy / 2.0
        gf[0, 27] = float(dead_ren)
    amb_risk = is_kg and (not self_role_str) and bool(my_priv_fac) and (same_fac_rev + 1 > n / 2.0)

    # Extract public events & discard card counts from table.events or history.timeline
    raw_events_field = table.get("events")
    if isinstance(raw_events_field, list):
        timeline = raw_events_field
    else:
        hist_raw = table.get("history")
        if isinstance(hist_raw, dict):
            timeline = hist_raw.get("timeline") or []
        elif isinstance(hist_raw, list):
            timeline = hist_raw
        else:
            timeline = []
    pub_events: list[dict[str, Any]] = []
    d_peach = d_dodge = d_slash = d_null = d_aoe = d_ctrl = d_ind = d_draw2 = 0
    for row in timeline:
        kind = ""
        body: Any = None
        if isinstance(row, dict) and row.get("type"):
            body = row
            kind = "event"
        elif isinstance(row, list) and len(row) >= 3 and row[1] == "event" and isinstance(row[2], dict):
            kind, body = "event", row[2]
        elif isinstance(row, list) and len(row) >= 2 and isinstance(row[0], str) and row[0] in ev_types:
            # compactHistory format: [type, label, from, to, stage, playId, details]
            details = row[6] if len(row) > 6 and isinstance(row[6], dict) else {}
            body = {
                "type": row[0],
                "label": row[1],
                "from": row[2] if len(row) > 2 else None,
                "to": row[3] if len(row) > 3 else None,
                "stage": row[4] if len(row) > 4 and row[4] is not None else "none",
                "amount": details.get("amount", 0),
            }
            kind = "event"
        else:
            continue
        if kind == "event" and isinstance(body, dict):
            pub_events.append(body)
            if body.get("type") == "card":
                lbl = str(body.get("label", ""))
                if lbl == "桃": d_peach += 1
                elif lbl == "闪": d_dodge += 1
                elif lbl in ("杀", "火杀", "雷杀"): d_slash += 1
                elif lbl == "无懈可击": d_null += 1
                elif lbl in ("南蛮入侵", "万箭齐发"): d_aoe += 1
                elif lbl in ("顺手牵羊", "过河拆桥"): d_ctrl += 1
                elif lbl in ("乐不思蜀", "兵粮寸断"): d_ind += 1
                elif lbl == "无中生有": d_draw2 += 1
    gf[0, 28] = _clamp01(d_peach / 8.0)
    gf[0, 29] = _clamp01(d_dodge / 15.0)
    gf[0, 30] = _clamp01(d_slash / 30.0)
    gf[0, 31] = _clamp01(d_null / 4.0)
    gf[0, 32] = _clamp01(d_aoe / 4.0)
    gf[0, 33] = _clamp01(d_ctrl / 11.0)
    gf[0, 34] = _clamp01(d_ind / 3.0)
    gf[0, 35] = _clamp01(d_draw2 / (6.0 if is_kg else 4.0))
    has_xbow = self_p.get("hero") == "张飞" or any(c.get("name") == "诸葛连弩" for c in _card_list(self_p.get("equip")))
    turn_slashes = float((table.get("turn") or {}).get("slashes") or 0) if active_seat == seat else 0.0
    if is_kg:
        gf[0, 36] = 1.0 if self_kg.get("headShown") else 0.0
        gf[0, 37] = 1.0 if self_kg.get("deputyShown") else 0.0
        gf[0, 38] = _clamp01((alive_count - 1) / 7.0)
        gf[0, 39] = 1.0 if amb_risk else 0.0
    elif is_comp:
        gf[0, 36] = _clamp01(turn_slashes / 3.0)
        gf[0, 37] = 1.0 if has_xbow else 0.0
        gf[0, 38] = _clamp01((alive_count - 1) / 5.0)
        if is_3v3 and n >= 5:
            my_cmd = 1 if seat < 3 else 4
            en_cmd = 5 - my_cmd
            gf[0, 39] = _clamp01(0.5 + (float(players[my_cmd].get("hp", 0)) - float(players[en_cmd].get("hp", 0))) / 10.0)
        else:
            gf[0, 39] = _clamp01(0.5 + (ally_hp_sum - enemy_hp_sum) / 10.0)
    else:
        gf[0, 36] = _clamp01(turn_slashes / 3.0)
        gf[0, 37] = 1.0 if has_xbow else 0.0
        gf[0, 38] = _clamp01((alive_count - 1) / 4.0)
        gf[0, 39] = lord_hp_ratio

    # v4 [40..47] Deterministic remaining deck key-card ratios
    has_discard_cards = isinstance(table.get("discardCards"), list)
    discard_list = _card_list(table.get("discardCards")) if has_discard_cards else []
    if has_discard_cards:
        d_peach = d_dodge = d_slash = d_null = d_aoe = d_ctrl = d_ind = d_draw2 = 0
        for dc in discard_list:
            lbl = str(dc.get("name", ""))
            if lbl == "桃": d_peach += 1
            elif lbl == "闪": d_dodge += 1
            elif lbl in ("杀", "火杀", "雷杀"): d_slash += 1
            elif lbl == "无懈可击": d_null += 1
            elif lbl in ("南蛮入侵", "万箭齐发"): d_aoe += 1
            elif lbl in ("顺手牵羊", "过河拆桥") or (is_kg and lbl == "知己知彼"): d_ctrl += 1
            elif lbl in ("乐不思蜀", "兵粮寸断"): d_ind += 1
            elif lbl == "无中生有" or (is_kg and lbl in ("以逸待劳", "远交近攻")): d_draw2 += 1
        gf[0, 28] = _clamp01(d_peach / 8.0)
        gf[0, 29] = _clamp01(d_dodge / 15.0)
        gf[0, 30] = _clamp01(d_slash / 30.0)
        gf[0, 31] = _clamp01(d_null / 4.0)
        gf[0, 32] = _clamp01(d_aoe / 4.0)
        gf[0, 33] = _clamp01(d_ctrl / 11.0)
        gf[0, 34] = _clamp01(d_ind / 3.0)
        gf[0, 35] = _clamp01(d_draw2 / (6.0 if is_kg else 4.0))

    if v["globalDim"] >= 48:
        ruleset_str = str(table.get("ruleset", "standard"))
        total_cards_n = int(table.get("totalCards") or 0)
        is_all_deck = (not is_kg) and (ruleset_str in ("all", "expansion") or total_cards_n >= 130)
        exp_counts = (
            [8, 14, 29, 3, 3, 4, 8, 5] if is_kg
            else ([12, 24, 44, 7, 4, 5, 11, 4] if is_all_deck else [8, 15, 30, 4, 4, 3, 11, 4])
        )
        seen_k = [0] * 8
        counted_cids: set[int] = set()

        def _count_seen_name(cname: str, cid_val: Any = None) -> None:
            if isinstance(cid_val, int):
                if cid_val in counted_cids:
                    return
                counted_cids.add(cid_val)
            if cname == "桃": seen_k[0] += 1
            elif cname == "闪": seen_k[1] += 1
            elif cname in ("杀", "火杀", "雷杀"): seen_k[2] += 1
            elif cname in ("无懈可击", "无懈可击·国"): seen_k[3] += 1
            elif cname in ("南蛮入侵", "万箭齐发"): seen_k[4] += 1
            elif cname in ("乐不思蜀", "兵粮寸断"): seen_k[5] += 1
            elif cname in ("顺手牵羊", "过河拆桥", "知己知彼"): seen_k[6] += 1
            elif cname in ("无中生有", "以逸待劳", "远交近攻"): seen_k[7] += 1

        if has_discard_cards:
            for dc in discard_list:
                _count_seen_name(str(dc.get("name", "")), dc.get("id"))
        else:
            seen_k = [d_peach, d_dodge, d_slash, d_null, d_aoe, d_ind, d_ctrl, d_draw2]
        for tc in _card_list(table.get("tableCards")):
            _count_seen_name(str(tc.get("name", "")), tc.get("id"))
        for idx_p, p in enumerate(players):
            for z in ("equip", "judge"):
                for c in _card_list(p.get(z)):
                    _count_seen_name(str(c.get("name", "")), c.get("id"))
            if idx_p == seat or (is_comp and str(p.get("role") or "") == self_role_str):
                for c in _card_list(p.get("hand")):
                    _count_seen_name(str(c.get("name", "")), c.get("id"))
        for k in range(8):
            gf[0, 40 + k] = _clamp01((exp_counts[k] - seen_k[k]) / exp_counts[k])

    if v["globalDim"] >= 56:
        raw_opts_g = options_override if options_override is not None else (decision.get("options") or [])
        gf[0, 48] = _clamp01(len(res_stack) / 4.0)
        ctr_d = (res.get("counter") or {}).get("depth", 0) if (res and isinstance(res.get("counter"), dict)) else 0
        gf[0, 49] = _clamp01(float(ctr_d) / 3.0)
        gf[0, 50] = _clamp01(float((res.get("remaining") or 0) if res else 0) / 4.0)
        gf[0, 51] = 1.0 if (prompt_type == 18 or "濒死" in prompt or "求桃" in prompt) else 0.0
        gf[0, 52] = 1.0 if (prompt_type == 13 or "改判" in prompt or "鬼才" in prompt or "鬼道" in prompt) else 0.0
        gf[0, 53] = 1.0 if (prompt_type == 7 or "无懈" in prompt or (res and res.get("counter") is not None)) else 0.0
        gf[0, 54] = 1.0 if any(str(o.get("id", "")) == "done" or str(o.get("id", "")).startswith("add:") for o in raw_opts_g) else 0.0
        gf[0, 55] = 1.0 if any(str(o.get("id", "")) in ("cancel", "pass") for o in raw_opts_g) else 0.0

    # Build reveals-based public known hand card tracker
    known_cnt = [0] * n
    known_def_cnt = [0] * n
    if n > 0:
        non_hand_ids: set[int] = set()
        for dc in discard_list:
            if isinstance(dc.get("id"), int):
                non_hand_ids.add(dc["id"])
        for tc in _card_list(table.get("tableCards")):
            if isinstance(tc.get("id"), int):
                non_hand_ids.add(tc["id"])
        for p in players:
            for z in ("equip", "judge"):
                for c in _card_list(p.get(z)):
                    if isinstance(c.get("id"), int):
                        non_hand_ids.add(c["id"])
        by_seat: list[dict[int, str]] = [{} for _ in range(n)]
        owner_map: dict[int, int] = {}
        for rv in (table.get("reveals") or []):
            if not isinstance(rv, dict):
                continue
            rs_i = rv.get("seat")
            if not isinstance(rs_i, int) or not (0 <= rs_i < n):
                continue
            rstep = str(rv.get("step", ""))
            for rc in _card_list(rv.get("cards")):
                cid_r = rc.get("id")
                if not isinstance(cid_r, int):
                    continue
                cname_r = str(rc.get("name", ""))
                if rstep in ("pick", "show", "replace"):
                    prev_s = owner_map.get(cid_r)
                    if prev_s is not None and prev_s != rs_i:
                        by_seat[prev_s].pop(cid_r, None)
                    owner_map[cid_r] = rs_i
                    by_seat[rs_i][cid_r] = cname_r
                elif rstep in ("use", "respond", "discard", "judge"):
                    by_seat[rs_i].pop(cid_r, None)
                    prev_s = owner_map.pop(cid_r, None)
                    if prev_s is not None:
                        by_seat[prev_s].pop(cid_r, None)
        for idx_p, p in enumerate(players):
            hc_p = int(p.get("handCount", len(p.get("hand") or [])))
            if (not p.get("alive")) or hc_p <= 0:
                by_seat[idx_p].clear()
                continue
            for cid_k in list(by_seat[idx_p].keys()):
                if cid_k in non_hand_ids:
                    by_seat[idx_p].pop(cid_k, None)
            def_c = sum(1 for cn in by_seat[idx_p].values() if cn in _PUBLIC_DEFENSE_NAMES)
            known_cnt[idx_p] = min(hc_p, len(by_seat[idx_p]))
            known_def_cnt[idx_p] = min(hc_p, def_c)
    # Compute seat distances & attack range
    my_range = 1
    for eq in _card_list(self_p.get("equip")):
        r_val = card_meta_range.get(eq.get("name", ""))
        if r_val:
            my_range = int(r_val)

    def _has_skill(p_obj: dict[str, Any], sname: str) -> bool:
        for s in (p_obj.get("skills") or []):
            if isinstance(s, dict) and s.get("name") == sname:
                return True
            if isinstance(s, str) and s == sname:
                return True
        return False

    def seat_dist(to_abs: int) -> int:
        if to_abs == seat or seat not in alive_list or to_abs not in alive_list:
            return 0
        idx_from = alive_list.index(seat)
        idx_to = alive_list.index(to_abs)
        diff = (idx_to - idx_from) % len(alive_list)
        d_val = min(diff, len(alive_list) - diff)
        tp = players[to_abs]
        if any(card_meta_type.get(c.get("name", "")) == "+1马" for c in _card_list(tp.get("equip"))):
            d_val += 1
        if (not tp.get("silenced")) and (
            _has_skill(tp, "飞影") or str(tp.get("hero", "")) == "神曹操"
        ):
            d_val += 1
        if any(card_meta_type.get(c.get("name", "")) == "-1马" for c in _card_list(self_p.get("equip"))):
            d_val -= 1
        if (not self_p.get("silenced")) and (
            _has_skill(self_p, "马术") or str(self_p.get("hero", "")) in ("马超", "庞德", "界马超")
            or (str(self_kg.get("head", "")) in ("马超", "庞德") and self_kg.get("headShown"))
            or (str(self_kg.get("deputy", "")) in ("马超", "庞德") and self_kg.get("deputyShown"))
        ):
            d_val -= 1
        if (not self_p.get("silenced")) and (_has_skill(self_p, "义从") or str(self_p.get("hero", "")) == "公孙瓒") and float(self_p.get("hp", 0)) > 2:
            d_val -= 1
        if (not tp.get("silenced")) and (_has_skill(tp, "义从") or str(tp.get("hero", "")) == "公孙瓒") and float(tp.get("hp", 0)) <= 2:
            d_val += 1
        return max(1, d_val)

    # 2. Seat features [1, 8, 9|10] & [1, 8, 16|20]
    si = np.zeros((1, max_seats, v["seatIntDim"]), dtype=np.int64)
    sf = np.zeros((1, max_seats, v["seatFloatDim"]), dtype=np.float32)
    for rel in range(min(n, max_seats)):
        abs_s = (seat + rel) % n
        p = players[abs_s]
        pk = p.get("kingdom") if isinstance(p.get("kingdom"), dict) else {}
        pr = str(p.get("role") or "")
        if is_kg:
            vis_head = str(pk.get("head") or "")
            vis_dep = str(pk.get("deputy") or "")
            vis_fac = ("野心家" if pr.startswith("野心家") else pr) if pr else (my_priv_fac if rel == 0 else "")
            vis_fac_id = int(factions.get(vis_fac, 0))
            si[0, rel, 0] = int(hero_to_id.get(vis_head, 0))
            si[0, rel, 1] = vis_fac_id
            si[0, rel, 2] = vis_fac_id
            si[0, rel, 9] = int(hero_to_id.get(vis_dep, 0))
        elif is_comp:
            si[0, rel, 0] = int(hero_to_id.get(str(p.get("hero", "")), 0))
            si[0, rel, 1] = int(factions.get(str(p.get("faction", "")), 0))
            si[0, rel, 2] = 1 if pr == "暖色" else (2 if pr == "冷色" else 0)
        else:
            si[0, rel, 0] = int(hero_to_id.get(str(p.get("hero", "")), 0))
            si[0, rel, 1] = int(factions.get(str(p.get("faction", "")), 0))
            r_idx = roles.get(pr)
            si[0, rel, 2] = (r_idx + 1) if r_idx is not None else 0
        for eq in _card_list(p.get("equip")):
            cname = str(eq.get("name", ""))
            ctype = card_meta_type.get(cname)
            cid = int(card_to_id.get(cname, 0))
            if ctype == "武器": si[0, rel, 3] = cid
            elif ctype == "防具": si[0, rel, 4] = cid
            elif ctype == "+1马": si[0, rel, 5] = cid
            elif ctype == "-1马": si[0, rel, 6] = cid
        judges = _card_list(p.get("judge"))
        if len(judges) > 0:
            si[0, rel, 7] = int(card_to_id.get(str(judges[0].get("name", "")), 0))
        if len(judges) > 1:
            si[0, rel, 8] = int(card_to_id.get(str(judges[1].get("name", "")), 0))

        alive = bool(p.get("alive"))
        hp = float(p.get("hp", 0))
        max_hp = float(p.get("maxHp", 0))
        d_val = seat_dist(abs_s) if alive and self_p.get("alive") and abs_s != seat else 0
        sf[0, rel, 0] = 1.0
        sf[0, rel, 1] = 1.0 if alive else 0.0
        sf[0, rel, 2] = 1.0 if rel == 0 else 0.0
        sf[0, rel, 3] = 1.0 if active_seat == abs_s else 0.0
        sf[0, rel, 4] = _clamp01(hp / 5.0)
        sf[0, rel, 5] = _clamp01(max_hp / 5.0)
        sf[0, rel, 6] = _clamp01((max_hp - hp) / 5.0)
        sf[0, rel, 7] = 1.0 if alive and max_hp > 0 and hp <= 1 else 0.0
        sf[0, rel, 8] = _clamp01(float(p.get("handCount", 0)) / 10.0)
        sf[0, rel, 9] = 1.0 if p.get("flipped") else 0.0
        sf[0, rel, 10] = 1.0 if p.get("chained") else 0.0
        sf[0, rel, 11] = 1.0 if p.get("silenced") else 0.0
        sf[0, rel, 12] = _clamp01(d_val / 5.0) if alive and abs_s != seat else 0.0
        sf[0, rel, 13] = 1.0 if alive and abs_s != seat and d_val <= my_range else 0.0
        sf[0, rel, 14] = 1.0 if res and res.get("source") == abs_s else 0.0
        sf[0, rel, 15] = 1.0 if res and res.get("currentTarget") == abs_s else 0.0
        if is_kg and v["seatFloatDim"] >= 20:
            sf[0, rel, 16] = 1.0 if pk.get("headShown") else 0.0
            sf[0, rel, 17] = 1.0 if pk.get("deputyShown") else 0.0
            is_ally = (rel == 0) or ((not i_am_amb) and bool(my_eff_side) and (not amb_risk) and pr == my_eff_side)
            is_enemy = (rel != 0) and bool(pr) and (i_am_amb or pr.startswith("野心家") or (bool(my_eff_side) and pr != my_eff_side))
            sf[0, rel, 18] = 1.0 if is_ally else 0.0
            sf[0, rel, 19] = 1.0 if is_enemy else 0.0
            if v["seatFloatDim"] >= 24:
                sf[0, rel, 20] = _clamp01(known_cnt[abs_s] / 4.0)
                sf[0, rel, 21] = _clamp01(known_def_cnt[abs_s] / 2.0)
                sf[0, rel, 22] = 1.0 if _player_limited_used(p) else 0.0
                sf[0, rel, 23] = 1.0 if (pk.get("headShown") and pk.get("deputyShown")) else 0.0
        elif is_comp and v["seatFloatDim"] >= 24:
            is_ally = bool(pr) and (pr == self_role_str)
            sf[0, rel, 16] = 1.0 if is_ally else 0.0
            sf[0, rel, 17] = 0.0 if is_ally else 1.0
            sf[0, rel, 18] = 1.0 if _is_cmd(abs_s) else 0.0
            sf[0, rel, 19] = 1.0 if abs_s in acted_set else 0.0
            sf[0, rel, 20] = _clamp01(_reserves(abs_s) / 2.0) if is_duel else 0.0
            mate_cards = _card_list(p.get("hand")) if (abs_s != seat and is_ally and alive) else []
            if mate_cards:
                a_slash = a_dodge = a_save = 0
                for mc in mate_cards:
                    mn = str(mc.get("name", ""))
                    if mn in ("杀", "火杀", "雷杀"):
                        a_slash += 1
                    elif mn == "闪":
                        a_dodge += 1
                    elif mn in ("桃", "无懈可击"):
                        a_save += 1
                sf[0, rel, 21] = _clamp01(a_slash / 4.0)
                sf[0, rel, 22] = _clamp01(a_dodge / 4.0)
                sf[0, rel, 23] = _clamp01(a_save / 4.0)
            if v["seatFloatDim"] >= 28:
                sf[0, rel, 24] = _clamp01(known_cnt[abs_s] / 4.0)
                sf[0, rel, 25] = _clamp01(known_def_cnt[abs_s] / 2.0)
                sf[0, rel, 26] = 1.0 if _player_limited_used(p) else 0.0
                sf[0, rel, 27] = 1.0 if _player_awakened(p) else 0.0

    lord_align, rel_align = (
        _compute_public_alignment(pub_events, players, seat)
        if (not is_kg and not is_comp)
        else ([0.0] * n, [0.0] * n)
    )
    if not is_kg and not is_comp and v["seatFloatDim"] >= 20:
        for rel in range(min(n, max_seats)):
            abs_s = (seat + rel) % n
            ra = rel_align[abs_s]
            sf[0, rel, 16] = _clamp01((lord_align[abs_s] + 1.0) * 0.5)
            sf[0, rel, 17] = _clamp01((ra + 1.0) * 0.5)
            sf[0, rel, 18] = 1.0 if ra >= 0.35 else 0.0
            sf[0, rel, 19] = 1.0 if ra <= -0.35 else 0.0
            if v["seatFloatDim"] >= 24:
                sf[0, rel, 20] = _clamp01(known_cnt[abs_s] / 4.0)
                sf[0, rel, 21] = _clamp01(known_def_cnt[abs_s] / 2.0)
                sf[0, rel, 22] = 1.0 if _player_limited_used(players[abs_s]) else 0.0
                sf[0, rel, 23] = 1.0 if _player_awakened(players[abs_s]) else 0.0

    # 3. Own hand [1, 16, 4]
    hi = np.zeros((1, max_hand, v["handIntDim"]), dtype=np.int64)
    my_hand = _card_list(self_p.get("hand"))
    card_lookup: dict[int, dict[str, Any]] = {}
    for i, c in enumerate(my_hand[:max_hand]):
        cname = str(c.get("name", ""))
        hi[0, i, 0] = int(card_to_id.get(cname, 0))
        hi[0, i, 1] = int(card_types.get(card_meta_type.get(cname, "无"), 0))
        hi[0, i, 2] = int(suits.get(str(c.get("suit", "")), 0))
        hi[0, i, 3] = _parse_rank(c.get("rank", 0))
    for c in my_hand:
        if isinstance(c.get("id"), int):
            card_lookup[c["id"]] = c
    for idx_p, p in enumerate(players):
        if is_comp and idx_p != seat and str(p.get("role") or "") == self_role_str:
            for c in _card_list(p.get("hand")):
                if isinstance(c.get("id"), int):
                    card_lookup[c["id"]] = c
        for z in ("equip", "judge"):
            for c in _card_list(p.get(z)):
                if isinstance(c.get("id"), int):
                    card_lookup[c["id"]] = c
    for rv in (table.get("reveals") or []):
        if isinstance(rv, dict):
            for c in _card_list(rv.get("cards")):
                if isinstance(c.get("id"), int):
                    card_lookup[c["id"]] = c

    # 4. Recent public events [1, 48, 6]
    ei = np.zeros((1, max_events, v["eventIntDim"]), dtype=np.int64)
    recent = pub_events[-max_events:]
    for i, ev in enumerate(recent):
        ei[0, i, 0] = int(ev_types.get(str(ev.get("type", "")), 0))
        ei[0, i, 1] = rel_seat(ev.get("from"))
        ei[0, i, 2] = rel_seat(ev.get("to"))
        ei[0, i, 3] = lookup_sym(str(ev.get("label", "")))
        ei[0, i, 4] = int(ev_stages.get(str(ev.get("stage", "none")), 0))
        ei[0, i, 5] = max(0, min(5, int(ev.get("amount") or 0)))

    # 5. Legal options [1, 32, 7] & [1, 32, 4]
    oi = np.zeros((1, max_options, v["optIntDim"]), dtype=np.int64)
    of = np.zeros((1, max_options, v["optFloatDim"]), dtype=np.float32)
    src_opts = options_override if options_override is not None else (decision.get("options") or [])
    raw_opts: list[dict[str, Any]] = src_opts[:max_options]
    option_ids = [str(o.get("id", "")) for o in raw_opts]
    has_end = "end" in option_ids
    p_names = [str(p.get("name", "")) for p in players]

    valid_cnt = 0
    prompt_skill_sym = _extract_prompt_skill_id(prompt, skill_to_id, lookup_sym)
    for k, o in enumerate(raw_opts):
        oid = option_ids[k]
        lbl = str(o.get("label", ""))
        prefix = oid.split(":", 1)[0]
        inner_oid = oid
        if is_kg and prefix == "kg":
            parts = oid.split(":")
            if len(parts) >= 3:
                inner_oid = ":".join(parts[2:])
        m_card = CARD_OPT_RE.match(inner_oid)
        c_obj = card_lookup.get(int(m_card.group(1))) if m_card else None

        target_abs = None
        if isinstance(o.get("target"), dict) and isinstance(o["target"].get("seat"), int):
            target_abs = o["target"]["seat"]
        elif isinstance(o.get("targetSeat"), int):
            target_abs = o["targetSeat"]
        elif is_kg and prefix == "kgRange":
            parts = oid.split(":")
            if len(parts) >= 3 and parts[2].isdigit():
                target_abs = int(parts[2])
        if target_abs is None:
            m_t = TARGET_SEAT_RE.match(inner_oid)
            if m_t:
                target_abs = int(m_t.group(1))
            else:
                m_tail = TAIL_NUM_RE.search(inner_oid)
                if m_tail and inner_oid.startswith(("give:", "yiji:", "fanjian:", "lijian:")):
                    idx_t = int(m_tail.group(1))
                    if 0 <= idx_t < n:
                        target_abs = idx_t
                if target_abs is None:
                    for pi, pn in enumerate(p_names):
                        if pn and pn in lbl:
                            target_abs = pi
                            break

        is_open_pool_hero = False
        is_pair_syn = False
        if prefix == "kgHero":
            hero_n = oid[7:]
            sym_id = lookup_sym(hero_n)
            head_h = str(self_kg.get("head") or "")
            if head_h:
                pairs_set = set(maps.get("perfectPairs") or [])
                a_p, b_p = (head_h, hero_n) if head_h < hero_n else (hero_n, head_h)
                is_pair_syn = f"{a_p}|{b_p}" in pairs_set
        elif prefix == "hero":
            sym_id = lookup_sym(oid[5:])
        elif is_comp and prefix == "pick-general":
            if not lbl.startswith("暗将"):
                sym_id = lookup_sym(lbl.strip())
                is_open_pool_hero = True
            else:
                sym_id = 0
        elif inner_oid.startswith("skill:"):
            sym_id = lookup_sym(inner_oid[6:])
        elif c_obj:
            sym_id = lookup_sym(str(c_obj.get("name", "")))
        else:
            sym_id = lookup_sym(re.split(r"[ ·：（(]", lbl)[0])

        oi[0, k, 0] = int(prefixes.get(prefix, 0))
        oi[0, k, 1] = int(card_to_id.get(str(c_obj.get("name", "")), 0)) if c_obj else 0
        oi[0, k, 2] = int(suits.get(str(c_obj.get("suit", "")), 0)) if c_obj else 0
        oi[0, k, 3] = _parse_rank(c_obj.get("rank", 0)) if c_obj else 0
        oi[0, k, 4] = rel_seat(target_abs)
        oi[0, k, 5] = sym_id
        oi[0, k, 6] = prompt_type
        if v["optIntDim"] >= 8:
            oi[0, k, 7] = prompt_skill_sym

        blocked = has_end and oid != "end" and oid in guard["blocked"]
        of[0, k, 0] = 0.0 if blocked else 1.0
        if not blocked:
            valid_cnt += 1
        of[0, k, 1] = 1.0 if prefix in CONSERVATIVE_PREFIXES else 0.0
        of[0, k, 2] = 1.0 if c_obj and c_obj.get("name") in AGGRESSIVE_CARDS else 0.0
        of[0, k, 3] = 1.0 if c_obj and c_obj.get("name") in DEFENSIVE_CARDS else 0.0
        if v["optFloatDim"] >= 8:
            if target_abs is not None and 0 <= target_abs < n:
                tp = players[target_abs]
                tr_role = str(tp.get("role") or "")
                if is_comp:
                    same_side = bool(tr_role) and (tr_role == self_role_str)
                    of[0, k, 4] = 1.0 if same_side else 0.0
                    of[0, k, 5] = 0.0 if same_side else 1.0
                    of[0, k, 6] = 1.0 if _is_cmd(target_abs) or (tp.get("alive") and float(tp.get("hp", 0)) <= 1) else 0.0
                elif is_kg:
                    is_t_ally = (target_abs == seat) or ((not i_am_amb) and bool(my_eff_side) and (not amb_risk) and tr_role == my_eff_side)
                    is_t_enemy = (target_abs != seat) and bool(tr_role) and (i_am_amb or tr_role.startswith("野心家") or (bool(my_eff_side) and tr_role != my_eff_side))
                    of[0, k, 4] = 1.0 if is_t_ally else 0.0
                    of[0, k, 5] = 1.0 if is_t_enemy else 0.0
                    of[0, k, 6] = 1.0 if tp.get("alive") and float(tp.get("hp", 0)) <= 1 else 0.0
                else:
                    known_a = 1.0 if _is_known_identity_ally(self_role_str, tr_role, target_abs == seat) else 0.0
                    known_e = 1.0 if _is_known_identity_enemy(self_role_str, tr_role, target_abs == seat) else 0.0
                    tra = rel_align[target_abs]
                    of[0, k, 4] = max(known_a, _clamp01(max(0.0, tra)))
                    of[0, k, 5] = max(known_e, _clamp01(max(0.0, -tra)))
                    of[0, k, 6] = 1.0 if tp.get("alive") and float(tp.get("hp", 0)) <= 1 else 0.0
            if is_comp:
                of[0, k, 7] = 1.0 if is_open_pool_hero else 0.0
            elif is_kg:
                of[0, k, 7] = 1.0 if is_pair_syn else 0.0
            else:
                self_hp = float(self_p.get("hp", 0))
                self_max = float(self_p.get("maxHp", 0))
                of[0, k, 7] = 1.0 if (self_hp < self_max and c_obj and c_obj.get("name") == "桃") else 0.0

    if valid_cnt == 0 and raw_opts:
        for k in range(len(raw_opts)):
            of[0, k, 0] = 1.0

    # 6. Pairwise interaction matrix [1, 8, 8, pairFloatDim]
    pf_dim = int(v.get("pairFloatDim", 0))
    pf = np.zeros((1, max_seats, max_seats, pf_dim), dtype=np.float32) if pf_dim > 0 else None
    if pf is not None and n > 0:
        raw_c = np.zeros((max_seats, max_seats, 7), dtype=np.float32)
        for ev in pub_events:
            f_abs = ev.get("from")
            t_abs = ev.get("to")
            if not isinstance(f_abs, int) or not isinstance(t_abs, int) or f_abs == t_abs or not (0 <= f_abs < n and 0 <= t_abs < n):
                continue
            fr = (f_abs - seat + n) % n
            tr = (t_abs - seat + n) % n
            if fr >= max_seats or tr >= max_seats:
                continue
            et = str(ev.get("type") or "")
            lb = str(ev.get("label") or "")
            st_e = str(ev.get("stage") or "")
            if et == "damage":
                raw_c[fr, tr, 0] += float(max(1, int(ev.get("amount") or 1)))
            elif et == "heal":
                raw_c[fr, tr, 1] += float(max(1, int(ev.get("amount") or 1)))
            elif et == "card" and lb in _PAIR_OFFENSIVE_CARDS:
                if not st_e or st_e == "target":
                    raw_c[fr, tr, 2] += 1.0
            elif et == "card" and lb in _PAIR_CONTROL_CARDS:
                if not st_e or st_e == "target":
                    raw_c[fr, tr, 3] += 1.0
            if (et == "card" and lb.startswith("无懈可击")) or st_e == "counter" or ev.get("result") == "countered":
                raw_c[fr, tr, 4] += 1.0
            if et == "skill":
                if lb in _ALIGN_HELPFUL_SKILLS:
                    raw_c[fr, tr, 5] += 1.0
                else:
                    raw_c[fr, tr, 6] += 1.0

        scales_p = (5.0, 3.0, 5.0, 4.0, 3.0, 4.0, 4.0)
        lord_abs = next((i for i, p in enumerate(players) if str(p.get("role") or "") == "主公"), -1)
        vis_side_by_abs: list[str] = []
        for idx_p, p in enumerate(players):
            pr_p = str(p.get("role") or "")
            if is_kg:
                vis_side_by_abs.append(
                    ("野心家" if pr_p.startswith("野心家") else pr_p)
                    if pr_p
                    else (my_priv_fac if idx_p == seat else "")
                )
            else:
                vis_side_by_abs.append(pr_p)
        for sr in range(min(n, max_seats)):
            s_abs = (seat + sr) % n
            s_side = vis_side_by_abs[s_abs]
            for dr in range(min(n, max_seats)):
                d_abs = (seat + dr) % n
                d_side = vis_side_by_abs[d_abs]
                for c_idx in range(min(7, pf_dim)):
                    pf[0, sr, dr, c_idx] = _clamp01(float(raw_c[sr, dr, c_idx]) / scales_p[c_idx])
                if pf_dim >= 10:
                    if sr == dr:
                        same_s, opp_s, foc = 1.0, 0.0, 0.0
                    elif is_comp:
                        same_s = 1.0 if (s_side and s_side == d_side) else 0.0
                        opp_s = 1.0 if (s_side and d_side and s_side != d_side) else 0.0
                        foc = 1.0 if _is_cmd(d_abs) else 0.0
                    elif is_kg:
                        s_amb = s_side == "野心家"
                        d_amb = d_side == "野心家"
                        same_s = 1.0 if (s_side and d_side and not s_amb and not d_amb and s_side == d_side) else 0.0
                        opp_s = 1.0 if (s_amb or d_amb or (s_side and d_side and s_side != d_side)) else 0.0
                        foc = 1.0 if d_amb else ((0.8 if amb_risk else 0.4) if not d_side else 0.0)
                    else:
                        prod = lord_align[s_abs] * lord_align[d_abs]
                        same_s = 1.0 if prod >= 0.35 else 0.0
                        opp_s = 1.0 if prod <= -0.35 else 0.0
                        foc = _clamp01(max(0.0, -lord_align[s_abs])) if (d_abs == lord_abs and lord_abs >= 0) else 0.0
                    pf[0, sr, dr, 7] = same_s
                    pf[0, sr, dr, 8] = opp_s
                    pf[0, sr, dr, 9] = foc

    feed_dict: dict[str, np.ndarray] = {
        "global_feats": gf,
        "seat_ints": si,
        "seat_floats": sf,
        "hand_ints": hi,
        "event_ints": ei,
        "opt_ints": oi,
        "opt_floats": of,
    }
    if pf is not None:
        feed_dict["pair_floats"] = pf

    return {
        "feed": feed_dict,
        "optionIds": option_ids,
        "hasEnd": has_end,
        "guard": guard,
        "targetSeats": [
            (
                o["target"]["seat"]
                if isinstance(o.get("target"), dict) and isinstance(o["target"].get("seat"), int)
                else (o["targetSeat"] if isinstance(o.get("targetSeat"), int) else (
                    int(TARGET_SEAT_RE.match(option_ids[k]).group(1))
                    if TARGET_SEAT_RE.match(option_ids[k])
                    else None
                ))
            )
            for k, o in enumerate(raw_opts)
        ],
        "isKg": is_kg,
        "selfRole": self_role_str,
        "myEffSide": my_eff_side,
        "iAmAmb": i_am_amb,
        "ambRisk": amb_risk,
    }


class DecideRequest(BaseModel):
    optionIds: list[str]
    globalFeats: list[float]
    seatInts: list[int]
    seatFloats: list[float]
    handInts: list[int]
    eventInts: list[int]
    optInts: list[int]
    optFloats: list[float]
    pairFloats: list[float] | None = None
    temperature: float = 0.0


@app.get("/")
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "5.0.0",
        "models": {
            "standard": STANDARD_ONNX.exists(),
            "identity": DEFAULT_ONNX.exists(),
            "military8": MILITARY8_ONNX.exists(),
            "kingdoms": KINGDOMS_ONNX.exists(),
            "duel1v1": DUEL1V1_ONNX.exists(),
            "team2v2": TEAM2V2_ONNX.exists(),
            "team3v3": TEAM3V3_ONNX.exists(),
        },
        "online_learning": _online_learner.stats(),
        "model_exists": DEFAULT_ONNX.exists(),
        "model_path": str(DEFAULT_ONNX),
    }


@app.get("/online/stats")
def online_stats(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _require_admin(authorization)
    return _online_learner.stats()


@app.post("/online/flush/{route_key}")
def online_flush(route_key: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _require_admin(authorization)
    return _online_learner.force_flush_and_update(route_key)


@app.post("/admin/reload/{route_key}")
def admin_reload(route_key: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Zero-downtime ONNX reload from disk (no process restart, zero 502s)."""
    _require_admin(authorization)
    with _sess_lock:
        _sessions.pop(route_key, None)
    sess, _, _ = get_runtime(route_key)
    return {"ok": True, "reloaded": route_key, "inputs": [i.name for i in sess.get_inputs()]}


def _select_route_key(table: dict[str, Any]) -> str:
    mode_str = str(table.get("mode", "")).strip()
    n_players = len(table.get("players") or [])
    if mode_str == "kingdoms" and KINGDOMS_ONNX.exists() and KINGDOMS_MAPS.exists():
        return "kingdoms"
    if mode_str == "duel1v1" and DUEL1V1_ONNX.exists() and COMP_MAPS.exists():
        return "duel1v1"
    if mode_str == "team2v2" and TEAM2V2_ONNX.exists() and COMP_MAPS.exists():
        return "team2v2"
    if mode_str == "team3v3" and TEAM3V3_ONNX.exists() and COMP_MAPS.exists():
        return "team3v3"
    if (mode_str == "military8" or n_players >= 6) and MILITARY8_ONNX.exists():
        return "military8"
    if mode_str == "standard" and STANDARD_ONNX.exists():
        return "standard"
    return "identity"


def _decide_from_table_and_decision(
    table: dict[str, Any],
    decision: dict[str, Any],
    correction: Any = None,
) -> tuple[str, str]:
    """Shared 7-mode auto-routed pure-RL inference + diverse drafting + live online learning."""
    raw_options = decision.get("options") or []
    route_key = _select_route_key(table)

    try:
        sess, v_spec, maps = get_runtime(route_key)
        max_opts = int(v_spec["maxOptions"])
        is_hero_draft = len(raw_options) > 1 and all(
            str(o.get("id", "")).startswith(("hero:", "kgHero:", "pick-general:")) for o in raw_options[:4]
        )

        if is_hero_draft:
            chunks = [raw_options[s : s + max_opts] for s in range(0, len(raw_options), max_opts)]
            encs = [_encode_from_openai_payload(table, decision, maps, options_override=ch) for ch in chunks]
            all_ids: list[str] = []
            all_logits: list[float] = []
            if len(encs) == 1:
                logits = sess.run(None, _fit_feed_to_session(encs[0]["feed"], sess))[0]
                c_ids = encs[0]["optionIds"]
                all_ids.extend(c_ids)
                all_logits.extend(logits[0, : len(c_ids)].astype(np.float64).tolist())
            else:
                try:
                    fitted_list = [_fit_feed_to_session(e["feed"], sess) for e in encs]
                    batched_feed = {
                        k: np.concatenate([f[k] for f in fitted_list], axis=0)
                        for k in fitted_list[0]
                    }
                    logits = sess.run(None, batched_feed)[0]
                    for ci, e in enumerate(encs):
                        c_ids = e["optionIds"]
                        all_ids.extend(c_ids)
                        all_logits.extend(logits[ci, : len(c_ids)].astype(np.float64).tolist())
                except Exception:
                    for e in encs:
                        logits = sess.run(None, _fit_feed_to_session(e["feed"], sess))[0]
                        c_ids = e["optionIds"]
                        all_ids.extend(c_ids)
                        all_logits.extend(logits[0, : len(c_ids)].astype(np.float64).tolist())

            scores = np.asarray(all_logits, dtype=np.float64)
            std = float(np.std(scores))
            if std > 1e-6:
                scores = (scores - float(np.mean(scores))) / std
            if len(all_ids) > 12:
                top_k = min(45, len(all_ids))
                temp = 1.15
            else:
                top_k = min(3, len(all_ids))
                temp = 0.45
            top_idx = np.argsort(scores)[-top_k:]
            top_scores = scores[top_idx] / temp
            top_scores -= np.max(top_scores)
            probs = np.exp(top_scores)
            probs /= np.sum(probs)
            chosen_idx = int(np.random.choice(top_idx, p=probs))
            choice = all_ids[chosen_idx]
        else:
            enc = _encode_from_openai_payload(table, decision, maps)
            fitted_feed = _fit_feed_to_session(enc["feed"], sess)
            option_ids: list[str] = enc["optionIds"]
            if len(option_ids) == 1:
                choice = option_ids[0]
                idx = 0
                old_logp = 0.0
            else:
                logits = sess.run(None, fitted_feed)[0]
                valid_logits = logits[0, : len(option_ids)].astype(np.float64)
                idx = int(np.argmax(valid_logits))
                choice = option_ids[idx]
                shifted = valid_logits - float(np.max(valid_logits))
                log_z = float(np.log(np.sum(np.exp(shifted))))
                old_logp = float(shifted[idx] - log_z)

            guard = enc["guard"]
            was_loop_abort = False
            if enc["hasEnd"]:
                if choice != "end":
                    cnt = guard["play_counts"].get(choice, 0) + 1
                    guard["play_counts"][choice] = cnt
                    guard["last_play"] = choice
                    if cnt >= 2:
                        guard["blocked"].add(choice)
                        was_loop_abort = True
                else:
                    guard["last_play"] = None
            elif choice in ("cancel", "pass", "done") and guard["last_play"]:
                guard["blocked"].add(guard["last_play"])
                guard["last_play"] = None
                was_loop_abort = True

            seat_num = int(decision.get("seat", table.get("yourSeat", 0)))
            if len(option_ids) > 1:
                _online_learner.record_decision(
                    route_key=route_key,
                    seat=seat_num,
                    table=table,
                    feed=fitted_feed,
                    action_idx=idx,
                    old_logp=old_logp,
                    choice_id=choice,
                    is_draft=False,
                    was_correction=bool(correction),
                )
                _trajectory_log.record(route_key, seat_num, table, decision, choice, bool(correction))
            if was_loop_abort:
                _online_learner.record_loop_penalty(route_key, seat_num, penalty=-0.30)
    except Exception as exc:
        print(f"[OpenAI/ONNX] fallback due to error: {exc!r}\n{traceback.format_exc()}", flush=True)
        choice = str(raw_options[0].get("id", ""))
    return route_key, choice


@app.post("/decide")
async def decide(request: Request) -> dict[str, Any]:
    t0 = time.perf_counter()
    body = await request.json()
    # Modern structured path used by Go backend localrl (3-mode routing + 139-hero draft + online learning)
    if isinstance(body.get("table"), dict) and isinstance(body.get("decision"), dict):
        route_key, choice = _decide_from_table_and_decision(body["table"], body["decision"], body.get("correction"))
        ms = round((time.perf_counter() - t0) * 1000, 2)
        print(f"[LocalRL:{route_key}] seat={body['decision'].get('seat')} prompt={str(body['decision'].get('prompt',''))[:20]} -> {choice} ({ms}ms)", flush=True)
        return {"choice": choice, "route": route_key, "latencyMs": ms}

    # Legacy raw-tensor path
    req = DecideRequest(**body)
    sess, v, _ = get_runtime()
    feed = {
        "global_feats": np.asarray(req.globalFeats, dtype=np.float32).reshape(1, v["globalDim"]),
        "seat_ints": np.asarray(req.seatInts, dtype=np.int64).reshape(1, v["maxSeats"], v["seatIntDim"]),
        "seat_floats": np.asarray(req.seatFloats, dtype=np.float32).reshape(1, v["maxSeats"], v["seatFloatDim"]),
        "hand_ints": np.asarray(req.handInts, dtype=np.int64).reshape(1, v["maxHand"], v["handIntDim"]),
        "event_ints": np.asarray(req.eventInts, dtype=np.int64).reshape(1, v["maxEvents"], v["eventIntDim"]),
        "opt_ints": np.asarray(req.optInts, dtype=np.int64).reshape(1, v["maxOptions"], v["optIntDim"]),
        "opt_floats": np.asarray(req.optFloats, dtype=np.float32).reshape(1, v["maxOptions"], v["optFloatDim"]),
    }
    if req.pairFloats is not None and v.get("pairFloatDim"):
        feed["pair_floats"] = np.asarray(req.pairFloats, dtype=np.float32).reshape(
            1, v["maxSeats"], v["maxSeats"], v["pairFloatDim"]
        )
    outs = sess.run(None, _fit_feed_to_session(feed, sess))
    logits, role_probs = outs[0], outs[1]
    n_opts = len(req.optionIds)
    valid_logits = logits[0, :n_opts].astype(np.float64)
    shifted = valid_logits - np.max(valid_logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))

    if req.temperature > 1e-4:
        scaled = valid_logits / req.temperature
        scaled -= np.max(scaled)
        p = np.exp(scaled) / np.sum(np.exp(scaled))
        idx = int(np.random.choice(n_opts, p=p))
    else:
        idx = int(np.argmax(valid_logits))

    return {
        "choice": req.optionIds[idx],
        "optionIndex": idx,
        "confidence": round(float(probs[idx]), 4),
        "roleBeliefs": np.round(role_probs[0], 4).tolist(),
        "latencyMs": round((time.perf_counter() - t0) * 1000, 2),
    }


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def openai_chat_completions(request: Request) -> dict[str, Any]:
    """
    OpenAI-compatible endpoint for direct integration with the deployed online Sanguosha
    (https://mo-zhen-sanguosha-friends.frankcarp16.chatgpt.site) via Custom Provider!
    """
    t0 = time.perf_counter()
    body = await request.json()
    messages = body.get("messages") or []
    user_text = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_text = str(m.get("content", ""))
            break

    try:
        payload = json.loads(user_text)
    except Exception:
        payload = {}

    # Public table chat request (no decision.options) -> reply silently so chat never errors
    decision = payload.get("decision")
    table = payload.get("table")
    if not isinstance(decision, dict) or not isinstance(table, dict) or not decision.get("options"):
        reply_content = json.dumps({"speak": False}, ensure_ascii=False)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "ink-rl-v2"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_content}, "finish_reason": "stop"}],
        }

    global _schema_logged
    if not _schema_logged:
        _schema_logged = True
        p0 = (table.get("players") or [{}])[0] if isinstance(table.get("players"), list) and table.get("players") else {}
        print(
            f"[OpenAI/ONNX] live schema: table_keys={list(table.keys())} "
            f"history_type={type(table.get('history')).__name__} "
            f"p0_keys={list(p0.keys()) if isinstance(p0, dict) else type(p0).__name__}",
            flush=True,
        )

    route_key, choice = _decide_from_table_and_decision(table, decision, payload.get("correction"))
    content = json.dumps({"choice": choice}, ensure_ascii=False)
    ms = round((time.perf_counter() - t0) * 1000, 2)
    print(f"[OpenAI/ONNX:{route_key}] seat={decision.get('seat')} prompt={str(decision.get('prompt',''))[:20]} -> {choice} ({ms}ms)", flush=True)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "ink-rl-v2"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }
