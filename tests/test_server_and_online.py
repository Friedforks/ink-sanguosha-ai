"""Automated tests for ink-sanguosha-ai FastAPI server & LiveOnlineLearner."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

os.environ["INK_ONLINE_ENABLED"] = "0"  # Keep background thread off during unit tests
os.environ["INK_ADMIN_TOKEN"] = "test-admin-token"  # Management endpoints require this

AI_DIR = Path(__file__).resolve().parents[1]
if str(AI_DIR / "serve") not in sys.path:
    sys.path.insert(0, str(AI_DIR / "serve"))
if str(AI_DIR / "py") not in sys.path:
    sys.path.insert(0, str(AI_DIR / "py"))

import numpy as np
import torch

import server as srv
from model import InkTransformerNet
from online_learner import LiveOnlineLearner


def _asgi_request(
    method: str,
    path: str,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(json_body, ensure_ascii=False).encode("utf-8") if json_body is not None else b""
    req_headers: list[tuple[bytes, bytes]] = []
    if json_body is not None:
        req_headers.append((b"content-type", b"application/json"))
    for k, v in (headers or {}).items():
        req_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": req_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8788),
    }

    sent_body = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers") or []:
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    asyncio.run(srv.app(scope, receive, send))
    return status_code, resp_headers, b"".join(chunks)


def _make_standard_payload(compact: bool = False) -> dict[str, Any]:
    players = []
    heroes = ["曹操", "张辽", "孙权", "吕布", "貂蝉"]
    factions = ["魏", "魏", "吴", "群", "群"]
    for i in range(5):
        p: dict[str, Any] = {
            "seat": i,
            "name": f"Seat{i + 1}",
            "hero": heroes[i],
            "faction": factions[i],
            "hp": 4 if i > 0 else 5,
            "maxHp": 4 if i > 0 else 5,
            "alive": True,
            "role": "主公" if i == 0 else ("反贼" if i == 1 else ""),
            "handCount": 4,
            "equip": [],
            "judge": [],
            "flipped": False,
            "chained": False,
            "silenced": False,
        }
        if i == 1:
            if compact:
                p["hand"] = [
                    [10, "杀", "黑桃", 7],
                    [11, "桃", "红桃", 3],
                    [12, "南蛮入侵", "梅花", 7],
                    [13, "过河拆桥", "方块", 4],
                ]
                p["equip"] = [[20, "诸葛连弩", "梅花", 1]]
            else:
                p["hand"] = [
                    {"id": 10, "name": "杀", "suit": "黑桃", "rank": 7},
                    {"id": 11, "name": "桃", "suit": "红桃", "rank": 3},
                    {"id": 12, "name": "南蛮入侵", "suit": "梅花", "rank": 7},
                    {"id": 13, "name": "过河拆桥", "suit": "方块", "rank": 4},
                ]
                p["equip"] = [{"id": 20, "name": "诸葛连弩", "suit": "梅花", "rank": 1}]
        players.append(p)

    table: dict[str, Any] = {
        "mode": "identity",
        "ruleset": "standard",
        "phase": "出牌阶段",
        "round": 2,
        "active": 1,
        "deckCount": 78,
        "discardCount": 14,
        "players": players,
    }
    if compact:
        table["history"] = {
            "timeline": [
                ["card", "杀", 3, 0, "target", 1, {}],
                ["damage", "杀", 3, 0, "result", 1, {"amount": 1}],
                ["heal", "桃", 2, 0, "result", 2, {"amount": 1}],
            ]
        }
    else:
        table["events"] = [
            {"type": "card", "label": "杀", "from": 3, "to": 0, "stage": "target"},
            {"type": "damage", "label": "杀", "from": 3, "to": 0, "stage": "result", "amount": 1},
            {"type": "heal", "label": "桃", "from": 2, "to": 0, "stage": "result", "amount": 1},
        ]

    decision = {
        "id": "d-100",
        "seat": 1,
        "prompt": "出牌阶段 · 选择要使用的牌或技能",
        "options": [
            {"id": "card:10", "label": "使用 杀 (♠7)"},
            {"id": "card:12", "label": "使用 南蛮入侵 (♣7)"},
            {"id": "card:13", "label": "使用 过河拆桥 (♦4)"},
            {"id": "end", "label": "结束出牌阶段"},
        ],
    }
    return {"table": table, "decision": decision}


class TestServerAndOnlineLearner(unittest.TestCase):
    def test_health_and_cors(self) -> None:
        status, _, raw = _asgi_request("GET", "/health")
        self.assertEqual(status, 200)
        body = json.loads(raw)
        self.assertEqual(body["status"], "ok")
        for key in ("standard", "identity", "military8", "kingdoms", "duel1v1", "team2v2", "team3v3"):
            self.assertIn(key, body["models"])

        # Preflight CORS check for local Go UI & trycloudflare origin
        for origin in ["http://127.0.0.1:3188", "https://demo-room.trycloudflare.com"]:
            st, hdrs, _ = _asgi_request(
                "OPTIONS",
                "/decide",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("access-control-allow-origin"), origin)

    def test_three_mode_routing_and_compact_decoding(self) -> None:
        # 1. Identity 5p (both full and compactProjectedTurn formats)
        for compact in (False, True):
            payload = _make_standard_payload(compact=compact)
            st, _, raw = _asgi_request("POST", "/decide", json_body=payload)
            self.assertEqual(st, 200)
            data = json.loads(raw)
            self.assertEqual(data["route"], "identity")
            self.assertIn(data["choice"], [o["id"] for o in payload["decision"]["options"]])
            self.assertGreaterEqual(float(data["latencyMs"]), 0.0)

        # 1b. Standard 5p encoding + routing
        p_std = _make_standard_payload(compact=True)
        p_std["table"]["mode"] = "standard"
        st_s, _, raw_s = _asgi_request("POST", "/decide", json_body=p_std)
        self.assertEqual(st_s, 200)
        self.assertIn(json.loads(raw_s)["route"], ("standard", "identity"))

        # 2. Military8 8p
        p8 = _make_standard_payload(compact=True)
        p8["table"]["ruleset"] = "all"
        for i in range(5, 8):
            p8["table"]["players"].append({
                "seat": i, "name": f"Seat{i + 1}", "hero": "郭嘉", "faction": "魏",
                "hp": 3, "maxHp": 3, "alive": True, "role": "", "handCount": 4,
                "equip": [], "judge": [],
            })
        st8, _, raw8 = _asgi_request("POST", "/decide", json_body=p8)
        self.assertEqual(st8, 200)
        self.assertEqual(json.loads(raw8)["route"], "military8")

        # 3. Kingdoms 6p
        pkg = {
            "table": {
                "mode": "kingdoms",
                "ruleset": "standard",
                "phase": "选将",
                "round": 0,
                "active": 0,
                "deckCount": 108,
                "discardCount": 0,
                "players": [
                    {
                        "seat": i, "name": f"K{i + 1}", "hero": "", "faction": "",
                        "hp": 0, "maxHp": 0, "alive": True, "role": "", "handCount": 0,
                        "equip": [], "judge": [], "kingdom": {"head": "", "deputy": ""},
                    }
                    for i in range(6)
                ],
            },
            "decision": {
                "id": "kg-1",
                "seat": 0,
                "prompt": "选择主将",
                "options": [
                    {"id": "hero:曹操", "label": "曹操"},
                    {"id": "hero:刘备", "label": "刘备"},
                    {"id": "hero:孙权", "label": "孙权"},
                    {"id": "hero:吕布", "label": "吕布"},
                ],
            },
        }
        stkg, _, rawkg = _asgi_request("POST", "/decide", json_body=pkg)
        self.assertEqual(stkg, 200)
        dkg = json.loads(rawkg)
        self.assertEqual(dkg["route"], "kingdoms")
        self.assertIn(dkg["choice"], ["hero:曹操", "hero:刘备", "hero:孙权", "hero:吕布"])

    def test_139_hero_free_draft_batching_and_diversity(self) -> None:
        _, _, m8_maps = srv.get_runtime("military8")
        hero_list = sorted(m8_maps["heroToId"].keys())
        self.assertGreaterEqual(len(hero_list), 100)

        payload = {
            "table": {
                "mode": "identity",
                "ruleset": "all",
                "phase": "选将",
                "round": 0,
                "active": 0,
                "deckCount": 160,
                "discardCount": 0,
                "players": [
                    {
                        "seat": i, "name": f"P{i + 1}", "hero": "", "faction": "",
                        "hp": 0, "maxHp": 0, "alive": True,
                        "role": "主公" if i == 0 else "",
                        "handCount": 0, "equip": [], "judge": [],
                    }
                    for i in range(8)
                ],
            },
            "decision": {
                "id": "draft-all",
                "seat": 0,
                "prompt": "选择你的武将",
                "options": [{"id": f"hero:{h}", "label": h} for h in hero_list],
            },
        }
        picks = set()
        for _ in range(15):
            st, _, raw = _asgi_request("POST", "/decide", json_body=payload)
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["route"], "military8")
            self.assertTrue(body["choice"].startswith("hero:"))
            picks.add(body["choice"])
        self.assertGreaterEqual(len(picks), 3, f"Expected diverse draft picks, got only: {picks}")

    def test_anti_loop_guard_blocks_aborted_play_option(self) -> None:
        srv._cancel_guards.clear()
        payload = _make_standard_payload(compact=False)
        payload["decision"]["options"] = [
            {"id": "skill:test_loop", "label": "发动技能"},
            {"id": "end", "label": "结束出牌阶段"},
        ]
        st1, _, raw1 = _asgi_request("POST", "/decide", json_body=payload)
        self.assertEqual(st1, 200)
        first_choice = json.loads(raw1)["choice"]
        if first_choice != "end":
            sub = _make_standard_payload(compact=False)
            sub["decision"] = {
                "id": "d-sub",
                "seat": 1,
                "prompt": "选择目标",
                "options": [{"id": "done", "label": "完成"}],
            }
            st2, _, raw2 = _asgi_request("POST", "/decide", json_body=sub)
            self.assertEqual(st2, 200)
            self.assertEqual(json.loads(raw2)["choice"], "done")

            st3, _, raw3 = _asgi_request("POST", "/decide", json_body=payload)
            self.assertEqual(st3, 200)
            self.assertEqual(json.loads(raw3)["choice"], "end")

    def test_openai_compatible_wrapper(self) -> None:
        payload = _make_standard_payload(compact=True)
        body = {
            "model": "ink-rl-v3",
            "messages": [
                {"role": "system", "content": "你是墨韵三国杀 AI"},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        st, _, raw = _asgi_request("POST", "/v1/chat/completions", json_body=body)
        self.assertEqual(st, 200)
        msg = json.loads(raw)["choices"][0]["message"]["content"]
        parsed = json.loads(msg)
        self.assertIn(parsed["choice"], [o["id"] for o in payload["decision"]["options"]])

    def test_online_learner_kl_update_in_temp_dir(self) -> None:
        swapped: list[str] = []
        os.environ["INK_ONLINE_ENABLED"] = "1"
        try:
            learner = LiveOnlineLearner(on_swap=lambda k, s: swapped.append(k), min_new_steps=4, min_episodes=1)
            learner.stop()
        finally:
            os.environ["INK_ONLINE_ENABLED"] = "0"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            std_maps = json.loads((srv.DEFAULT_MAPS).read_text(encoding="utf-8"))
            v4_net = InkTransformerNet(std_maps["vocab"], d_model=224, nhead=8, num_layers=3, cand_attn=True)
            base_ckpt = tmp_dir / "v4_base.pt"
            torch.save({"model": v4_net.state_dict(), "vocab": std_maps["vocab"], "arch": v4_net.arch}, base_ckpt)

            st = learner.routes["identity"]
            st.base_ckpt = base_ckpt
            st.online_ckpt = tmp_dir / "online_latest.pt"
            st.onnx_path = tmp_dir / "ink_policy.onnx"

            payload = _make_standard_payload(compact=False)
            enc = srv._encode_from_openai_payload(payload["table"], payload["decision"], std_maps)
            feed = enc["feed"]
            opt_ids = enc["optionIds"]
            learner.enabled = True

            # Incomplete game steps (< winner) must NOT prematurely flush into replay buffer
            for step in range(30):
                t = json.loads(json.dumps(payload["table"]))
                t["round"] = 2 + step
                t["players"][0]["hp"] = max(1, 5 - (step % 4))
                learner.record_decision(
                    route_key="identity",
                    seat=1,
                    table=t,
                    feed=feed,
                    action_idx=0,
                    old_logp=-0.7,
                    choice_id=opt_ids[0],
                    is_draft=False,
                )
            self.assertEqual(len(st.replay), 0, "Incomplete trajectories must not flush before match completion")

            # Complete episode with terminal winner commits trajectory & allows gated update
            t_done = json.loads(json.dumps(payload["table"]))
            t_done["round"] = 33
            t_done["winner"] = "反贼"
            learner.record_decision(
                route_key="identity",
                seat=1,
                table=t_done,
                feed=feed,
                action_idx=0,
                old_logp=-0.7,
                choice_id=opt_ids[0],
                is_draft=False,
            )
            self.assertEqual(st.total_episodes, 1)
            self.assertGreaterEqual(len(st.replay), 30)

            res = learner.force_flush_and_update("identity")
            self.assertTrue(res.get("ok"), f"force_flush_and_update failed: {res}")
            self.assertEqual(st.last_error, "")
            self.assertGreaterEqual(st.updates_applied, 1)
            self.assertTrue(st.onnx_path.exists())
            self.assertIn("identity", swapped)
            self.assertTrue(np.isfinite(st.last_kl))
            self.assertTrue(np.isfinite(st.last_loss))

    def test_competitive_encoding_and_routes(self) -> None:
        comp_maps = json.loads(srv.COMP_MAPS.read_text(encoding="utf-8"))
        for mode_name, n_seats in (("duel1v1", 2), ("team2v2", 4), ("team3v3", 6)):
            players = []
            for i in range(n_seats):
                side = "暖色" if (
                    (mode_name == "duel1v1" and i == 0)
                    or (mode_name == "team2v2" and i in (0, 3))
                    or (mode_name == "team3v3" and i < 3)
                ) else "冷色"
                players.append({
                    "seat": i, "name": f"C{i}", "hero": "马超" if i == 0 else "张辽",
                    "faction": "蜀" if i == 0 else "魏", "hp": 4, "maxHp": 4, "alive": True,
                    "role": side, "handCount": 4, "equip": [], "judge": [],
                    "hand": (
                        [{"id": 10 + i, "name": "杀", "suit": "黑桃", "rank": 7},
                         {"id": 20 + i, "name": "桃", "suit": "红桃", "rank": 3}]
                        if (i == 0 or (mode_name != "duel1v1" and side == "暖色"))
                        else []
                    ),
                })
            tbl = {
                "mode": mode_name, "ruleset": "standard", "phase": "出牌阶段",
                "round": 1, "active": 0, "deckCount": 80, "discardCount": 4,
                "players": players,
                "competition": {
                    "version": 1, "first": 0, "acted": [0],
                    "rosters": [{"remaining": 2 if mode_name == "duel1v1" else 0} for _ in range(n_seats)],
                },
            }
            dec = {
                "id": "comp-1", "seat": 0, "prompt": "出牌阶段 · 选择要使用的牌",
                "options": [
                    {"id": "card:10", "label": "使用 杀 (♠7)"},
                    {"id": "end", "label": "结束出牌阶段"},
                ],
            }
            enc = srv._encode_from_openai_payload(tbl, dec, comp_maps)
            feed = enc["feed"]
            self.assertEqual(feed["seat_floats"].shape, (1, 8, 28))
            self.assertEqual(feed["opt_floats"].shape, (1, 48, 8))
            self.assertEqual(feed["pair_floats"].shape, (1, 8, 8, 10))
            self.assertEqual(feed["global_feats"][0, 13], 1.0)
            st, _, raw = _asgi_request("POST", "/decide", json_body={"table": tbl, "decision": dec})
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertIn(body["choice"], ("card:10", "end"))

    def test_admin_endpoints_require_token(self) -> None:
        token = {"Authorization": "Bearer test-admin-token"}
        # Without a token header: 401 on all three management endpoints.
        for method, path in (
            ("GET", "/online/stats"),
            ("POST", "/online/flush/identity"),
            ("POST", "/admin/reload/identity"),
        ):
            st, _, _ = _asgi_request(method, path, json_body={} if method == "POST" else None)
            self.assertEqual(st, 401, f"{method} {path}")
        # Wrong token: 403.
        wrong = {"Authorization": "Bearer nope"}
        for method, path in (
            ("GET", "/online/stats"),
            ("POST", "/online/flush/identity"),
            ("POST", "/admin/reload/identity"),
        ):
            st, _, _ = _asgi_request(method, path, json_body={} if method == "POST" else None, headers=wrong)
            self.assertEqual(st, 403, f"{method} {path}")
        # Correct token: stats works.
        st, _, raw = _asgi_request("GET", "/online/stats", headers=token)
        self.assertEqual(st, 200)
        body = json.loads(raw)
        self.assertFalse(body["enabled"])
        # Correct token: flush works (returns ok:False without a base ckpt, but HTTP 200).
        st, _, raw = _asgi_request("POST", "/online/flush/identity", json_body={}, headers=token)
        self.assertEqual(st, 200)
        self.assertIn("ok", json.loads(raw))
        # Correct token: reload loads the shipped identity ONNX.
        st, _, raw = _asgi_request("POST", "/admin/reload/identity", json_body={}, headers=token)
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(raw)["ok"])

    def test_online_learning_disabled_by_default(self) -> None:
        import subprocess

        code = (
            "import sys; sys.path.insert(0, r'" + str(AI_DIR / "serve") + "'); "
            "from online_learner import LiveOnlineLearner; "
            "learner = LiveOnlineLearner(on_swap=lambda k, s: None); "
            "print(learner.stats()['enabled'])"
        )
        env = {k: v for k, v in os.environ.items() if k != "INK_ONLINE_ENABLED"}
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(AI_DIR),
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main(verbosity=2)
