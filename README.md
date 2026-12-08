# Ink Sanguosha AI (`ink-sanguosha-ai`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%3C1ms-5C2D91.svg)](https://onnxruntime.ai/)
[![Main Game Repo](https://img.shields.io/badge/Game%20Repo-Friedforks%2Fink--sanguosha-a44031.svg)](https://github.com/Friedforks/ink-sanguosha)

自研《[墨阵 · 三国杀（Ink Sanguosha）](https://github.com/Friedforks/ink-sanguosha)》**多模式深度强化学习 AI 训练框架与 ONNX 毫秒级在线推理引擎**。

本仓库内置 **三套已训练好的生产级 ONNX 模型**（五人身份、八人军争、经典国战双将），开箱即可作为 `ink-sanguosha` 自托管 Go/TS 牌桌的本地 RL AI 服务（`localrl`）或云端 OpenAI 兼容对手接入运行，支持单卡训练复现与后台在线持续学习。

---

## 核心特性

- **100% 纯神经网络 RL 决策**：不依赖任何硬编码“防误伤”规则覆盖或脚本兜底逻辑，选将、出牌、响应、目标选择均由 `InkTransformerNet` 端到端评分输出。
- **不完整信息零泄漏（Strict Imperfect Information）**：仿真器与特征工程严格通过 `view(g, seat, false)` 仅提取当前席位合法可见状态；全知状态与真实身份仅在训练期供中心化 Critic（CTDE）与身份信念监督头使用，导出 ONNX 时完全剥离。
- **三模式自动路由与 139 将批处理自由选将**：
  - `standard`：经典五人身份局（`ink_policy.onnx`，139 武将词表）
  - `military8`：八人军争篇（`ink_policy_military8.onnx`，≥6 人身份/军争自动路由）
  - `kingdoms`：经典国战双将暗置模式（`ink_policy_kingdoms.onnx`，支持主副双将编码与 61 国战武将词表）
  - 自由选将支持动态 Batch 一次性对百余名候选武将并发打分，并通过温度采样避免千篇一律选将。
- **零延迟影响后台在线持续学习（Live Continual Learning）**：`LiveOnlineLearner` 在推理服务后台线程记录真实对局轨迹，结合稠密体力/手牌/防死循环奖励与终局胜负，执行带 KL 散度锚定与安全门控（`max_kl_gate = 0.12`）的微步 PPO 更新，通过原子导出与热替换（Atomic Swap）无停机更新内存 ONNX 会话。
- **推理服务完全独立**：仅运行 ONNX 推理服务端（`serve/` + `checkpoints/`）无需安装 Node.js 或克隆主游戏仓库；若需重新采集训练数据或启动多进程仿真训练，则以只读方式复用同级目录下的 [`../ink-sanguosha`](https://github.com/Friedforks/ink-sanguosha) TypeScript 引擎，**零修改主游戏引擎源码**。

---

## 模型架构（`InkTransformerNet`）

网络代码位于 [`py/model.py`](py/model.py)，核心超参数为 `d_model = 256`、`nhead = 8`、`num_layers = 4`（前馈维度 `512`，Pre-LayerNorm + GELU），总参数量约 **317 万**，导出 ONNX Actor（剥离 Critic 后）约 **284 万参数 / ~11.0 MB**：

```mermaid
flowchart TD
    E["Event Chronology<br/>event_ints (B, 48, 6)"] --> EG["Event Proj + GRU(128)"]
    EG --> EVG["ev_global -> GLOBAL Token"]
    EG --> SA["Per-Seat From/To Aggregator (B, 8, 48)"]

    H["Own Hand Cards<br/>hand_ints (B, 16, 4)"] --> HA["Hand MLP + Attention Pooling"] --> EVG
    G["Global Features (B, 40)"] --> GT["Global Token Projection"]
    EVG --> GT

    S["Seat Observations<br/>hero [+deputy], faction, vis_role,<br/>equip/judge, seat_floats, rel_seat"] --> SP["Seat Projection"]
    SA --> SP

    GT --> TR["Seat-Aware Transformer Encoder<br/>4 Layers · d=256 · 8 Heads<br/>Tokens: [GLOBAL, SEAT_0..SEAT_7]"]
    SP --> TR

    TR --> BEL["Role-Belief Head<br/>P(主公 / 忠臣 / 反贼 / 内奸) per seat"]
    TR --> CAN["Candidate Action Scorer<br/>prefix, card, suit, rank, symbol, prompt,<br/>global_h, self_h, target_seat_h, target_belief"]
    BEL --> CAN

    TR -. "训练期特权输入 (CTDE)" .-> CR["Asymmetric Centralized Critic<br/>omni_seat_floats (B, 8, 12)"]
    CR -. "导出 ONNX 时剥离" .-> V["State Value V(s)"]
```

### 特征与张量规格（Observation & Vocab Spec）

| 路由模式 | 张量键 | 形状 | 说明 | 词表规模 |
| --- | --- | --- | --- | --- |
| `standard` / `military8` | `global_feats` | `[B, 40]` | 轮次、阶段、牌堆/弃牌堆、结算中牌与环境标量 | `numHeroes = 139`, `numCards = 50` |
| | `seat_ints` | `[B, 8, 9]` | 相对座次旋转后武将 ID、公开势力/身份、6 格装备与判定牌 | `numSymbols = 407`, `numFactions = 6` |
| | `seat_floats` | `[B, 8, 16]` | 存活标记、体力/上限归一化、手牌数、翻面/横置等状态 | `numRoles = 4`, `numSuits = 5` |
| | `hand_ints` | `[B, 16, 4]` | 己方手牌（牌名、牌类、花色、点数） | `numCardTypes = 8`, `numPrompts = 19` |
| | `event_ints` | `[B, 48, 6]` | 最近 48 步时序公开事件（类型、源席、目标席、符号、阶段、数值） | `numEventTypes = 11`, `numEventStages = 8` |
| | `opt_ints` / `opt_floats` | `[B, 32, 7]` / `[B, 32, 4]` | 动态合法候选动作编码（前缀、关联牌、目标席位、提示词等） | `numPrefixes = 28` |
| | `omni_seat_floats`（仅训练） | `[B, 8, 12]` | Critic 使用的全局全知席位状态（ONNX 不包含） | — |
| `kingdoms`（国战双将） | `seat_ints` / `seat_floats` | `[B, 8, 10]` / `[B, 8, 20]` | 在上述基础上增加**副将槽位**与双将暗置/明置/珠联璧合等特征 | `numHeroes = 61`, `numSymbols = 203`, `numPrefixes = 36` |

---

## 三阶段训练与持续学习流水线

1. **Stage 0 — 启发式采集与行为克隆冷启动（[`ts/collect-bc.ts`](ts/collect-bc.ts) + [`py/train_bc.py`](py/train_bc.py)）**
   - 直接调用原生 TS 引擎与强规则启发式基线（[`ts/heuristic.ts`](ts/heuristic.ts)）高速采集样本。
   - 多任务联合监督损失：`loss = act_loss + 0.5 * belief_loss + 0.5 * val_loss`（动作交叉熵 + 隐藏身份信念预测 + 价值回归），采用 AdamW 与余弦退火学习率。
2. **Stage 1 & 2 — 多智能体 PPO + PFSP 自博弈（[`py/train_ppo.py`](py/train_ppo.py)）**
   - 通过二进制管道驱动多进程 Node.js `sim-worker` 向量池（`VectorSimPool`），按席位时序拼接独立决策轨迹（`SeatTrajectory`）计算 GAE（`gamma = 0.99`, `gae_lambda = 0.95`）。
   - 三路混合并发训练池：**50% 纯自博弈 + 25% PFSP（Prioritized Fictitious Self-Play）历史联赛快照 + 25% 启发式基线锚定**，防止策略循环或退化。
   - 关键参数：`clip_eps = 0.15`、`belief_coef = 0.45`、`value_coef = 0.65`、`critic_warmup = 3`、`shaping_anneal` 奖励塑形退火。
3. **Stage 3 — 线上 KL 锚定持续微调（[`serve/online_learner.py`](serve/online_learner.py)）**
   - 默认开启（`INK_ONLINE_ENABLED=1`），在玩家/AI 实战过程中零阻塞采集步级交互。
   - 构造稠密即时奖励（`0.16 * Δenemy_hp - 0.16 * Δally_hp + 0.08 * Δmy_hp + 0.02 * Δhand`，纠错/死循环惩罚）+ 终局胜负回报，混入历史 Replay 抗遗忘。
   - 执行保底截断 PPO + 基准参考网络 KL 惩罚（`lr = 1.5e-5`, `kl_coef = 0.30`）；仅当 `kl <= 0.12` 且 ONNX 数值校验通过后，才原子替换磁盘与内存推理会话。

---

## 预训练模型与评测数据

以下权重已随本仓库发布在 [`checkpoints/`](checkpoints/) 目录，评测指标来自仓库内 TensorBoard 训练日志（`runs/`），推理延迟在本机 CPU（2 线程 ONNX Runtime `CPUExecutionProvider`）实测：

| 路由 | 模型文件 | 体积 / 参数 | PPO 训练步数 | vs Random 峰值胜率 | vs Heuristic 峰值胜率 | 隐藏身份预测准确度 | 实测 CPU 推理延迟 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 经典五人身份 | `checkpoints/ink_policy.onnx` | 11.01 MB / 2.84M | 350 Updates (PFSP) | **78.7%** | **50.0%** | **62.1%**（训练期 91.3%） | `b=1`: **0.63 ms** / `b=5`: **1.75 ms** |
| 八人军争 | `checkpoints/ink_policy_military8.onnx` | 11.01 MB / 2.84M | 120 Updates | **72.7%** | **53.1%** | **58.7%**（训练期 88.9%） | `b=1`: **0.63 ms** / `b=5`: **1.58 ms** |
| 经典国战双将 | `checkpoints/ink_policy_kingdoms.onnx` | 11.02 MB / 2.84M | 120 Updates | **65.3%** | **35.5%** | **31.2%**（训练期 51.6%） | `b=1`: **0.65 ms** / `b=5`: **1.67 ms** |

---

## 快速启动（仅推理服务）

### 1. 安装依赖并启动服务

```powershell
# 创建虚拟环境并安装依赖（若仅做 CPU 推理，可将 requirements.txt 中的 torch 替换为 CPU 版）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 启动 FastAPI + ONNXRuntime 推理服务（默认端口 8788）
.\.venv\Scripts\uvicorn.exe server:app --app-dir serve --host 127.0.0.1 --port 8788
```

Windows 下也提供了 [`start-ai-server.ps1`](start-ai-server.ps1) 与公网隧道辅助脚本 [`start-public-ai.ps1`](start-public-ai.ps1) / [`start-go-public.ps1`](start-go-public.ps1)。

### 2. 对接 `ink-sanguosha` 牌桌

- **对接 Go 自托管后端（推荐，`localrl` 原生接口）**：启动 Go 后端前设置环境变量：
  ```powershell
  $env:INK_LOCAL_RL_URL = "http://127.0.0.1:8788/decide"
  ```
  在牌桌房间中即可直接添加自研 RL AI 席位或点击「一键补满自研 AI」。
- **对接在线网页版（「自定义兼容服务」）**：将 `8788` 端口通过 HTTPS 反向代理或隧道暴露后，在房间席位选择 **接入模型 → 自定义兼容服务**：
  - **API 地址**：`https://<你的公网域名>/v1`
  - **模型 ID**：`ink-rl-v2`（Key 填写任意非空占位符即可）

---

## HTTP API 参考与环境变量

### API 端点

| 方法与路径 | 用途 | 请求体 / 返回说明 |
| --- | --- | --- |
| `GET /` / `GET /health` | 健康检查 | 返回模型加载状态（`standard` / `military8` / `kingdoms`）与在线学习实时统计 |
| `POST /decide` | 主推理接口 | 支持 **结构化牌局包** `{"table": {...}, "decision": {...}, "correction": ...}`（自动路由三模式并触发可选在线记录，返回 `{"choice", "route", "latencyMs"}`）；同时兼容 **原始张量包** `DecideRequest`（返回 `choice`, `optionIndex`, `confidence`, `roleBeliefs`, `latencyMs`） |
| `POST /v1/chat/completions`<br/>`POST /chat/completions` | OpenAI 兼容接口 | 读取最后一条 `user` JSON 中的 `table` 与 `decision`，返回 `{"choice": "<id>"}`（普通桌聊请求返回 `{"speak": false}` 避免报错） |
| `GET /online/stats` | 在线学习监控 | 返回各路由缓存样本数、已应用更新次数、最近一次 KL 与 Loss |
| `POST /online/flush/{route_key}` | 手动触发在线更新 | 立即结算指定路由（`standard` / `military8` / `kingdoms`）的活跃轨迹并执行微调更新 |
| `POST /admin/reload/{route_key}` | 热重载 ONNX | 无停机重新从磁盘加载指定路由的 `.onnx` 模型 |

### 环境变量

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `INK_ONNX_PATH` | `checkpoints/ink_policy.onnx` | 默认标准模式 ONNX 路径；同目录下自动发现 `ink_policy_military8.onnx` 与 `ink_policy_kingdoms.onnx` |
| `INK_ONLINE_ENABLED` | `1` | 设为 `0` 可关闭后台在线持续学习线程（纯只读推理） |
| `INK_ONLINE_MIN_STEPS` | `32` | 触发一次后台微步 PPO 更新所需的新增有效决策步数 |
| `INK_ONLINE_DEVICE` | `auto` | 在线微调计算设备（`auto` 优先 CUDA，可设为 `cpu` 避免显存抢占） |

---

## 训练复现与测试命令

以下训练/TS 测试命令需将本仓库与主游戏仓库 [`ink-sanguosha`](https://github.com/Friedforks/ink-sanguosha) 置于同一父目录（例如 `outputs/ink-sanguosha` 与 `outputs/ink-sanguosha-ai`），并在**父目录**执行：

```powershell
# 1. 运行 TS 特征提取与防信息泄漏单元测试
node --import ./ink-sanguosha/node_modules/tsx/dist/loader.mjs --test ink-sanguosha-ai/ts/featurizer.test.ts

# 2. 运行 PyTorch 模型前向/梯度与 ONNX 导出数值对齐测试
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\test_model.py

# 3. 运行推理服务 & LiveOnlineLearner 自动化测试（6 项单元测试）
.\ink-sanguosha-ai\.venv\Scripts\python.exe -m unittest discover -s ink-sanguosha-ai\tests -v

# 4. Stage 0：采集启发式行为克隆数据集并冷启动预训练
node --import ./ink-sanguosha/node_modules/tsx/dist/loader.mjs ink-sanguosha-ai/ts/collect-bc.ts --games 4000 --players 5 --ruleset standard
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\train_bc.py --epochs 8

# 5. Stage 1 & 2：启动多进程 PPO + PFSP 自博弈强化学习
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\train_ppo.py --init-from ink-sanguosha-ai/checkpoints/bc_latest.pt --updates 350 --workers 12 --envs-per-worker 24

# 6. 离线锦标赛评测 & 导出生产 ONNX
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\eval_arena.py --ckpt ink-sanguosha-ai/checkpoints/ppo_best.pt --games 200
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\export_onnx.py --ckpt ink-sanguosha-ai/checkpoints/ppo_best.pt --out ink-sanguosha-ai/checkpoints/ink_policy.onnx
```

> 注：`serve/online_learner.py` 的在线微调会加载各自模式对应的 PyTorch Checkpoint（`checkpoints/{v2,military8,kingdoms}/ppo_best.pt`）。若未保留训练期的 `.pt` 权重，推理仍可直接使用 `.onnx` 正常工作，或将 `INK_ONLINE_ENABLED=0` 关闭微调线程。

---

## 目录结构

```text
ink-sanguosha-ai/
├── checkpoints/                # 3 套生产级 ONNX 模型与词表映射文件（~33 MB）
│   ├── ink_policy.onnx         # 经典五人身份策略模型
│   ├── ink_policy_military8.onnx # 八人军争策略模型
│   ├── ink_policy_kingdoms.onnx  # 经典国战双将策略模型
│   └── vocab*.json             # 张量维度与卡牌/武将/技能映射表
├── py/                         # PyTorch 网络定义、BC/PPO-PFSP 训练、评测与 ONNX 导出
│   ├── model.py                # InkTransformerNet 与 ActorOnnxWrapper
│   ├── train_bc.py             # Stage 0 行为克隆 + 信念/价值冷启动
│   ├── train_ppo.py            # Stage 1–2 多进程 PPO + PFSP 联赛自博弈
│   ├── eval_arena.py           # 自动化锦标赛评测脚本
│   ├── export_onnx.py          # Actor ONNX 导出与 CPU 延迟/精度校验
│   ├── env_client.py           # Node.js 向量仿真池二进制管道客户端
│   └── test_model.py           # 网络与 ONNX 导出单元测试
├── serve/                      # 生产级推理与在线学习服务端
│   ├── server.py               # FastAPI（/decide + /v1/chat/completions + /health）
│   └── online_learner.py       # KL 锚定后台在线持续学习与 ONNX 原子热替换
├── ts/                         # TypeScript 引擎桥接、零泄漏特征工程与高吞吐仿真
│   ├── vocab.ts                # 从主引擎自动导出武将/卡牌/技能词表
│   ├── featurizer.ts           # 合法视角编码、相对座次旋转与特权Critic特征
│   ├── heuristic.ts            # 强规则启发式基线对手
│   ├── sim-worker.ts           # 多环境并发仿真 Worker
│   ├── collect-bc.ts           # BC 数据高速采集器
│   └── featurizer.test.ts      # 特征工程与零泄漏单元测试
├── tests/                      # 服务端与在线学习自动化测试
│   └── test_server_and_online.py
├── start-ai-server.ps1         # 本地 ONNX 服务一键启动脚本
├── start-public-ai.ps1         # AI 服务 + Cloudflare HTTPS 隧道脚本
├── start-go-public.ps1         # 联调启动 AI + Go 后端 + 公网隧道脚本
├── requirements.txt
├── package.json
└── LICENSE                     # MIT License
```

---

## 开源协议

本项目基于 **MIT License** 开源，详见 [LICENSE](LICENSE)。主游戏规则引擎与前后端平台 [`Friedforks/ink-sanguosha`](https://github.com/Friedforks/ink-sanguosha) 遵循 AGPL-3.0 协议。
