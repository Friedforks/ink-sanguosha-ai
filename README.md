# Ink Sanguosha AI (`ink-sanguosha-ai`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%3C1ms-5C2D91.svg)](https://onnxruntime.ai/)
[![Main Game Repo](https://img.shields.io/badge/Game%20Repo-Friedforks%2Fink--sanguosha-a44031.svg)](https://github.com/Friedforks/ink-sanguosha)

自研《[墨阵 · 三国杀（Ink Sanguosha）](https://github.com/Friedforks/ink-sanguosha)》**全 7 模式深度强化学习 AI 训练框架与 ONNX 毫秒级在线推理引擎（v3）**。

本仓库内置 **全 7 套已训练好的生产级 v3 ONNX 模型**（纯标准身份、经典五人身份、八人军争、经典国战双将、单挑擂台 1v1、欢乐成双 2v2、统率三军 3v3），开箱即可作为 `ink-sanguosha` 自托管 Go/TS 牌桌的本地 RL AI 服务（`localrl`）或云端 OpenAI 兼容对手接入运行，同时也直接赋能游戏客户端「演武残局」浏览器 WASM 本地推理，并支持单卡全 7 模式一键训练与后台在线持续学习。

---

## 核心特性

- **100% 纯神经网络 RL 决策**：不依赖任何硬编码“防误伤”规则覆盖或脚本兜底逻辑，选将、出牌、响应、目标选择均由 `InkTransformerNet v3` 端到端评分输出。
- **不完整信息零泄漏（Strict Imperfect Information）**：仿真器与特征工程严格提取当前席位合法可见状态（其中 `2v2`/`3v3` 依法公开队友手牌与统帅身份，1v1 隐藏敌方未上阵将池，国战仅在首亮后公开阵营）；全知状态与真实身份仅在训练期供中心化 Critic（CTDE）与身份/势力信念监督头使用，导出 ONNX 时完全剥离。
- **全 7 模式自动路由与多池选将批处理**：
  - `standard`：纯标准 5 人身份（`ink_policy_standard.onnx`，108 牌堆 + 标准词表）
  - `identity`：经典 5 人身份（`ink_policy.onnx`，139 武将词表）
  - `military8`：八人军争篇（`ink_policy_military8.onnx`，全武将池 + 160 张军争牌）
  - `kingdoms`：经典国战双将暗置模式（`ink_policy_kingdoms.onnx`，主副双将编码 + 61 国战武将词表）
  - `duel1v1`：单挑擂台 1v1（`ink_policy_duel1v1.onnx`，轮选十将 + 备选余将编码）
  - `team2v2`：欢乐成双 2v2（`ink_policy_team2v2.onnx`，队友可见手牌联合编码）
  - `team3v3`：统率三军 3v3（`ink_policy_team3v3.onnx`，主帅/前锋阵位 + 本轮已行动状态）
  - 自由选将与轮选池支持动态 Batch 并发打分，并通过温度采样避免千篇一律选将。
- **零延迟影响后台在线持续学习（Live Continual Learning）**：`LiveOnlineLearner` 在推理服务后台线程记录真实对局轨迹，结合稠密体力/手牌/防死循环奖励与终局胜负，执行带 KL 散度锚定与安全门控（`max_kl_gate = 0.12`）的微步 PPO 更新，通过原子导出与热替换（Atomic Swap）无停机更新内存 ONNX 会话。
- **推理服务完全独立**：仅运行 ONNX 推理服务端（`serve/` + `checkpoints/`）无需安装 Node.js 或克隆主游戏仓库；若需重新采集训练数据或启动多进程仿真训练，则以只读方式复用同级目录下的 [`../ink-sanguosha`](https://github.com/Friedforks/ink-sanguosha) TypeScript 引擎，**零修改主游戏引擎源码**。

---

## 模型架构（`InkTransformerNet v3`）

网络代码位于 [`py/model.py`](py/model.py)，核心超参数为 `d_model = 256`、`nhead = 8`、`num_layers = 4`（前馈维度 `512`，Pre-LayerNorm + GELU），并在 v3 中引入 **Candidate Cross-Attention（`cand_attn=True`）**：候选动作编码同时融合 `hand_ctx` 手牌语义上下文，并通过带安全掩码的单层 Transformer Encoder 在全部合法选项间做关系对比打分（如多张「杀」/锦囊与不同目标的优先次序）。总参数量约 **376 万**，导出 ONNX Actor（剥离 Critic 后）约 **13.3 MB**：

```mermaid
flowchart TD
    E["Event Chronology<br/>event_ints (B, 48, 6)"] --> EG["Event Proj + GRU(128)"]
    EG --> EVG["ev_global -> GLOBAL Token"]
    EG --> SA["Per-Seat From/To Aggregator (B, 8, 48)"]

    H["Own Hand Cards<br/>hand_ints (B, 16, 4)"] --> HA["Hand MLP + Attention Pooling -> hand_ctx"] --> EVG
    G["Global Features (B, 40)"] --> GT["Global Token Projection"]
    EVG --> GT

    S["Seat Observations<br/>hero [+deputy], faction, vis_role,<br/>equip/judge, seat_floats, rel_seat"] --> SP["Seat Projection"]
    SA --> SP

    GT --> TR["Seat-Aware Transformer Encoder<br/>4 Layers · d=256 · 8 Heads<br/>Tokens: [GLOBAL, SEAT_0..SEAT_7]"]
    SP --> TR

    TR --> BEL["Role-Belief Head<br/>P(主公 / 忠臣 / 反贼 / 内奸) per seat"]
    TR --> CE["Candidate Feature Concat<br/>opt_ints + opt_floats(8) + global_h + self_h + hand_ctx + target_h + target_belief"]
    HA --> CE
    BEL --> CE
    CE --> CA["Candidate Cross-Attention Encoder (v3)<br/>TransformerEncoderLayer(256, 4 heads)"] --> CAN["Option Logits (B, 32)"]

    TR -. "训练期特权输入 (CTDE)" .-> CR["Asymmetric Centralized Critic<br/>omni_seat_floats (B, 8, 12)"]
    CR -. "导出 ONNX 时剥离" .-> V["State Value V(s)"]
```

### 特征与张量规格（v3 Observation & Vocab Spec）

| 路由模式 | 张量键 | 形状 | 说明 | 词表规模 |
| --- | --- | --- | --- | --- |
| `standard` / `identity` / `military8` | `global_feats` | `[B, 40]` | 轮次、阶段、牌堆/弃牌堆、结算中牌与环境标量 | `numHeroes = 139`, `numCards = 50` |
| | `seat_ints` | `[B, 8, 9]` | 相对座次旋转后武将 ID、公开势力/身份、6 格装备与判定牌 | `numSymbols = 407`, `numFactions = 6` |
| | `seat_floats` | `[B, 8, 16]` | 存活标记、体力/上限归一化、手牌数、翻面/横置等状态 | `numRoles = 4`, `numSuits = 5` |
| | `hand_ints` | `[B, 16, 4]` | 己方手牌（牌名、牌类、花色、点数） | `numCardTypes = 8`, `numPrompts = 19` |
| | `event_ints` | `[B, 48, 6]` | 最近 48 步时序公开事件（类型、源席、目标席、符号、阶段、数值） | `numEventTypes = 11`, `numEventStages = 8` |
| | `opt_ints` / `opt_floats` | `[B, 32, 7]` / `[B, 32, 8]` | 动态合法候选动作编码 + **8 维动作语义标量**（合法、保守、进攻、防御、己方、敌方、残血/主帅、自救/珠联/明将池） | `numPrefixes = 32` |
| | `omni_seat_floats`（仅训练） | `[B, 8, 12]` | Critic 使用的全局全知席位状态（ONNX 不包含） | — |
| `kingdoms`（国战双将） | `seat_ints` / `seat_floats` | `[B, 8, 10]` / `[B, 8, 20]` | 在上述基础上增加**副将槽位**与双将暗置/明置/已知敌友特征 | `numHeroes = 61`, `numSymbols = 203`, `numPrefixes = 40` |
| `duel1v1` / `team2v2` / `team3v3`（竞技模式） | `seat_floats` / `opt_floats` | `[B, 8, 24]` / `[B, 32, 8]` | 扩展队伍阵营、主帅标记、本轮已行动、1v1 备选将数及 `2v2`/`3v3` **队友手牌结构统计** | `vocab_competitive.json`（`numPrefixes = 32`） |

---

## 三阶段训练与持续学习流水线

1. **Stage 0 — 启发式采集与行为克隆冷启动（[`ts/collect-bc.ts`](ts/collect-bc.ts) + [`py/train_bc.py`](py/train_bc.py)）**
   - 直接调用原生 TS 引擎与强规则启发式基线（[`ts/heuristic.ts`](ts/heuristic.ts)）高速采集样本。
   - 多任务联合监督损失：`loss = act_loss + 0.5 * belief_loss + 0.5 * val_loss`（动作交叉熵 + 隐藏身份信念预测 + 价值回归），采用 AdamW 与余弦退火学习率。
2. **Stage 1 & 2 — 多智能体 PPO + PFSP 自博弈（[`py/train_ppo.py`](py/train_ppo.py)）**
   - 通过二进制管道驱动多进程 Node.js `sim-worker` 向量池（`VectorSimPool`），按席位时序拼接独立决策轨迹（`SeatTrajectory`）计算 GAE（`gamma = 0.99`, `gae_lambda = 0.95`）。
   - 三路混合并发训练池：**50% 纯自博弈 + 25% PFSP（Prioritized Fictitious Self-Play）历史联赛快照 + 25% 启发式基线锚定**，防止策略循环或退化。
   - 关键参数：`clip_eps = 0.15`、`belief_coef = 0.45`、`value_coef = 0.65`、`critic_warmup = 3`、`shaping_anneal` 奖励塑形退火。
3. **Stage 3 — 在线微调（默认关闭）与离线晋升门禁（[`serve/online_learner.py`](serve/online_learner.py) + [`py/promote_checkpoint.py`](py/promote_checkpoint.py)）**
   - 生产环境**默认关闭**（`INK_ONLINE_ENABLED=0`）：未经离线验证的在线微步更新可能使策略漂移（卖血将、内奸收益被血量差奖励误导）。
   - 默认只以脱敏轨迹日志（`INK_TRAJECTORY_LOG=1`，[`serve/trajectory_log.py`](serve/trajectory_log.py)）异步落盘高质量样本，供离线批处理微调使用。
   - 需要换装新模型时，先离线用 `py/promote_checkpoint.py` 跑 `eval_arena` 固定基准评测，通过不退化门禁（vs Heuristic 不低于基线 −3%、vs Random ≥ 50%）后才导出 ONNX 并携带 `INK_ADMIN_TOKEN` 调用 `POST /admin/reload/{route}` 原子热替换。
   - 确需实时在线学习时显式设置 `INK_ONLINE_ENABLED=1`（KL 锚定微步 PPO + `max_kl_gate` 硬门依然生效）。

---

## 预训练模型与评测数据（v3 全 7 模式）

以下权重已随本仓库发布在 [`checkpoints/`](checkpoints/) 目录，评测指标来自 [`checkpoints/v3_summary.json`](checkpoints/v3_summary.json)（每个模式 200 局对战升级版 Heuristic v2 与 150 局对战随机基线），CPU 推理延迟在本机 2 线程 ONNX Runtime `CPUExecutionProvider` 实测（单步均低于 `1.3 ms`）：

| 路由 | 模型文件 | 体积 / 参数 | PPO 训练轮数 | vs Random 胜率 | vs Heuristic v2 胜率 | 实测 CPU 推理延迟 |
| --- | --- | --- | --- | --- | --- | --- |
| 纯标准五人身份 | `checkpoints/ink_policy_standard.onnx` | 13.30 MB / 3.76M | 160 Updates | **79.3%** | **44.0%** | `b=1`: **1.26 ms** / `b=5`: **3.33 ms** |
| 经典五人身份 | `checkpoints/ink_policy.onnx` | 13.30 MB / 3.76M | 280 Best (320 · 全 138 将均衡) | **72.0%** | **46.0%** | `b=1`: **1.21 ms** / `b=5`: **3.54 ms** |
| 八人军争 | `checkpoints/ink_policy_military8.onnx` | 13.30 MB / 3.76M | 70 Best (140) | **60.7%** | **60.5%** | `b=1`: **1.22 ms** / `b=5`: **3.12 ms** |
| 经典国战双将 | `checkpoints/ink_policy_kingdoms.onnx` | 13.32 MB / 3.77M | 180 Updates | **79.3%** | **38.0%** | `b=1`: **1.22 ms** / `b=5`: **3.60 ms** |
| 单挑擂台 (1v1) | `checkpoints/ink_policy_duel1v1.onnx` | 13.31 MB / 3.77M | 160 Updates | **100.0%** | **52.0%** | `b=1`: **0.97 ms** / `b=5`: **3.32 ms** |
| 欢乐成双 (2v2) | `checkpoints/ink_policy_team2v2.onnx` | 13.31 MB / 3.77M | 120 Best (160) | **99.3%** | **46.5%** | `b=1`: **1.19 ms** / `b=5`: **3.51 ms** |
| 统率三军 (3v3) | `checkpoints/ink_policy_team3v3.onnx` | 13.31 MB / 3.77M | 40 Best (160) | **99.3%** | **57.0%** | `b=1`: **0.93 ms** / `b=5`: **3.57 ms** |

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
| `GET /` / `GET /health` | 健康检查 | 返回全 7 路由模型加载状态（`standard` / `identity` / `military8` / `kingdoms` / `duel1v1` / `team2v2` / `team3v3`）与在线学习实时统计 |
| `POST /decide` | 主推理接口 | 支持 **结构化牌局包** `{"table": {...}, "decision": {...}, "correction": ...}`（自动路由全部 7 个模式并触发可选在线记录，返回 `{"choice", "route", "latencyMs"}`）；同时兼容 **原始张量包** `DecideRequest` |
| `POST /v1/chat/completions`<br/>`POST /chat/completions` | OpenAI 兼容接口 | 读取最后一条 `user` JSON 中的 `table` 与 `decision`，返回 `{"choice": "<id>"}`（普通桌聊请求返回 `{"speak": false}` 避免报错） |
| `GET /online/stats` | 在线学习监控（**需鉴权**） | 返回各路由缓存样本数、已应用更新次数、最近一次 KL 与 Loss |
| `POST /online/flush/{route_key}` | 手动触发在线更新（**需鉴权**） | 立即结算指定路由的活跃轨迹并执行 KL 锚定微调更新 |
| `POST /admin/reload/{route_key}` | 热重载 ONNX（**需鉴权**） | 无停机重新从磁盘加载指定路由的 `.onnx` 模型 |

以上三个管理端点要求请求头携带 `Authorization: Bearer <INK_ADMIN_TOKEN>`（常量时间比较）；未配置令牌时返回 503，未携带返回 401，令牌错误返回 403。这些端点经公网隧道可达，不能依赖来源 IP 防护。

### 环境变量

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `INK_ONNX_PATH` | `checkpoints/ink_policy.onnx` | 默认经典身份模式 ONNX 路径；同目录下自动加载其余 6 个模式专属 `.onnx` 模型 |
| `INK_ONLINE_ENABLED` | `0` | 生产默认关闭在线持续学习；显式设为 `1` 才启用（纯只读推理与脱敏轨迹记录不受影响） |
| `INK_ONLINE_MIN_STEPS` | `64` | 启用在线学习时，触发一次后台微步 PPO 更新所需的新增有效决策步数 |
| `INK_ONLINE_DEVICE` | `auto` | 在线微调计算设备（`auto` 优先 CUDA，可设为 `cpu` 避免显存抢占） |
| `INK_ADMIN_TOKEN` | 空 | `/online/stats`、`/online/flush/*`、`/admin/reload/*` 的 Bearer 管理令牌；未配置时这些端点返回 503 |
| `INK_TRAJECTORY_LOG` | `0` | 设为 `1` 后以脱敏 JSONL 异步记录每步决策（无名字/聊天/密钥），路径可用 `INK_TRAJECTORY_PATH` 指定 |

---

## 训练复现与测试命令

以下训练/TS 测试命令需将本仓库与主游戏仓库 [`ink-sanguosha`](https://github.com/Friedforks/ink-sanguosha) 置于同一父目录（例如 `outputs/ink-sanguosha` 与 `outputs/ink-sanguosha-ai`），并在**父目录**执行：

```powershell
# 1. 运行 TS 特征提取、HeroBalancer 均衡覆写与防信息泄漏单元测试
node --import ./ink-sanguosha/node_modules/tsx/dist/loader.mjs --test ink-sanguosha-ai/ts/featurizer.test.ts

# 2. 运行 PyTorch 模型前向/梯度与 ONNX 导出数值对齐测试
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\test_model.py

# 3. 运行推理服务 & LiveOnlineLearner 自动化测试（7 项单元测试，覆盖全 7 模式）
.\ink-sanguosha-ai\.venv\Scripts\python.exe -m unittest discover -s ink-sanguosha-ai\tests -v

# 4. 一键完成全 7 模式词汇表导出、BC 采集与预训练、PPO 自博弈、评测及 ONNX 导出
.\ink-sanguosha-ai\.venv\Scripts\python.exe -u ink-sanguosha-ai\py\train_all_modes.py --modes duel1v1,team2v2,team3v3,kingdoms,standard,identity,military8

# 5. 或单独执行某个模式的 Stage 0–2 流程：
node --import ./ink-sanguosha/node_modules/tsx/dist/loader.mjs ink-sanguosha-ai/ts/collect-bc.ts --mode duel1v1 --players 2 --ruleset standard --games 2400
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\train_bc.py --epochs 8 --belief-coef 0.0
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\train_ppo.py --init-from ink-sanguosha-ai/checkpoints/bc_latest.pt --mode duel1v1 --players 2 --updates 160 --workers 12 --envs-per-worker 24
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\eval_arena.py --ckpt ink-sanguosha-ai/checkpoints/ppo_best.pt --mode duel1v1 --players 2 --games 200
.\ink-sanguosha-ai\.venv\Scripts\python.exe ink-sanguosha-ai\py\export_onnx.py --ckpt ink-sanguosha-ai/checkpoints/ppo_best.pt --out ink-sanguosha-ai/checkpoints/ink_policy_duel1v1.onnx
```

> 注：`serve/online_learner.py` 的在线微调会加载各自模式对应的 PyTorch Checkpoint（`checkpoints/v4_{mode}/ppo_best.pt`，回退 `v3_{mode}/ppo_best.pt`）。若未保留训练期的 `.pt` 权重，推理仍可直接使用 `.onnx` 正常工作；生产默认 `INK_ONLINE_ENABLED=0`，无需微调线程。

---

## 目录结构

```text
ink-sanguosha-ai/
├── checkpoints/                # 全 7 套生产级 v3 ONNX 模型与词表映射文件（~93 MB）
│   ├── ink_policy.onnx         # 经典五人身份策略模型
│   ├── ink_policy_standard.onnx # 纯标准五人身份策略模型
│   ├── ink_policy_military8.onnx # 八人军争策略模型
│   ├── ink_policy_kingdoms.onnx  # 经典国战双将策略模型
│   ├── ink_policy_duel1v1.onnx   # 单挑擂台 1v1 策略模型
│   ├── ink_policy_team2v2.onnx   # 欢乐成双 2v2 策略模型
│   ├── ink_policy_team3v3.onnx   # 统率三军 3v3 策略模型
│   ├── v3_summary.json           # 7 模式 v3 评测与推理延迟汇总
│   └── vocab*.json               # standard / kingdoms / competitive 词表与映射表
├── py/                         # PyTorch 网络定义、BC/PPO-PFSP 训练、评测与 ONNX 导出
│   ├── model.py                # InkTransformerNet v3 (cand_attn) 与 ActorOnnxWrapper
│   ├── train_all_modes.py      # 全 7 模式串联采集、训练、评测与导出流水线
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
