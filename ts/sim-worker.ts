import type { Ruleset } from '../../ink-sanguosha/game/catalog';
import { kingdomHero } from '../../ink-sanguosha/game/kingdoms-catalog';
import type { TableMode } from '../../ink-sanguosha/game/room-rules';
import { act, createGame } from '../../ink-sanguosha/game/engine';
import type { Game } from '../../ink-sanguosha/game/types';
import {
  allocBatchBuffers,
  competitiveWinReward,
  encodeAnyDecisionInto,
  kingdomWinReward,
  roleWinReward,
  type BinaryBatchBuffers,
} from './featurizer';
import { chooseHeuristicOption } from './heuristic';
import { HeroBalancer, isHeroPickDecision } from './hero-balancer';
import { isCompetitiveMode, vocabSpecForMode } from './vocab';

type SeatPolicy = 'rl' | 'opp' | 'heuristic' | 'random';

interface EnvSlot {
  id: number;
  game: Game;
  policies: SeatPolicy[];
  dealSeed: number;
  balancedDraft: boolean;
  steps: number;
  maxSteps: number;
  prevHp: number[];
  prevReserves: number[];
  shapingWeight: number;
  pendingReward: number[];
  cancelTurn: number;
  cancelSeat: number;
  cancelHandSig: string;
  lastPlayOptId: string | null;
  blockedPlayOpts: Set<string>;
}

interface Config {
  numEnvs: number;
  numPlayers: number;
  ruleset: Ruleset | 'mixed';
  mode: TableMode;
  seedBase: number;
  shapingWeight: number;
  seatPolicies: SeatPolicy[];
  randomizePolicies: boolean;
  balancedHeroRatio: number;
  pairedDeals: boolean;
}

let cfg: Config = {
  numEnvs: 16,
  numPlayers: 5,
  ruleset: 'standard',
  mode: 'identity',
  seedBase: 1,
  shapingWeight: 0.0,
  seatPolicies: ['rl', 'rl', 'rl', 'rl', 'rl'],
  randomizePolicies: false,
  balancedHeroRatio: 0,
  pairedDeals: false,
};

let seedCounter = 1;
let epCounter = 0;
const envs: EnvSlot[] = [];
const partnerQueue = new Map<number, Array<{ seed: number; rs: Ruleset; policies: SeatPolicy[]; balancedDraft: boolean }>>();
let batchBufs: BinaryBatchBuffers = allocBatchBuffers(1, 'identity');
let heroBalancer: HeroBalancer | null = null;

const SACRIFICE_HEROES = new Set([
  '郭嘉', '界郭嘉', '曹操', '界曹操', '黄盖', '界黄盖', '荀彧',
  '司马懿', '界司马懿', '夏侯惇', '界夏侯惇', '曹冲', '神曹操',
]);

function nextSeed(): number {
  seedCounter = (Math.imul(seedCounter, 1664525) + 1013904223) >>> 0;
  return seedCounter || 1;
}

function nextRandInt(bound: number): number {
  return (((nextSeed() >>> 16) % bound) + bound) % bound;
}

function makeNames(n: number): string[] {
  return Array.from({ length: n }, (_, i) => 'P' + (i + 1));
}

function makePolicies(episodeIdx: number): SeatPolicy[] {
  const p = [...cfg.seatPolicies];
  while (p.length < cfg.numPlayers) p.push('rl');
  p.length = cfg.numPlayers;
  if (cfg.randomizePolicies) {
    if (cfg.mode === 'team2v2') {
      // Roles are [0:暖, 1:冷, 2:冷, 3:暖]; reverse() was a palindrome no-op! Swap pairs (0,1) & (2,3).
      if (episodeIdx % 2 === 1 && p.length >= 4) {
        return [p[1], p[0], p[3], p[2]];
      }
    } else if (cfg.mode === 'team3v3') {
      // Roles are [0:冷, 1:冷, 2:冷, 3:暖, 4:暖, 5:暖]; reverse() swaps Cold <-> Warm cleanly.
      if (episodeIdx % 2 === 1) {
        p.reverse();
      }
    } else {
      for (let i = p.length - 1; i > 0; i--) {
        const j = nextRandInt(i + 1);
        [p[i], p[j]] = [p[j], p[i]];
      }
    }
  }
  return p;
}

function isSameTeam(g: Game, s1: number, s2: number): boolean {
  if (isCompetitiveMode(g.mode)) {
    return g.players[s1].role === g.players[s2].role;
  }
  if (g.mode === 'kingdoms') {
    const p1 = g.players[s1], p2 = g.players[s2];
    const side1 = p1.role || (p1.kingdom ? (kingdomHero(p1.kingdom.head)?.faction ?? '') : '');
    const side2 = p2.role || (p2.kingdom ? (kingdomHero(p2.kingdom.head)?.faction ?? '') : '');
    if (!side1 || !side2 || side1.startsWith('野心家') || side2.startsWith('野心家')) return false;
    return side1 === side2;
  }
  const r1 = g.players[s1].role, r2 = g.players[s2].role;
  if ((r1 === '主公' || r1 === '忠臣') && (r2 === '主公' || r2 === '忠臣')) return true;
  if (r1 === '反贼' && r2 === '反贼') return true;
  return false;
}

function getReserves(g: Game): number[] {
  if (g.mode === 'duel1v1' && g.competition) {
    return g.players.map((_, idx) => g.competition!.lineup[idx]?.length ?? 0);
  }
  return g.players.map(() => 0);
}

function rotatePoliciesForPartner(p: SeatPolicy[]): SeatPolicy[] {
  if (cfg.mode === 'team2v2' && p.length >= 4) {
    return [p[1], p[0], p[3], p[2]];
  }
  if (cfg.mode === 'team3v3') {
    return [...p].reverse();
  }
  if (p.length <= 1) return [...p];
  const shift = Math.max(1, Math.floor(p.length / 2));
  return p.map((_, idx) => p[(idx + shift) % p.length]);
}

function createSlot(id: number): EnvSlot {
  const ep = epCounter++;
  const queued = cfg.pairedDeals ? partnerQueue.get(id)?.shift() : undefined;
  let rs: Ruleset;
  let balancedDraft: boolean;
  let dealSeed: number;
  let policies: SeatPolicy[];
  if (queued) {
    rs = queued.rs;
    balancedDraft = queued.balancedDraft;
    dealSeed = queued.seed;
    policies = queued.policies;
  } else {
    rs = cfg.ruleset === 'mixed' ? (ep % 2 === 0 ? 'all' : 'standard') : cfg.ruleset;
    balancedDraft = cfg.balancedHeroRatio > 0 && (ep % 10) < Math.round(cfg.balancedHeroRatio * 10);
    dealSeed = nextSeed();
    policies = makePolicies(ep);
    if (cfg.pairedDeals) {
      const partnerId = id ^ 1;
      if (partnerId !== id) {
        const list = partnerQueue.get(partnerId) ?? [];
        if (list.length < 4) {
          list.push({
            rs,
            balancedDraft,
            seed: dealSeed,
            policies: rotatePoliciesForPartner(policies),
          });
          partnerQueue.set(partnerId, list);
        }
      }
    }
  }
  const draftMode = balancedDraft && cfg.mode !== 'kingdoms' && !isCompetitiveMode(cfg.mode) ? 'free' : 'random';
  const g = createGame(makeNames(cfg.numPlayers), dealSeed, rs, draftMode, cfg.mode);
  const maxSteps = cfg.numPlayers >= 7 || cfg.mode === 'kingdoms' ? 2800 : cfg.mode === 'team3v3' ? 1800 : 1400;
  return {
    id,
    game: g,
    policies,
    dealSeed,
    balancedDraft,
    steps: 0,
    maxSteps,
    prevHp: g.players.map((p) => p.hp),
    prevReserves: getReserves(g),
    shapingWeight: cfg.shapingWeight,
    pendingReward: new Array<number>(cfg.numPlayers).fill(0),
    cancelTurn: -1,
    cancelSeat: -1,
    cancelHandSig: '',
    lastPlayOptId: null,
    blockedPlayOpts: new Set(),
  };
}

function applyShaping(slot: EnvSlot, actorSeat: number) {
  const g = slot.game;
  const isKg = g.mode === 'kingdoms';
  const is3v3 = g.mode === 'team3v3';
  const isDuel = g.mode === 'duel1v1';
  const actorRole = g.players[actorSeat].role;

  if (slot.shapingWeight <= 0) {
    for (let i = 0; i < g.players.length; i++) slot.prevHp[i] = g.players[i].hp;
    if (isDuel && g.competition) slot.prevReserves = getReserves(g);
    return;
  }

  if (isDuel && g.competition) {
    const curRes = getReserves(g);
    for (let i = 0; i < 2; i++) {
      const lost = slot.prevReserves[i] - curRes[i];
      if (lost > 0) {
        slot.pendingReward[actorSeat] += slot.shapingWeight * (i === actorSeat ? -0.25 : 0.25) * lost;
      }
      slot.prevReserves[i] = curRes[i];
    }
  }

  // Renegades (内奸) manage table balance rather than raw HP delta, so exempt them from naive HP shaping
  if (!isKg && !isCompetitiveMode(g.mode) && actorRole === '内奸') {
    for (let i = 0; i < g.players.length; i++) slot.prevHp[i] = g.players[i].hp;
    return;
  }

  for (let i = 0; i < g.players.length; i++) {
    const diff = g.players[i].hp - slot.prevHp[i];
    slot.prevHp[i] = g.players[i].hp;
    if (diff === 0 || i === actorSeat) continue;
    // Exempt 卖血 heroes from raw HP-drop shaping distortion
    if (diff < 0 && (SACRIFICE_HEROES.has(g.players[i].hero) || SACRIFICE_HEROES.has(g.players[actorSeat].hero))) {
      continue;
    }
    const same = isSameTeam(g, actorSeat, i);
    const cmdMult = is3v3 && (i === 1 || i === 4) ? 2.5 : 1.0;
    if (diff < 0) {
      const allyPen = isKg ? -0.10 : (actorRole === '忠臣' && g.players[i].role === '主公' ? -0.14 : -0.07) * cmdMult;
      const enemyBonus = (!isKg && actorRole === '忠臣' && g.players[i].role === '反贼' ? 0.045 : 0.03) * cmdMult;
      slot.pendingReward[actorSeat] += slot.shapingWeight * (same ? allyPen : enemyBonus) * -diff;
    } else {
      const allyHeal = (!isKg && actorRole === '忠臣' && g.players[i].role === '主公' ? 0.07 : 0.035) * cmdMult;
      slot.pendingReward[actorSeat] += slot.shapingWeight * (same ? allyHeal : -0.035 * cmdMult) * diff;
    }
  }
}

interface CompletedEpisode {
  envId: number;
  dealSeed: number;
  winner: string | null;
  rounds: number;
  steps: number;
  roles: string[];
  policies: SeatPolicy[];
  rewards: number[];
}

function advanceUntilRL(slot: EnvSlot, envIdx: number, completed: CompletedEpisode[]): void {
  while (true) {
    const g = slot.game;
    if (g.winner || !g.decision || slot.steps >= slot.maxSteps) {
      const winner = g.winner ?? '和局';
      completed.push({
        envId: slot.id,
        dealSeed: slot.dealSeed,
        winner,
        rounds: g.round,
        steps: slot.steps,
        roles: g.players.map((p) => {
          if (g.mode === 'kingdoms') {
            if (p.role) return p.role.startsWith('野心家') ? '野心家' : p.role;
            return p.kingdom ? (kingdomHero(p.kingdom.head)?.faction ?? '未知') : '未知';
          }
          return p.role;
        }),
        policies: [...slot.policies],
        rewards: g.players.map((p, idx) =>
          g.mode === 'kingdoms'
            ? kingdomWinReward(g, idx, winner)
            : isCompetitiveMode(g.mode)
              ? competitiveWinReward(p.role, winner)
              : roleWinReward(p.role, winner),
        ),
      });
      const fresh = createSlot(slot.id);
      slot.game = fresh.game;
      slot.policies = fresh.policies;
      slot.dealSeed = fresh.dealSeed;
      slot.balancedDraft = fresh.balancedDraft;
      slot.steps = 0;
      slot.prevHp = fresh.prevHp;
      slot.prevReserves = fresh.prevReserves;
      slot.pendingReward = fresh.pendingReward;
      slot.cancelTurn = -1;
      slot.cancelSeat = -1;
      slot.cancelHandSig = '';
      slot.lastPlayOptId = null;
      slot.blockedPlayOpts.clear();
      continue;
    }
    const seat = g.decision.seat;
    if (slot.balancedDraft && g.phase === '选将' && heroBalancer && isHeroPickDecision(g.decision.options)) {
      const choiceId = heroBalancer.pickOption(g.decision.options, () => nextRandInt(1_000_000) / 1_000_000);
      for (let k = 0; k < g.players.length; k++) slot.prevHp[k] = g.players[k].hp;
      slot.prevReserves = getReserves(g);
      try {
        act(g, seat, g.decision.id, choiceId);
      } catch {
        g.winner = '和局';
        continue;
      }
      slot.steps++;
      continue;
    }
    const pol = slot.policies[seat];
    if (pol === 'rl' || pol === 'opp') {
      const handSig = g.players[seat].hand.join(',') + '|' + g.players[seat].equip.join(',');
      if (slot.cancelTurn !== g.turns || slot.cancelSeat !== seat || slot.cancelHandSig !== handSig) {
        slot.cancelTurn = g.turns;
        slot.cancelSeat = seat;
        slot.cancelHandSig = handSig;
        slot.lastPlayOptId = null;
        slot.blockedPlayOpts.clear();
      }
      encodeAnyDecisionInto(g, batchBufs, envIdx, true, slot.blockedPlayOpts);
      batchBufs.isLearner[envIdx] = pol === 'rl' ? 1 : 0;
      return;
    }
    let choiceId: string;
    if (pol === 'heuristic') {
      choiceId = chooseHeuristicOption(g);
    } else {
      const opts = g.decision.options;
      choiceId = opts[nextRandInt(opts.length)].id;
    }
    if (!slot.balancedDraft && g.phase === '选将' && heroBalancer && isHeroPickDecision(g.decision.options)) {
      heroBalancer.recordChoice(g.decision.options, choiceId);
    }
    for (let k = 0; k < g.players.length; k++) slot.prevHp[k] = g.players[k].hp;
    slot.prevReserves = getReserves(g);
    try {
      act(g, seat, g.decision.id, choiceId);
    } catch {
      g.winner = '和局';
      continue;
    }
    slot.steps++;
  }
}

function viewBytes(arr: ArrayBufferView): Buffer {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength);
}

function writeFramedResponse(meta: unknown, includeBinary: boolean): void {
  const metaBuf = Buffer.from(JSON.stringify(meta), 'utf8');
  if (!includeBinary) {
    const hdr = Buffer.allocUnsafe(8);
    hdr.writeUInt32LE(metaBuf.length, 0);
    hdr.writeUInt32LE(0, 4);
    process.stdout.write(Buffer.concat([hdr, metaBuf]));
    return;
  }
  const parts = [
    viewBytes(batchBufs.globalFeats),
    viewBytes(batchBufs.seatInts),
    viewBytes(batchBufs.seatFloats),
    viewBytes(batchBufs.handInts),
    viewBytes(batchBufs.eventInts),
    viewBytes(batchBufs.optInts),
    viewBytes(batchBufs.optFloats),
    viewBytes(batchBufs.pairFloats),
    viewBytes(batchBufs.trueRoles),
    viewBytes(batchBufs.omniSeatFloats),
    viewBytes(batchBufs.seats),
    viewBytes(batchBufs.numOptions),
    viewBytes(batchBufs.isLearner),
    viewBytes(batchBufs.shapingRewards),
  ];
  let binLen = 0;
  for (const p of parts) binLen += p.length;
  const hdr = Buffer.allocUnsafe(8);
  hdr.writeUInt32LE(metaBuf.length, 0);
  hdr.writeUInt32LE(binLen, 4);
  process.stdout.write(Buffer.concat([hdr, metaBuf, ...parts]));
}

let rxBuf: Buffer<ArrayBufferLike> = Buffer.alloc(0);

function handleFrame(cmd: number, payload: Buffer): void {
  if (cmd === 2) {
    const completed: CompletedEpisode[] = [];
    for (let i = 0; i < envs.length; i++) {
      const slot = envs[i];
      const g = slot.game;
      let stepReward = 0;
      if (!g.winner && g.decision) {
        const seat = g.decision.seat;
        const opts = g.decision.options;
        const rawAct = payload.readInt32LE(i * 4);
        const idx = rawAct < 0 ? 0 : rawAct >= opts.length ? opts.length - 1 : rawAct;
        const chosenId = opts[idx].id;
        if (!slot.balancedDraft && g.phase === '选将' && heroBalancer && isHeroPickDecision(opts)) {
          heroBalancer.recordChoice(opts, chosenId);
        }
        const isPlayMenu = opts.some((o) => o.id === 'end');
        if (isPlayMenu) {
          slot.lastPlayOptId = chosenId !== 'end' ? chosenId : null;
        } else if ((chosenId === 'cancel' || chosenId === 'pass' || chosenId === 'done') && slot.lastPlayOptId) {
          slot.blockedPlayOpts.add(slot.lastPlayOptId);
          slot.lastPlayOptId = null;
        }
        for (let k = 0; k < g.players.length; k++) slot.prevHp[k] = g.players[k].hp;
        slot.prevReserves = getReserves(g);
        try {
          act(g, seat, g.decision.id, chosenId);
        } catch {
          g.winner = '和局';
        }
        slot.steps++;
        applyShaping(slot, seat);
        stepReward = slot.pendingReward[seat];
        slot.pendingReward[seat] = 0;
      }
      batchBufs.shapingRewards[i] = stepReward;
      advanceUntilRL(slot, i, completed);
    }
    writeFramedResponse({ completed }, true);
    return;
  }

  const msg = JSON.parse(payload.toString('utf8'));
  if (msg.cmd === 'init') {
    const mode: TableMode = msg.mode ?? 'identity';
    cfg = {
      numEnvs: msg.numEnvs ?? 16,
      numPlayers: msg.numPlayers ?? 5,
      ruleset: msg.ruleset ?? 'standard',
      mode,
      seedBase: msg.seedBase ?? 1,
      shapingWeight: msg.shapingWeight ?? 0,
      seatPolicies: msg.seatPolicies ?? Array(msg.numPlayers ?? 5).fill('rl'),
      randomizePolicies: msg.randomizePolicies ?? false,
      balancedHeroRatio: Number(msg.balancedHeroRatio ?? 0),
      pairedDeals: Boolean(msg.pairedDeals ?? false),
    };
    seedCounter = cfg.seedBase >>> 0 || 1;
    epCounter = 0;
    envs.length = 0;
    partnerQueue.clear();
    heroBalancer = cfg.balancedHeroRatio > 0 ? new HeroBalancer(mode, cfg.ruleset) : null;
    batchBufs = allocBatchBuffers(cfg.numEnvs, mode);
    const completed: CompletedEpisode[] = [];
    for (let i = 0; i < cfg.numEnvs; i++) {
      const slot = createSlot(i);
      envs.push(slot);
      batchBufs.shapingRewards[i] = 0;
      advanceUntilRL(slot, i, completed);
    }
    writeFramedResponse({ vocab: vocabSpecForMode(mode), completed }, true);
    return;
  }

  if (msg.cmd === 'set_config') {
    if (msg.shapingWeight !== undefined) cfg.shapingWeight = msg.shapingWeight;
    if (msg.seatPolicies !== undefined) cfg.seatPolicies = msg.seatPolicies;
    if (msg.randomizePolicies !== undefined) cfg.randomizePolicies = msg.randomizePolicies;
    for (const slot of envs) slot.shapingWeight = cfg.shapingWeight;
    writeFramedResponse({ ok: true }, false);
    return;
  }

  if (msg.cmd === 'close') {
    process.exit(0);
  }
}

process.stdin.on('data', (chunk: Buffer) => {
  rxBuf = rxBuf.length === 0 ? chunk : Buffer.concat([rxBuf, chunk]);
  while (rxBuf.length >= 5) {
    const cmd = rxBuf.readUInt8(0);
    const len = rxBuf.readUInt32LE(1);
    if (rxBuf.length < 5 + len) break;
    const payload = rxBuf.subarray(5, 5 + len);
    rxBuf = rxBuf.subarray(5 + len);
    handleFrame(cmd, payload);
  }
});
