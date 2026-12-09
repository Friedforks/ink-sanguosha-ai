import { cardMeta, heroesForRuleset } from '../../ink-sanguosha/game/catalog';
import { isPerfectPair, kingdomHero } from '../../ink-sanguosha/game/kingdoms-catalog';
import { attackRange, distance } from '../../ink-sanguosha/game/cards';
import { teammateHand } from '../../ink-sanguosha/game/competition';
import type { Game } from '../../ink-sanguosha/game/types';
import {
  CARD_TYPES,
  COMP_SEAT_FLOAT_DIM,
  EVENT_INT_DIM,
  GLOBAL_DIM,
  HAND_INT_DIM,
  KINGDOM_SEAT_FLOAT_DIM,
  KINGDOM_SEAT_INT_DIM,
  MAX_EVENTS,
  MAX_HAND,
  MAX_OPTIONS,
  MAX_SEATS,
  OMNI_SEAT_FLOAT_DIM,
  OPT_FLOAT_DIM,
  OPT_INT_DIM,
  PAIR_FLOAT_DIM,
  PHASES,
  SEAT_FLOAT_DIM,
  SEAT_INT_DIM,
  cardNameToId,
  cardTypeToId,
  classifyKingdomPrompt,
  classifyPrompt,
  eventStageToId,
  eventTypeToId,
  extractPromptSkillId,
  factionToId,
  heroToId,
  isCompetitiveMode,
  kgFactionToId,
  kgHeroToId,
  kgPrefixToId,
  kgTrueFactionToIndex,
  lookupKgSymbolId,
  lookupSymbolId,
  prefixToId,
  roleToIndex,
  suitToId,
} from './vocab';

export interface EncodedStep {
  seat: number;
  numOptions: number;
  optionIds: string[];
  globalFeats: number[];
  seatInts: number[];
  seatFloats: number[];
  handInts: number[];
  eventInts: number[];
  optInts: number[];
  optFloats: number[];
  pairFloats: number[];
  trueRoles?: number[];
  omniSeatFloats?: number[];
}

export interface BinaryBatchBuffers {
  numEnvs: number;
  globalFeats: Float32Array;
  seatInts: Int16Array;
  seatFloats: Float32Array;
  handInts: Int16Array;
  eventInts: Int16Array;
  optInts: Int16Array;
  optFloats: Float32Array;
  pairFloats: Float32Array;
  trueRoles: Int8Array;
  omniSeatFloats: Float32Array;
  seats: Int16Array;
  numOptions: Int16Array;
  isLearner: Uint8Array;
  shapingRewards: Float32Array;
}

export function allocBatchBuffers(numEnvs: number, modeOrIsKg: string | boolean = false): BinaryBatchBuffers {
  const mode = typeof modeOrIsKg === 'string' ? modeOrIsKg : (modeOrIsKg ? 'kingdoms' : 'identity');
  const sIntDim = mode === 'kingdoms' ? KINGDOM_SEAT_INT_DIM : SEAT_INT_DIM;
  const sFloatDim =
    mode === 'kingdoms'
      ? KINGDOM_SEAT_FLOAT_DIM
      : isCompetitiveMode(mode)
        ? COMP_SEAT_FLOAT_DIM
        : SEAT_FLOAT_DIM;
  return {
    numEnvs,
    globalFeats: new Float32Array(numEnvs * GLOBAL_DIM),
    seatInts: new Int16Array(numEnvs * MAX_SEATS * sIntDim),
    seatFloats: new Float32Array(numEnvs * MAX_SEATS * sFloatDim),
    handInts: new Int16Array(numEnvs * MAX_HAND * HAND_INT_DIM),
    eventInts: new Int16Array(numEnvs * MAX_EVENTS * EVENT_INT_DIM),
    optInts: new Int16Array(numEnvs * MAX_OPTIONS * OPT_INT_DIM),
    optFloats: new Float32Array(numEnvs * MAX_OPTIONS * OPT_FLOAT_DIM),
    pairFloats: new Float32Array(numEnvs * MAX_SEATS * MAX_SEATS * PAIR_FLOAT_DIM),
    trueRoles: new Int8Array(numEnvs * MAX_SEATS),
    omniSeatFloats: new Float32Array(numEnvs * MAX_SEATS * OMNI_SEAT_FLOAT_DIM),
    seats: new Int16Array(numEnvs),
    numOptions: new Int16Array(numEnvs),
    isLearner: new Uint8Array(numEnvs),
    shapingRewards: new Float32Array(numEnvs),
  };
}

const CONSERVATIVE_PREFIXES = new Set(['pass', 'end', 'cancel', 'done']);
const AGGRESSIVE_CARDS = new Set([
  '杀', '火杀', '雷杀', '决斗', '南蛮入侵', '万箭齐发', '火攻',
  '过河拆桥', '顺手牵羊', '借刀杀人', '乐不思蜀', '兵粮寸断',
]);
const DEFENSIVE_CARDS = new Set([
  '闪', '桃', '酒', '无懈可击', '桃园结义', '八卦阵', '仁王盾',
  '藤甲', '白银狮子', '的卢', '绝影', '爪黄飞电', '骅骝',
]);

function relSeat(absSeat: number | null | undefined, selfSeat: number, n: number): number {
  if (absSeat === null || absSeat === undefined || absSeat < 0 || absSeat >= n) return MAX_SEATS;
  return (absSeat - selfSeat + n) % n;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

const CARD_OPT_RE = /^(?:card|wusheng|longdan|qixi|guose|liuli|discard|axe|spear|add|top|bottom|recast|pick|visible):(\d+)$/;
const TARGET_SEAT_RE = /^(?:seat|target|unit|opening):(\d+)$/;
const TAIL_NUM_RE = /:(\d+)$/;

function cardIdFromOption(optId: string): number | undefined {
  const m = CARD_OPT_RE.exec(optId);
  return m ? Number(m[1]) : undefined;
}

function targetSeatFromOption(optId: string, label: string, n: number, players: Game['players']): number | undefined {
  const m = TARGET_SEAT_RE.exec(optId);
  if (m) return Number(m[1]);
  const m2 = TAIL_NUM_RE.exec(optId);
  if (m2 && (optId.startsWith('give:') || optId.startsWith('yiji:') || optId.startsWith('fanjian:') || optId.startsWith('lijian:'))) {
    const idx = Number(m2[1]);
    if (idx >= 0 && idx < n) return idx;
  }
  for (let i = 0; i < n; i++) {
    const pname = players[i].name;
    if (label && pname && label.includes(pname)) return i;
  }
  return undefined;
}

function isKnownIdentityAlly(selfRole: string | undefined, targetRole: string | undefined, sameSeat: boolean): boolean {
  if (sameSeat) return true;
  if (!selfRole || !targetRole) return false;
  if (selfRole === '主公' || selfRole === '忠臣') return targetRole === '主公' || targetRole === '忠臣';
  if (selfRole === '反贼') return targetRole === '反贼';
  return false;
}

function isKnownIdentityEnemy(selfRole: string | undefined, targetRole: string | undefined, sameSeat: boolean): boolean {
  if (sameSeat || !selfRole || !targetRole) return false;
  if (selfRole === '主公' || selfRole === '忠臣') return targetRole === '反贼' || targetRole === '内奸';
  if (selfRole === '反贼') return targetRole === '主公' || targetRole === '忠臣';
  if (selfRole === '内奸') return true;
  return false;
}

const ALIGN_ATTACK_CARDS = new Set([
  '杀', '火杀', '雷杀', '决斗', '火攻', '乐不思蜀', '兵粮寸断', '顺手牵羊', '过河拆桥', '铁索连环',
]);
const ALIGN_HELPFUL_SKILLS = new Set([
  '仁德', '青囊', '结姻', '护驾', '激将', '救援', '黄天', '颂威', '暴虐',
  '遗计', '节命', '补益', '举荐', '安恤', '直谏', '好施', '恩怨', '甘露', '明策', '授印',
]);

const PAIR_OFFENSIVE_CARDS = new Set(['杀', '火杀', '雷杀', '决斗', '火攻']);
const PAIR_CONTROL_CARDS = new Set([
  '过河拆桥', '顺手牵羊', '知己知彼', '乐不思蜀', '兵粮寸断', '借刀杀人', '铁索连环',
]);
const PUBLIC_DEFENSE_NAMES = new Set(['桃', '闪', '无懈可击', '无懈可击·国', '酒']);
const SPENT_FLAG_KEYS = [
  'nirvanaUsed', 'chaosUsed', 'infernoUsed', 'xiong', 'blazeUsed',
  'kingdomXiongyi', 'mobileAidUsed', 'mobileStall', 'btFenwei',
];
const AWAKENED_FLAG_KEYS = [
  '凿险', '魂姿', '若愚', '志继', '拜印', 'hongju', 'poshi',
  'mobileAwake', 'bt勤学', 'bt潜心', 'jieChengzhang',
];

function hasLimitedUsed(flags: Record<string, any>): boolean {
  for (let i = 0; i < SPENT_FLAG_KEYS.length; i++) {
    if (flags[SPENT_FLAG_KEYS[i]]) return true;
  }
  return false;
}

function hasAwakened(flags: Record<string, any>): boolean {
  for (let i = 0; i < AWAKENED_FLAG_KEYS.length; i++) {
    if (flags[AWAKENED_FLAG_KEYS[i]]) return true;
  }
  return false;
}

function writeRemainingKeyCardRatios(
  g: Game,
  selfSeat: number,
  gf: Float32Array,
  gOff: number,
  baseOffset: number,
  isKg: boolean,
  isComp: boolean,
): void {
  const isAll = !isKg && (g.ruleset === 'all' || g.ruleset === 'expansion' || g.cards.length >= 130);
  const exp = isKg
    ? [8, 14, 29, 3, 3, 4, 8, 5]
    : isAll
      ? [12, 24, 44, 7, 4, 5, 11, 4]
      : [8, 15, 30, 4, 4, 3, 11, 4];
  const seen = [0, 0, 0, 0, 0, 0, 0, 0];
  const countedIds = new Set<number>();

  const countCardId = (cid: number) => {
    if (countedIds.has(cid)) return;
    countedIds.add(cid);
    const cname = g.cards[cid]?.name;
    if (!cname) return;
    if (cname === '桃') seen[0]++;
    else if (cname === '闪') seen[1]++;
    else if (cname === '杀' || cname === '火杀' || cname === '雷杀') seen[2]++;
    else if (cname === '无懈可击' || cname === '无懈可击·国') seen[3]++;
    else if (cname === '南蛮入侵' || cname === '万箭齐发') seen[4]++;
    else if (cname === '乐不思蜀' || cname === '兵粮寸断') seen[5]++;
    else if (cname === '顺手牵羊' || cname === '过河拆桥' || cname === '知己知彼') seen[6]++;
    else if (cname === '无中生有' || cname === '以逸待劳' || cname === '远交近攻') seen[7]++;
  };

  for (let i = 0; i < g.discard.length; i++) countCardId(g.discard[i]);
  for (let i = 0; i < g.table.length; i++) countCardId(g.table[i]);
  for (let i = 0; i < g.players.length; i++) {
    const p = g.players[i];
    for (let k = 0; k < p.equip.length; k++) countCardId(p.equip[k]);
    for (let k = 0; k < p.judge.length; k++) countCardId(p.judge[k]);
    if (i === selfSeat || (isComp && teammateHand(g, selfSeat, i))) {
      for (let k = 0; k < p.hand.length; k++) countCardId(p.hand[k]);
    }
  }
  for (let k = 0; k < 8; k++) {
    gf[gOff + baseOffset + k] = clamp01((exp[k] - seen[k]) / exp[k]);
  }
}

function writeDeepResolutionGlobals(
  g: Game,
  res: ReturnType<typeof Object> | undefined,
  prompt: string,
  promptType: number,
  options: NonNullable<Game['decision']>['options'],
  gf: Float32Array,
  gOff: number,
  baseOffset: number,
): void {
  const stackLen = g.resolutionStack?.length ? g.resolutionStack.length : (res ? 1 : 0);
  const r = res as { counter?: { depth?: number } | null; remaining?: number } | undefined;
  gf[gOff + baseOffset + 0] = clamp01(stackLen / 4);
  gf[gOff + baseOffset + 1] = clamp01((r?.counter?.depth ?? 0) / 3);
  gf[gOff + baseOffset + 2] = clamp01((r?.remaining ?? 0) / 4);
  gf[gOff + baseOffset + 3] = promptType === 18 || prompt.includes('濒死') || prompt.includes('求桃') ? 1 : 0;
  gf[gOff + baseOffset + 4] = promptType === 13 || prompt.includes('改判') || prompt.includes('鬼才') || prompt.includes('鬼道') ? 1 : 0;
  gf[gOff + baseOffset + 5] = promptType === 7 || prompt.includes('无懈') || r?.counter != null ? 1 : 0;
  let hasAdd = false, hasCancel = false;
  for (let i = 0; i < options.length; i++) {
    const oid = options[i].id;
    if (oid === 'done' || oid.startsWith('add:')) hasAdd = true;
    if (oid === 'cancel' || oid === 'pass') hasCancel = true;
  }
  gf[gOff + baseOffset + 6] = hasAdd ? 1 : 0;
  gf[gOff + baseOffset + 7] = hasCancel ? 1 : 0;
}

function computePublicKnownHands(g: Game): { knownCount: number[]; knownDefCount: number[] } {
  const n = g.players.length;
  const bySeat = Array.from({ length: n }, () => new Map<number, string>());
  const owner = new Map<number, number>();
  const nonHand = new Set<number>([...g.discard, ...g.table]);
  for (let i = 0; i < n; i++) {
    const p = g.players[i];
    for (let k = 0; k < p.equip.length; k++) nonHand.add(p.equip[k]);
    for (let k = 0; k < p.judge.length; k++) nonHand.add(p.judge[k]);
  }
  if (g.reveals) {
    for (let i = 0; i < g.reveals.length; i++) {
      const rv = g.reveals[i];
      const s = rv.seat;
      if (s === undefined || s < 0 || s >= n) continue;
      if (rv.step === 'pick' || rv.step === 'show' || rv.step === 'replace') {
        for (let k = 0; k < rv.cards.length; k++) {
          const c = rv.cards[k];
          if (typeof c.id !== 'number') continue;
          const prev = owner.get(c.id);
          if (prev !== undefined && prev !== s) bySeat[prev].delete(c.id);
          owner.set(c.id, s);
          bySeat[s].set(c.id, c.name);
        }
      } else if (rv.step === 'use' || rv.step === 'respond' || rv.step === 'discard' || rv.step === 'judge') {
        for (let k = 0; k < rv.cards.length; k++) {
          const c = rv.cards[k];
          if (typeof c.id !== 'number') continue;
          bySeat[s].delete(c.id);
          const prev = owner.get(c.id);
          if (prev !== undefined) {
            bySeat[prev].delete(c.id);
            owner.delete(c.id);
          }
        }
      }
    }
  }
  const knownCount = new Array<number>(n).fill(0);
  const knownDefCount = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const p = g.players[i];
    if (!p.alive || p.hand.length === 0) {
      bySeat[i].clear();
      continue;
    }
    let defCnt = 0;
    for (const [cid, cname] of bySeat[i]) {
      if (nonHand.has(cid)) {
        bySeat[i].delete(cid);
      } else if (PUBLIC_DEFENSE_NAMES.has(cname)) {
        defCnt++;
      }
    }
    knownCount[i] = Math.min(p.hand.length, bySeat[i].size);
    knownDefCount[i] = Math.min(p.hand.length, defCnt);
  }
  return { knownCount, knownDefCount };
}

function writePairwiseMatrix(
  g: Game,
  selfSeat: number,
  pf: Float32Array,
  pfOff: number,
  modeTag: 'identity' | 'kingdoms' | 'comp',
  visRolesOrFac: readonly string[],
  lordAlign: readonly number[],
  lordSeat: number,
  ambitionRisk: boolean,
): void {
  const n = g.players.length;
  pf.fill(0, pfOff, pfOff + MAX_SEATS * MAX_SEATS * PAIR_FLOAT_DIM);
  const rawCounts = new Float32Array(MAX_SEATS * MAX_SEATS * 7);
  const events = g.events;
  if (events) {
    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      const fAbs = ev.from;
      const tAbs = ev.to;
      if (fAbs === undefined || tAbs === undefined || fAbs === tAbs || fAbs < 0 || fAbs >= n || tAbs < 0 || tAbs >= n) {
        continue;
      }
      const fRel = (fAbs - selfSeat + n) % n;
      const tRel = (tAbs - selfSeat + n) % n;
      const idx7 = (fRel * MAX_SEATS + tRel) * 7;
      const lbl = ev.label ?? '';
      if (ev.type === 'damage') {
        rawCounts[idx7 + 0] += Math.max(1, ev.amount ?? 1);
      } else if (ev.type === 'heal') {
        rawCounts[idx7 + 1] += Math.max(1, ev.amount ?? 1);
      } else if (ev.type === 'card' && PAIR_OFFENSIVE_CARDS.has(lbl)) {
        if (!ev.stage || ev.stage === 'target') rawCounts[idx7 + 2] += 1;
      } else if (ev.type === 'card' && PAIR_CONTROL_CARDS.has(lbl)) {
        if (!ev.stage || ev.stage === 'target') rawCounts[idx7 + 3] += 1;
      }
      if ((ev.type === 'card' && lbl.startsWith('无懈可击')) || ev.stage === 'counter' || ev.result === 'countered') {
        rawCounts[idx7 + 4] += 1;
      }
      if (ev.type === 'skill') {
        if (ALIGN_HELPFUL_SKILLS.has(lbl)) rawCounts[idx7 + 5] += 1;
        else rawCounts[idx7 + 6] += 1;
      }
    }
  }
  const scales = [5, 3, 5, 4, 3, 4, 4];
  for (let sr = 0; sr < n; sr++) {
    const sAbs = (selfSeat + sr) % n;
    const sSide = visRolesOrFac[sAbs];
    for (let dr = 0; dr < n; dr++) {
      const dAbs = (selfSeat + dr) % n;
      const dSide = visRolesOrFac[dAbs];
      const base7 = (sr * MAX_SEATS + dr) * 7;
      const baseP = pfOff + (sr * MAX_SEATS + dr) * PAIR_FLOAT_DIM;
      for (let c = 0; c < 7; c++) {
        pf[baseP + c] = clamp01(rawCounts[base7 + c] / scales[c]);
      }
      let sameSide = 0;
      let oppSide = 0;
      let focus = 0;
      if (sr === dr) {
        sameSide = 1;
      } else if (modeTag === 'comp') {
        sameSide = sSide && sSide === dSide ? 1 : 0;
        oppSide = sSide && dSide && sSide !== dSide ? 1 : 0;
        focus = g.mode === 'team3v3' && (dAbs === 1 || dAbs === 4) ? 1 : 0;
      } else if (modeTag === 'kingdoms') {
        const sAmb = sSide === '野心家';
        const dAmb = dSide === '野心家';
        sameSide = sSide && dSide && !sAmb && !dAmb && sSide === dSide ? 1 : 0;
        oppSide = sAmb || dAmb || (sSide && dSide && sSide !== dSide) ? 1 : 0;
        focus = dAmb ? 1 : (!dSide ? (ambitionRisk ? 0.8 : 0.4) : 0);
      } else {
        const prod = lordAlign[sAbs] * lordAlign[dAbs];
        sameSide = prod >= 0.35 ? 1 : 0;
        oppSide = prod <= -0.35 ? 1 : 0;
        focus = dAbs === lordSeat && lordSeat >= 0 ? clamp01(Math.max(0, -lordAlign[sAbs])) : 0;
      }
      pf[baseP + 7] = sameSide;
      pf[baseP + 8] = oppSide;
      pf[baseP + 9] = focus;
    }
  }
}

/**
 * Persistent zero-leak public alignment tracker across the entire match history.
 * Outputs { lordAlign, relAlign } in [-1, 1] using ONLY public events and publicly visible roles.
 */
function computePublicAlignment(
  events: Game['events'] | undefined,
  players: Game['players'],
  visRolesByAbs: readonly string[],
  selfSeat: number,
): { lordAlign: number[]; relAlign: number[] } {
  const n = players.length;
  const lordAlign = new Array<number>(n).fill(0);
  const lord = players.findIndex((p) => p.role === '主公');
  if (lord >= 0) lordAlign[lord] = 1.0;

  if (events) {
    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      const from = ev.from;
      const to = ev.to;
      if (from === undefined || to === undefined || from === to || from < 0 || from >= n || to < 0 || to >= n) {
        continue;
      }
      if (ev.type === 'damage') {
        if (to === lord) lordAlign[from] -= 0.75;
        else if (lordAlign[to] <= -0.3) lordAlign[from] += 0.38;
        else if (lordAlign[to] >= 0.3 && from !== lord) lordAlign[from] -= 0.3;
      } else if (ev.type === 'heal') {
        if (to === lord) lordAlign[from] += 0.8;
        else if (lordAlign[to] <= -0.3) lordAlign[from] -= 0.5;
        else if (lordAlign[to] >= 0.35) lordAlign[from] += 0.35;
      } else if (ev.type === 'card' && ALIGN_ATTACK_CARDS.has(ev.label)) {
        if (ev.stage && ev.stage !== 'target') continue;
        if (to === lord) lordAlign[from] -= 0.55;
        else if (lordAlign[to] <= -0.3) lordAlign[from] += 0.25;
        else if (lordAlign[to] >= 0.35 && from !== lord) lordAlign[from] -= 0.2;
      } else if (ev.type === 'skill') {
        if (ALIGN_HELPFUL_SKILLS.has(ev.label)) {
          if (to === lord) lordAlign[from] += 0.5;
          else if (lordAlign[to] <= -0.3) lordAlign[from] -= 0.35;
          else if (lordAlign[to] >= 0.35) lordAlign[from] += 0.25;
        } else {
          if (to === lord) lordAlign[from] -= 0.45;
          else if (lordAlign[to] <= -0.3) lordAlign[from] += 0.22;
        }
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const r = visRolesByAbs[i];
    if (r === '主公' || r === '忠臣') lordAlign[i] = 1.0;
    else if (r === '反贼') lordAlign[i] = -1.0;
    else if (r === '内奸') lordAlign[i] = -0.15;
    else lordAlign[i] = Math.max(-1, Math.min(1, lordAlign[i]));
  }
  const myRole = players[selfSeat]?.role;
  if (myRole === '主公' || myRole === '忠臣') lordAlign[selfSeat] = 1.0;
  else if (myRole === '反贼') lordAlign[selfSeat] = -1.0;

  const relAlign = new Array<number>(n).fill(0);
  const aliveOthers = players.filter((p, idx) => idx !== selfSeat && p.alive).length;
  for (let i = 0; i < n; i++) {
    if (i === selfSeat) {
      relAlign[i] = 1.0;
    } else if (myRole === '主公' || myRole === '忠臣') {
      relAlign[i] = lordAlign[i];
    } else if (myRole === '反贼') {
      relAlign[i] = -lordAlign[i];
    } else if (aliveOthers <= 1) {
      relAlign[i] = -1.0;
    } else if (i === lord) {
      relAlign[i] = players[lord].hp <= 2 ? 0.8 : -0.15;
    } else {
      relAlign[i] = -Math.abs(lordAlign[i]) * 0.5 - 0.1;
    }
  }
  return { lordAlign, relAlign };
}

/**
 * Zero-clone direct legal featurizer writing straight into pre-allocated TypedArrays at slot `envIdx`.
 * Strictly enforces identical seat-only legal visibility rules as `view(g, seat, false)`.
 */
export function encodeDecisionInto(
  g: Game,
  bufs: BinaryBatchBuffers,
  envIdx: number,
  includePrivileged = true,
  blockedPlayOpts?: Set<string>,
): { seat: number; numOptions: number; optionIds: string[] } {
  const d = g.decision;
  if (!d) throw new Error('encodeDecisionInto called when g.decision is null');
  const seat = d.seat;
  const n = g.players.length;
  const selfP = g.players[seat];
  const promptType = classifyPrompt(d.prompt);
  const res = g.resolutionStack?.length ? g.resolutionStack[g.resolutionStack.length - 1] : g.lastResolution;

  // --- 1. Global features [GLOBAL_DIM = 40] ---
  const gOff = envIdx * GLOBAL_DIM;
  const gf = bufs.globalFeats;
  gf.fill(0, gOff, gOff + GLOBAL_DIM);

  const phaseIdx = PHASES.indexOf(g.phase as (typeof PHASES)[number]);
  gf[gOff + (phaseIdx >= 0 ? phaseIdx : 7)] = 1;
  gf[gOff + 8] = clamp01(g.round / 25);
  gf[gOff + 9] = clamp01(g.pile.length / 108);
  gf[gOff + 10] = clamp01(g.discard.length / 108);
  gf[gOff + 11] = n / MAX_SEATS;
  let aliveCount = 0, deadRebels = 0, deadLoyalists = 0, deadRenegades = 0;
  let lordHpRatio = 0;
  for (let i = 0; i < n; i++) {
    const p = g.players[i];
    if (p.alive) {
      aliveCount++;
      if (p.role === '主公' && p.maxHp > 0) lordHpRatio = clamp01(p.hp / p.maxHp);
    } else {
      if (p.role === '反贼') deadRebels++;
      else if (p.role === '忠臣') deadLoyalists++;
      else if (p.role === '内奸') deadRenegades++;
    }
  }
  gf[gOff + 12] = aliveCount / MAX_SEATS;
  const myRoleIdx = roleToIndex.get(selfP.role ?? '');
  if (myRoleIdx !== undefined) gf[gOff + 13 + myRoleIdx] = 1;
  gf[gOff + 17] = g.active === seat ? 1 : 0;
  gf[gOff + 18] = relSeat(g.active, seat, n) / MAX_SEATS;
  gf[gOff + 19] = res && res.phase === 'resolving' ? 1 : 0;
  gf[gOff + 20] = res && res.source === seat ? 1 : 0;
  gf[gOff + 21] = res && res.currentTarget === seat ? 1 : 0;
  gf[gOff + 22] = res && res.counter ? 1 : 0;
  gf[gOff + 23] = Math.min(1.5, promptType / 18);
  gf[gOff + 24] = d.privateResponse ? 1 : 0;
  gf[gOff + 25] = deadRebels / 4;
  gf[gOff + 26] = deadLoyalists / 2;
  gf[gOff + 27] = deadRenegades;

  let dPeach = 0, dDodge = 0, dSlash = 0, dNullify = 0, dAoe = 0, dControl = 0, dIndulge = 0, dDraw2 = 0;
  const discardArr = g.discard;
  for (let i = 0; i < discardArr.length; i++) {
    const cname = g.cards[discardArr[i]]?.name;
    if (cname === '桃') dPeach++;
    else if (cname === '闪') dDodge++;
    else if (cname === '杀' || cname === '火杀' || cname === '雷杀') dSlash++;
    else if (cname === '无懈可击') dNullify++;
    else if (cname === '南蛮入侵' || cname === '万箭齐发') dAoe++;
    else if (cname === '顺手牵羊' || cname === '过河拆桥') dControl++;
    else if (cname === '乐不思蜀' || cname === '兵粮寸断') dIndulge++;
    else if (cname === '无中生有') dDraw2++;
  }
  gf[gOff + 28] = clamp01(dPeach / 8);
  gf[gOff + 29] = clamp01(dDodge / 15);
  gf[gOff + 30] = clamp01(dSlash / 30);
  gf[gOff + 31] = clamp01(dNullify / 4);
  gf[gOff + 32] = clamp01(dAoe / 4);
  gf[gOff + 33] = clamp01(dControl / 11);
  gf[gOff + 34] = clamp01(dIndulge / 3);
  gf[gOff + 35] = clamp01(dDraw2 / 4);
  gf[gOff + 36] = g.active === seat ? clamp01((g.turn?.slashes ?? 0) / 3) : 0;
  let hasCrossbow = selfP.hero === '张飞';
  if (!hasCrossbow) {
    for (let i = 0; i < selfP.equip.length; i++) {
      if (g.cards[selfP.equip[i]].name === '诸葛连弩') { hasCrossbow = true; break; }
    }
  }
  gf[gOff + 37] = hasCrossbow ? 1 : 0;
  gf[gOff + 38] = clamp01((aliveCount - 1) / 4);
  gf[gOff + 39] = lordHpRatio;
  writeRemainingKeyCardRatios(g, seat, gf, gOff, 40, false, false);
  writeDeepResolutionGlobals(g, res, d.prompt, promptType, d.options, gf, gOff, 48);

  // --- 2. Seat features rotated so rel=0 is self ---
  const siOff = envIdx * MAX_SEATS * SEAT_INT_DIM;
  const sfOff = envIdx * MAX_SEATS * SEAT_FLOAT_DIM;
  const si = bufs.seatInts;
  const sf = bufs.seatFloats;
  si.fill(0, siOff, siOff + MAX_SEATS * SEAT_INT_DIM);
  sf.fill(0, sfOff, sfOff + MAX_SEATS * SEAT_FLOAT_DIM);

  const myRange = selfP.alive ? attackRange(g, seat) : 1;
  const isDraft = g.phase === '选将';
  const freeDraft = g.draftMode === 'free';
  let rulesetHeroes: ReturnType<typeof heroesForRuleset> | null = null;
  const visRolesByAbs = new Array<string>(n).fill('');

  for (let rel = 0; rel < n; rel++) {
    const abs = (seat + rel) % n;
    const gp = g.players[abs];
    const known = abs === seat || !!g.winner;
    const showHero = !isDraft || known || gp.role === '主公' || freeDraft;
    const concealedFaction = isDraft && freeDraft && !known && !!gp.hero;
    let visFaction = showHero ? gp.faction : '';
    if (concealedFaction) {
      rulesetHeroes ??= heroesForRuleset(g.ruleset);
      visFaction = rulesetHeroes.find((h) => h.name === gp.hero)?.faction ?? '';
    }
    const visHero = showHero ? gp.hero : '';
    const visHp = showHero ? gp.hp : 0;
    const visMaxHp = showHero ? gp.maxHp : 0;
    const visRoleStr = known || !gp.alive || gp.role === '主公' ? gp.role : '';
    visRolesByAbs[abs] = visRoleStr;

    const iBase = siOff + rel * SEAT_INT_DIM;
    const fBase = sfOff + rel * SEAT_FLOAT_DIM;

    si[iBase + 0] = heroToId.get(visHero) ?? 0;
    si[iBase + 1] = factionToId.get(visFaction) ?? 0;
    si[iBase + 2] = visRoleStr ? (roleToIndex.get(visRoleStr) ?? -1) + 1 : 0;

    let weaponId = 0, armorId = 0, plusId = 0, minusId = 0;
    for (let k = 0; k < gp.equip.length; k++) {
      const cname = g.cards[gp.equip[k]].name;
      const t = cardMeta[cname]?.type;
      const cid = cardNameToId.get(cname) ?? 0;
      if (t === '武器') weaponId = cid;
      else if (t === '防具') armorId = cid;
      else if (t === '+1马') plusId = cid;
      else if (t === '-1马') minusId = cid;
    }
    si[iBase + 3] = weaponId;
    si[iBase + 4] = armorId;
    si[iBase + 5] = plusId;
    si[iBase + 6] = minusId;
    if (gp.judge.length > 0) {
      const j0 = gp.judge[0];
      const j0Name = gp.flags.delayedAs?.[j0] ?? g.cards[j0].name;
      si[iBase + 7] = cardNameToId.get(j0Name) ?? 0;
    }
    if (gp.judge.length > 1) {
      const j1 = gp.judge[1];
      const j1Name = gp.flags.delayedAs?.[j1] ?? g.cards[j1].name;
      si[iBase + 8] = cardNameToId.get(j1Name) ?? 0;
    }

    const dDist = gp.alive && selfP.alive && abs !== seat ? distance(g, seat, abs) : 0;
    sf[fBase + 0] = 1;
    sf[fBase + 1] = gp.alive ? 1 : 0;
    sf[fBase + 2] = rel === 0 ? 1 : 0;
    sf[fBase + 3] = g.active === abs ? 1 : 0;
    sf[fBase + 4] = clamp01(visHp / 5);
    sf[fBase + 5] = clamp01(visMaxHp / 5);
    sf[fBase + 6] = clamp01((visMaxHp - visHp) / 5);
    sf[fBase + 7] = gp.alive && showHero && visHp <= 1 ? 1 : 0;
    sf[fBase + 8] = clamp01(gp.hand.length / 10);
    sf[fBase + 9] = gp.flags.flipped ? 1 : 0;
    sf[fBase + 10] = gp.flags.chained ? 1 : 0;
    sf[fBase + 11] = gp.flags.silenced ? 1 : 0;
    sf[fBase + 12] = gp.alive && abs !== seat ? clamp01(dDist / 5) : 0;
    sf[fBase + 13] = gp.alive && abs !== seat && dDist <= myRange ? 1 : 0;
    sf[fBase + 14] = res && res.source === abs ? 1 : 0;
    sf[fBase + 15] = res && res.currentTarget === abs ? 1 : 0;
  }

  const { knownCount, knownDefCount } = computePublicKnownHands(g);
  const { lordAlign, relAlign } = computePublicAlignment(g.events, g.players, visRolesByAbs, seat);
  const lordAbs = g.players.findIndex((p) => p.role === '主公');
  for (let rel = 0; rel < n; rel++) {
    const abs = (seat + rel) % n;
    const fBase = sfOff + rel * SEAT_FLOAT_DIM;
    const ra = relAlign[abs];
    sf[fBase + 16] = clamp01((lordAlign[abs] + 1) * 0.5);
    sf[fBase + 17] = clamp01((ra + 1) * 0.5);
    sf[fBase + 18] = ra >= 0.35 ? 1 : 0;
    sf[fBase + 19] = ra <= -0.35 ? 1 : 0;
    sf[fBase + 20] = clamp01(knownCount[abs] / 4);
    sf[fBase + 21] = clamp01(knownDefCount[abs] / 2);
    sf[fBase + 22] = hasLimitedUsed(g.players[abs].flags) ? 1 : 0;
    sf[fBase + 23] = hasAwakened(g.players[abs].flags) ? 1 : 0;
  }
  writePairwiseMatrix(
    g,
    seat,
    bufs.pairFloats,
    envIdx * MAX_SEATS * MAX_SEATS * PAIR_FLOAT_DIM,
    'identity',
    visRolesByAbs,
    lordAlign,
    lordAbs,
    false,
  );

  // --- 3. Own hand cards ---
  const hiOff = envIdx * MAX_HAND * HAND_INT_DIM;
  const hi = bufs.handInts;
  hi.fill(0, hiOff, hiOff + MAX_HAND * HAND_INT_DIM);
  const handCount = Math.min(selfP.hand.length, MAX_HAND);
  for (let i = 0; i < handCount; i++) {
    const c = g.cards[selfP.hand[i]];
    const base = hiOff + i * HAND_INT_DIM;
    hi[base + 0] = cardNameToId.get(c.name) ?? 0;
    hi[base + 1] = cardTypeToId.get(cardMeta[c.name]?.type ?? '无') ?? 0;
    hi[base + 2] = suitToId.get(c.suit) ?? 0;
    hi[base + 3] = c.rank;
  }

  // --- 4. Recent public events ---
  const eiOff = envIdx * MAX_EVENTS * EVENT_INT_DIM;
  const ei = bufs.eventInts;
  ei.fill(0, eiOff, eiOff + MAX_EVENTS * EVENT_INT_DIM);
  const events = g.events;
  if (events && events.length > 0) {
    const startEv = Math.max(0, events.length - MAX_EVENTS);
    for (let i = startEv; i < events.length; i++) {
      const ev = events[i];
      const base = eiOff + (i - startEv) * EVENT_INT_DIM;
      ei[base + 0] = eventTypeToId.get(ev.type) ?? 0;
      ei[base + 1] = relSeat(ev.from, seat, n);
      ei[base + 2] = relSeat(ev.to, seat, n);
      ei[base + 3] = lookupSymbolId(ev.label);
      ei[base + 4] = eventStageToId.get(ev.stage ?? 'none') ?? 0;
      const amt = ev.amount ?? 0;
      ei[base + 5] = amt < 0 ? 0 : amt > 5 ? 5 : amt;
    }
  }

  // --- 5. Legal candidate options ---
  const oiOff = envIdx * MAX_OPTIONS * OPT_INT_DIM;
  const ofOff = envIdx * MAX_OPTIONS * OPT_FLOAT_DIM;
  const oi = bufs.optInts;
  const of = bufs.optFloats;
  oi.fill(0, oiOff, oiOff + MAX_OPTIONS * OPT_INT_DIM);
  of.fill(0, ofOff, ofOff + MAX_OPTIONS * OPT_FLOAT_DIM);

  const rawOptions = d.options;
  const numOpts = Math.min(rawOptions.length, MAX_OPTIONS);
  const optionIds = new Array<string>(numOpts);
  let hasEnd = false;
  for (let k = 0; k < numOpts; k++) {
    optionIds[k] = rawOptions[k].id;
    if (rawOptions[k].id === 'end') hasEnd = true;
  }

  const visibleCards = new Set<number>(selfP.hand);
  for (let i = 0; i < n; i++) {
    const p = g.players[i];
    for (let k = 0; k < p.equip.length; k++) visibleCards.add(p.equip[k]);
    for (let k = 0; k < p.judge.length; k++) visibleCards.add(p.judge[k]);
  }
  if (g.reveals) {
    for (let i = 0; i < g.reveals.length; i++) {
      const cards = g.reveals[i].cards;
      for (let k = 0; k < cards.length; k++) {
        const c = cards[k] as { id?: number };
        if (typeof c.id === 'number') visibleCards.add(c.id);
      }
    }
  }

  let validCount = 0;
  const promptSkillSym = extractPromptSkillId(d.prompt, false);
  for (let k = 0; k < numOpts; k++) {
    const o = rawOptions[k];
    const colon = o.id.indexOf(':');
    const prefix = colon >= 0 ? o.id.slice(0, colon) : o.id;
    const pId = prefixToId.get(prefix) ?? 0;
    const cId = cardIdFromOption(o.id);
    const cardObj =
      cId !== undefined && (visibleCards.has(cId) || prefix === 'top' || prefix === 'bottom' || prefix === 'pick')
        ? g.cards[cId]
        : undefined;
    const targetAbs = targetSeatFromOption(o.id, o.label, n, g.players);
    const tRel = relSeat(targetAbs, seat, n);
    let symId = 0;
    if (prefix === 'hero') symId = lookupSymbolId(o.id.slice(5));
    else if (prefix === 'skill') symId = lookupSymbolId(o.id.slice(6));
    else if (cardObj) symId = lookupSymbolId(cardObj.name);
    else {
      const head = o.label.split(/[ ·：（(]/)[0];
      symId = lookupSymbolId(head);
    }

    const iBase = oiOff + k * OPT_INT_DIM;
    const fBase = ofOff + k * OPT_FLOAT_DIM;
    oi[iBase + 0] = pId;
    oi[iBase + 1] = cardObj ? (cardNameToId.get(cardObj.name) ?? 0) : 0;
    oi[iBase + 2] = cardObj ? (suitToId.get(cardObj.suit) ?? 0) : 0;
    oi[iBase + 3] = cardObj ? cardObj.rank : 0;
    oi[iBase + 4] = tRel;
    oi[iBase + 5] = symId;
    oi[iBase + 6] = promptType;
    oi[iBase + 7] = promptSkillSym;

    const blocked = hasEnd && o.id !== 'end' && blockedPlayOpts && blockedPlayOpts.has(o.id);
    of[fBase + 0] = blocked ? 0 : 1;
    if (!blocked) validCount++;
    of[fBase + 1] = CONSERVATIVE_PREFIXES.has(prefix) ? 1 : 0;
    of[fBase + 2] = cardObj && AGGRESSIVE_CARDS.has(cardObj.name) ? 1 : 0;
    of[fBase + 3] = cardObj && DEFENSIVE_CARDS.has(cardObj.name) ? 1 : 0;

    if (targetAbs !== undefined && targetAbs >= 0 && targetAbs < n) {
      const tVisRole = visRolesByAbs[targetAbs];
      const tPlayer = g.players[targetAbs];
      const tRelAlign = relAlign[targetAbs];
      const knownA = isKnownIdentityAlly(selfP.role, tVisRole, targetAbs === seat) ? 1 : 0;
      const knownE = isKnownIdentityEnemy(selfP.role, tVisRole, targetAbs === seat) ? 1 : 0;
      of[fBase + 4] = Math.max(knownA, clamp01(Math.max(0, tRelAlign)));
      of[fBase + 5] = Math.max(knownE, clamp01(Math.max(0, -tRelAlign)));
      of[fBase + 6] = tPlayer.alive && tPlayer.hp <= 1 ? 1 : 0;
    }
    of[fBase + 7] = selfP.hp < selfP.maxHp && cardObj?.name === '桃' ? 1 : 0;
  }
  if (validCount === 0 && numOpts > 0) {
    for (let k = 0; k < numOpts; k++) of[ofOff + k * OPT_FLOAT_DIM + 0] = 1;
  }

  bufs.seats[envIdx] = seat;
  bufs.numOptions[envIdx] = numOpts;

  // --- 6. Privileged Critic & Role-Belief Labels (training only) ---
  const trOff = envIdx * MAX_SEATS;
  const omOff = envIdx * MAX_SEATS * OMNI_SEAT_FLOAT_DIM;
  bufs.trueRoles.fill(-1, trOff, trOff + MAX_SEATS);
  bufs.omniSeatFloats.fill(0, omOff, omOff + MAX_SEATS * OMNI_SEAT_FLOAT_DIM);

  if (includePrivileged) {
    for (let rel = 0; rel < n; rel++) {
      const abs = (seat + rel) % n;
      const gp = g.players[abs];
      const rIdx = roleToIndex.get(gp.role) ?? -1;
      bufs.trueRoles[trOff + rel] = rIdx;
      const base = omOff + rel * OMNI_SEAT_FLOAT_DIM;
      if (rIdx >= 0) bufs.omniSeatFloats[base + rIdx] = 1;
      let slash = 0, dodge = 0, peach = 0, nullify = 0, trick = 0, equip = 0, redC = 0, blackC = 0;
      for (let k = 0; k < gp.hand.length; k++) {
        const c = g.cards[gp.hand[k]];
        const t = cardMeta[c.name]?.type;
        if (c.name === '杀' || c.name === '火杀' || c.name === '雷杀') slash++;
        else if (c.name === '闪') dodge++;
        else if (c.name === '桃') peach++;
        else if (c.name === '无懈可击') nullify++;
        if (t === '锦囊' || t === '延时') trick++;
        if (t === '武器' || t === '防具' || t === '+1马' || t === '-1马') equip++;
        if (c.suit === '红桃' || c.suit === '方块') redC++;
        else blackC++;
      }
      bufs.omniSeatFloats[base + 4] = clamp01(slash / 4);
      bufs.omniSeatFloats[base + 5] = clamp01(dodge / 4);
      bufs.omniSeatFloats[base + 6] = clamp01(peach / 3);
      bufs.omniSeatFloats[base + 7] = clamp01(nullify / 2);
      bufs.omniSeatFloats[base + 8] = clamp01(trick / 4);
      bufs.omniSeatFloats[base + 9] = clamp01(equip / 4);
      bufs.omniSeatFloats[base + 10] = clamp01(redC / 6);
      bufs.omniSeatFloats[base + 11] = clamp01(blackC / 6);
    }
  }

  return { seat, numOptions: numOpts, optionIds };
}

const singleBuf = allocBatchBuffers(1, 'identity');
const singleKgBuf = allocBatchBuffers(1, 'kingdoms');
const singleCompBuf = allocBatchBuffers(1, 'duel1v1');

/**
 * Zero-clone legal featurizer specifically for Kingdoms (国战) mode.
 */
export function encodeKingdomDecisionInto(
  g: Game,
  bufs: BinaryBatchBuffers,
  envIdx: number,
  includePrivileged = true,
  blockedPlayOpts?: Set<string>,
): { seat: number; numOptions: number; optionIds: string[] } {
  const d = g.decision;
  if (!d) throw new Error('encodeKingdomDecisionInto called when g.decision is null');
  const seat = d.seat;
  const n = g.players.length;
  const selfP = g.players[seat];
  const promptType = classifyKingdomPrompt(d.prompt);
  const res = g.resolutionStack?.length ? g.resolutionStack[g.resolutionStack.length - 1] : g.lastResolution;

  const myPrivateFaction = selfP.kingdom ? (kingdomHero(selfP.kingdom.head)?.faction ?? '') : '';
  const myEffectiveSide = selfP.role || myPrivateFaction;
  const iAmAmbitionist = selfP.role.startsWith('野心家');

  // --- 1. Global features [GLOBAL_DIM = 40] ---
  const gOff = envIdx * GLOBAL_DIM;
  const gf = bufs.globalFeats;
  gf.fill(0, gOff, gOff + GLOBAL_DIM);

  const phaseIdx = PHASES.indexOf(g.phase as (typeof PHASES)[number]);
  gf[gOff + (phaseIdx >= 0 ? phaseIdx : 7)] = 1;
  gf[gOff + 8] = clamp01(g.round / 25);
  gf[gOff + 9] = clamp01(g.pile.length / 108);
  gf[gOff + 10] = clamp01(g.discard.length / 108);
  gf[gOff + 11] = n / MAX_SEATS;

  let aliveCount = 0;
  let revealedCount = 0;
  let sameFactionRevealed = 0;
  for (let i = 0; i < n; i++) {
    const p = g.players[i];
    if (p.alive) aliveCount++;
    if (p.role) {
      revealedCount++;
      if (myPrivateFaction && p.role === myPrivateFaction) sameFactionRevealed++;
    }
  }
  gf[gOff + 12] = aliveCount / MAX_SEATS;
  const myFacIdx = kgTrueFactionToIndex.get(myPrivateFaction);
  if (myFacIdx !== undefined) gf[gOff + 13 + myFacIdx] = 1;
  gf[gOff + 17] = g.active === seat ? 1 : 0;
  gf[gOff + 18] = relSeat(g.active, seat, n) / MAX_SEATS;
  gf[gOff + 19] = res && res.phase === 'resolving' ? 1 : 0;
  gf[gOff + 20] = res && res.source === seat ? 1 : 0;
  gf[gOff + 21] = res && res.currentTarget === seat ? 1 : 0;
  gf[gOff + 22] = res && res.counter ? 1 : 0;
  gf[gOff + 23] = Math.min(1.5, promptType / 18);
  gf[gOff + 24] = iAmAmbitionist ? 1 : 0;
  gf[gOff + 25] = n > 0 ? revealedCount / n : 0;
  gf[gOff + 26] = n > 0 ? sameFactionRevealed / n : 0;
  gf[gOff + 27] = g.kingdomFirstReveal ? 1 : 0;

  let dPeach = 0, dDodge = 0, dSlash = 0, dNullify = 0, dAoe = 0, dControl = 0, dIndulge = 0, dDraw2 = 0;
  const discardArr = g.discard;
  for (let i = 0; i < discardArr.length; i++) {
    const cname = g.cards[discardArr[i]]?.name;
    if (cname === '桃') dPeach++;
    else if (cname === '闪') dDodge++;
    else if (cname === '杀' || cname === '火杀' || cname === '雷杀') dSlash++;
    else if (cname === '无懈可击') dNullify++;
    else if (cname === '南蛮入侵' || cname === '万箭齐发') dAoe++;
    else if (cname === '顺手牵羊' || cname === '过河拆桥' || cname === '知己知彼') dControl++;
    else if (cname === '乐不思蜀' || cname === '兵粮寸断') dIndulge++;
    else if (cname === '无中生有' || cname === '以逸待劳' || cname === '远交近攻') dDraw2++;
  }
  gf[gOff + 28] = clamp01(dPeach / 8);
  gf[gOff + 29] = clamp01(dDodge / 15);
  gf[gOff + 30] = clamp01(dSlash / 30);
  gf[gOff + 31] = clamp01(dNullify / 4);
  gf[gOff + 32] = clamp01(dAoe / 4);
  gf[gOff + 33] = clamp01(dControl / 11);
  gf[gOff + 34] = clamp01(dIndulge / 3);
  gf[gOff + 35] = clamp01(dDraw2 / 6);
  gf[gOff + 36] = selfP.kingdom?.headShown ? 1 : 0;
  gf[gOff + 37] = selfP.kingdom?.deputyShown ? 1 : 0;
  gf[gOff + 38] = clamp01((aliveCount - 1) / 7);
  const ambitionistRisk = !selfP.role && !!myPrivateFaction && sameFactionRevealed + 1 > n / 2;
  gf[gOff + 39] = ambitionistRisk ? 1 : 0;
  writeRemainingKeyCardRatios(g, seat, gf, gOff, 40, true, false);
  writeDeepResolutionGlobals(g, res, d.prompt, promptType, d.options, gf, gOff, 48);

  // --- 2. Seat features [MAX_SEATS, 10] & [MAX_SEATS, 24] ---
  const siOff = envIdx * MAX_SEATS * KINGDOM_SEAT_INT_DIM;
  const sfOff = envIdx * MAX_SEATS * KINGDOM_SEAT_FLOAT_DIM;
  const si = bufs.seatInts;
  const sf = bufs.seatFloats;
  si.fill(0, siOff, siOff + MAX_SEATS * KINGDOM_SEAT_INT_DIM);
  sf.fill(0, sfOff, sfOff + MAX_SEATS * KINGDOM_SEAT_FLOAT_DIM);

  const myRange = selfP.alive ? attackRange(g, seat) : 1;
  const knownAllyByAbs = new Array<boolean>(n).fill(false);
  const knownEnemyByAbs = new Array<boolean>(n).fill(false);
  const visFacByAbs = new Array<string>(n).fill('');
  const { knownCount: kgKnownCnt, knownDefCount: kgKnownDefCnt } = computePublicKnownHands(g);

  for (let rel = 0; rel < n; rel++) {
    const abs = (seat + rel) % n;
    const gp = g.players[abs];
    const known = abs === seat || !!g.winner;
    const k = gp.kingdom;
    const visHead = k && (known || k.headShown) ? k.head : '';
    const visDeputy = k && (known || k.deputyShown) ? k.deputy : '';
    const visFacStr = gp.role
      ? (gp.role.startsWith('野心家') ? '野心家' : gp.role)
      : (known ? myPrivateFaction : '');
    visFacByAbs[abs] = visFacStr;
    const visFacId = kgFactionToId.get(visFacStr) ?? 0;

    const iBase = siOff + rel * KINGDOM_SEAT_INT_DIM;
    const fBase = sfOff + rel * KINGDOM_SEAT_FLOAT_DIM;

    si[iBase + 0] = kgHeroToId.get(visHead) ?? 0;
    si[iBase + 1] = visFacId;
    si[iBase + 2] = visFacId;

    let weaponId = 0, armorId = 0, plusId = 0, minusId = 0;
    for (let j = 0; j < gp.equip.length; j++) {
      const cname = g.cards[gp.equip[j]].name;
      const t = cardMeta[cname]?.type;
      const cid = cardNameToId.get(cname) ?? 0;
      if (t === '武器') weaponId = cid;
      else if (t === '防具') armorId = cid;
      else if (t === '+1马') plusId = cid;
      else if (t === '-1马') minusId = cid;
    }
    si[iBase + 3] = weaponId;
    si[iBase + 4] = armorId;
    si[iBase + 5] = plusId;
    si[iBase + 6] = minusId;
    if (gp.judge.length > 0) {
      const j0 = gp.judge[0];
      const j0Name = gp.flags.delayedAs?.[j0] ?? g.cards[j0].name;
      si[iBase + 7] = cardNameToId.get(j0Name) ?? 0;
    }
    if (gp.judge.length > 1) {
      const j1 = gp.judge[1];
      const j1Name = gp.flags.delayedAs?.[j1] ?? g.cards[j1].name;
      si[iBase + 8] = cardNameToId.get(j1Name) ?? 0;
    }
    si[iBase + 9] = kgHeroToId.get(visDeputy) ?? 0;

    const dDist = gp.alive && selfP.alive && abs !== seat ? distance(g, seat, abs) : 0;
    sf[fBase + 0] = 1;
    sf[fBase + 1] = gp.alive ? 1 : 0;
    sf[fBase + 2] = rel === 0 ? 1 : 0;
    sf[fBase + 3] = g.active === abs ? 1 : 0;
    sf[fBase + 4] = clamp01(gp.hp / 5);
    sf[fBase + 5] = clamp01(gp.maxHp / 5);
    sf[fBase + 6] = clamp01((gp.maxHp - gp.hp) / 5);
    sf[fBase + 7] = gp.alive && gp.maxHp > 0 && gp.hp <= 1 ? 1 : 0;
    sf[fBase + 8] = clamp01(gp.hand.length / 10);
    sf[fBase + 9] = gp.flags.flipped ? 1 : 0;
    sf[fBase + 10] = gp.flags.chained ? 1 : 0;
    sf[fBase + 11] = gp.flags.silenced ? 1 : 0;
    sf[fBase + 12] = gp.alive && abs !== seat ? clamp01(dDist / 5) : 0;
    sf[fBase + 13] = gp.alive && abs !== seat && dDist <= myRange ? 1 : 0;
    sf[fBase + 14] = res && res.source === abs ? 1 : 0;
    sf[fBase + 15] = res && res.currentTarget === abs ? 1 : 0;
    sf[fBase + 16] = k?.headShown ? 1 : 0;
    sf[fBase + 17] = k?.deputyShown ? 1 : 0;
    const isKnownAlly =
      rel === 0 || (!iAmAmbitionist && !!myEffectiveSide && !ambitionistRisk && gp.role === myEffectiveSide);
    const isKnownEnemy =
      rel !== 0 && !!gp.role && (iAmAmbitionist || gp.role.startsWith('野心家') || (!!myEffectiveSide && gp.role !== myEffectiveSide));
    sf[fBase + 18] = isKnownAlly ? 1 : 0;
    sf[fBase + 19] = isKnownEnemy ? 1 : 0;
    sf[fBase + 20] = clamp01(kgKnownCnt[abs] / 4);
    sf[fBase + 21] = clamp01(kgKnownDefCnt[abs] / 2);
    sf[fBase + 22] = hasLimitedUsed(gp.flags) ? 1 : 0;
    sf[fBase + 23] = k?.headShown && k?.deputyShown ? 1 : 0;
    knownAllyByAbs[abs] = isKnownAlly;
    knownEnemyByAbs[abs] = isKnownEnemy;
  }
  writePairwiseMatrix(
    g,
    seat,
    bufs.pairFloats,
    envIdx * MAX_SEATS * MAX_SEATS * PAIR_FLOAT_DIM,
    'kingdoms',
    visFacByAbs,
    new Array<number>(n).fill(0),
    -1,
    ambitionistRisk,
  );

  // --- 3. Own hand cards ---
  const hiOff = envIdx * MAX_HAND * HAND_INT_DIM;
  const hi = bufs.handInts;
  hi.fill(0, hiOff, hiOff + MAX_HAND * HAND_INT_DIM);
  const handCount = Math.min(selfP.hand.length, MAX_HAND);
  for (let i = 0; i < handCount; i++) {
    const c = g.cards[selfP.hand[i]];
    const base = hiOff + i * HAND_INT_DIM;
    hi[base + 0] = cardNameToId.get(c.name) ?? 0;
    hi[base + 1] = cardTypeToId.get(cardMeta[c.name]?.type ?? '无') ?? 0;
    hi[base + 2] = suitToId.get(c.suit) ?? 0;
    hi[base + 3] = c.rank;
  }

  // --- 4. Recent public events ---
  const eiOff = envIdx * MAX_EVENTS * EVENT_INT_DIM;
  const ei = bufs.eventInts;
  ei.fill(0, eiOff, eiOff + MAX_EVENTS * EVENT_INT_DIM);
  const events = g.events;
  if (events && events.length > 0) {
    const startEv = Math.max(0, events.length - MAX_EVENTS);
    for (let i = startEv; i < events.length; i++) {
      const ev = events[i];
      const base = eiOff + (i - startEv) * EVENT_INT_DIM;
      ei[base + 0] = eventTypeToId.get(ev.type) ?? 0;
      ei[base + 1] = relSeat(ev.from, seat, n);
      ei[base + 2] = relSeat(ev.to, seat, n);
      ei[base + 3] = lookupKgSymbolId(ev.label);
      ei[base + 4] = eventStageToId.get(ev.stage ?? 'none') ?? 0;
      const amt = ev.amount ?? 0;
      ei[base + 5] = amt < 0 ? 0 : amt > 5 ? 5 : amt;
    }
  }

  // --- 5. Legal candidate options ---
  const oiOff = envIdx * MAX_OPTIONS * OPT_INT_DIM;
  const ofOff = envIdx * MAX_OPTIONS * OPT_FLOAT_DIM;
  const oi = bufs.optInts;
  const of = bufs.optFloats;
  oi.fill(0, oiOff, oiOff + MAX_OPTIONS * OPT_INT_DIM);
  of.fill(0, ofOff, ofOff + MAX_OPTIONS * OPT_FLOAT_DIM);

  const rawOptions = d.options;
  const numOpts = Math.min(rawOptions.length, MAX_OPTIONS);
  const optionIds = new Array<string>(numOpts);
  let hasEnd = false;
  for (let k = 0; k < numOpts; k++) {
    optionIds[k] = rawOptions[k].id;
    if (rawOptions[k].id === 'end') hasEnd = true;
  }

  const visibleCards = new Set<number>(selfP.hand);
  for (let i = 0; i < n; i++) {
    const p = g.players[i];
    for (let k = 0; k < p.equip.length; k++) visibleCards.add(p.equip[k]);
    for (let k = 0; k < p.judge.length; k++) visibleCards.add(p.judge[k]);
  }
  if (g.reveals) {
    for (let i = 0; i < g.reveals.length; i++) {
      const cards = g.reveals[i].cards;
      for (let k = 0; k < cards.length; k++) {
        const c = cards[k] as { id?: number };
        if (typeof c.id === 'number') visibleCards.add(c.id);
      }
    }
  }

  let validCount = 0;
  const kgPromptSkillSym = extractPromptSkillId(d.prompt, true);
  for (let k = 0; k < numOpts; k++) {
    const o = rawOptions[k];
    const colon = o.id.indexOf(':');
    const prefix = colon >= 0 ? o.id.slice(0, colon) : o.id;
    const pId = kgPrefixToId.get(prefix) ?? 0;

    let innerId = o.id;
    if (prefix === 'kg') {
      const parts = o.id.split(':');
      if (parts.length >= 3) innerId = parts.slice(2).join(':');
    }

    const cId = cardIdFromOption(innerId);
    const cardObj =
      cId !== undefined && (visibleCards.has(cId) || innerId.startsWith('top:') || innerId.startsWith('bottom:') || innerId.startsWith('pick:'))
        ? g.cards[cId]
        : undefined;

    let targetAbs: number | undefined;
    if (prefix === 'kgRange') {
      const tail = o.id.split(':')[2];
      if (tail !== undefined && /^\d+$/.test(tail)) targetAbs = Number(tail);
    }
    if (targetAbs === undefined) {
      targetAbs = targetSeatFromOption(innerId, o.label, n, g.players);
    }
    const tRel = relSeat(targetAbs, seat, n);

    let symId = 0;
    let isPairSynergy = false;
    if (prefix === 'kgHero') {
      const heroName = o.id.slice(7);
      symId = lookupKgSymbolId(heroName);
      if (selfP.kingdom?.head) {
        isPairSynergy = isPerfectPair(selfP.kingdom.head, heroName);
      }
    } else if (innerId.startsWith('skill:')) {
      symId = lookupKgSymbolId(innerId.slice(6));
    } else if (cardObj) {
      symId = lookupKgSymbolId(cardObj.name);
    } else {
      const head = o.label.split(/[ ·：（(]/)[0];
      symId = lookupKgSymbolId(head);
    }

    const iBase = oiOff + k * OPT_INT_DIM;
    const fBase = ofOff + k * OPT_FLOAT_DIM;
    oi[iBase + 0] = pId;
    oi[iBase + 1] = cardObj ? (cardNameToId.get(cardObj.name) ?? 0) : 0;
    oi[iBase + 2] = cardObj ? (suitToId.get(cardObj.suit) ?? 0) : 0;
    oi[iBase + 3] = cardObj ? cardObj.rank : 0;
    oi[iBase + 4] = tRel;
    oi[iBase + 5] = symId;
    oi[iBase + 6] = promptType;
    oi[iBase + 7] = kgPromptSkillSym;

    const blocked = hasEnd && o.id !== 'end' && blockedPlayOpts && blockedPlayOpts.has(o.id);
    of[fBase + 0] = blocked ? 0 : 1;
    if (!blocked) validCount++;
    of[fBase + 1] = CONSERVATIVE_PREFIXES.has(prefix) ? 1 : 0;
    of[fBase + 2] = cardObj && AGGRESSIVE_CARDS.has(cardObj.name) ? 1 : 0;
    of[fBase + 3] = cardObj && DEFENSIVE_CARDS.has(cardObj.name) ? 1 : 0;

    if (targetAbs !== undefined && targetAbs >= 0 && targetAbs < n) {
      const tPlayer = g.players[targetAbs];
      of[fBase + 4] = knownAllyByAbs[targetAbs] ? 1 : 0;
      of[fBase + 5] = knownEnemyByAbs[targetAbs] ? 1 : 0;
      of[fBase + 6] = tPlayer.alive && tPlayer.hp <= 1 ? 1 : 0;
    }
    of[fBase + 7] = isPairSynergy ? 1 : 0;
  }
  if (validCount === 0 && numOpts > 0) {
    for (let k = 0; k < numOpts; k++) of[ofOff + k * OPT_FLOAT_DIM + 0] = 1;
  }

  bufs.seats[envIdx] = seat;
  bufs.numOptions[envIdx] = numOpts;

  // --- 6. Privileged Critic & True-Faction Belief Labels (training only) ---
  const trOff = envIdx * MAX_SEATS;
  const omOff = envIdx * MAX_SEATS * OMNI_SEAT_FLOAT_DIM;
  bufs.trueRoles.fill(-1, trOff, trOff + MAX_SEATS);
  bufs.omniSeatFloats.fill(0, omOff, omOff + MAX_SEATS * OMNI_SEAT_FLOAT_DIM);

  if (includePrivileged) {
    for (let rel = 0; rel < n; rel++) {
      const abs = (seat + rel) % n;
      const gp = g.players[abs];
      const trueFac = gp.kingdom ? (kingdomHero(gp.kingdom.head)?.faction ?? '') : '';
      const fIdx = kgTrueFactionToIndex.get(trueFac) ?? -1;
      bufs.trueRoles[trOff + rel] = fIdx;
      const base = omOff + rel * OMNI_SEAT_FLOAT_DIM;
      if (fIdx >= 0) bufs.omniSeatFloats[base + fIdx] = 1;
      let slash = 0, dodge = 0, peach = 0, nullify = 0, trick = 0, equip = 0, redC = 0, blackC = 0;
      for (let k = 0; k < gp.hand.length; k++) {
        const c = g.cards[gp.hand[k]];
        const t = cardMeta[c.name]?.type;
        if (c.name === '杀' || c.name === '火杀' || c.name === '雷杀') slash++;
        else if (c.name === '闪') dodge++;
        else if (c.name === '桃') peach++;
        else if (c.name === '无懈可击') nullify++;
        if (t === '锦囊' || t === '延时') trick++;
        if (t === '武器' || t === '防具' || t === '+1马' || t === '-1马') equip++;
        if (c.suit === '红桃' || c.suit === '方块') redC++;
        else blackC++;
      }
      bufs.omniSeatFloats[base + 4] = clamp01(slash / 4);
      bufs.omniSeatFloats[base + 5] = clamp01(dodge / 4);
      bufs.omniSeatFloats[base + 6] = clamp01(peach / 3);
      bufs.omniSeatFloats[base + 7] = clamp01(nullify / 2);
      bufs.omniSeatFloats[base + 8] = clamp01(trick / 4);
      bufs.omniSeatFloats[base + 9] = clamp01(equip / 4);
      bufs.omniSeatFloats[base + 10] = clamp01(redC / 6);
      bufs.omniSeatFloats[base + 11] = clamp01(blackC / 6);
    }
  }

  return { seat, numOptions: numOpts, optionIds };
}

/**
 * Zero-clone legal featurizer for Competitive modes (`duel1v1`, `team2v2`, `team3v3`).
 * Encodes public team alignment (暖色/冷色), 3v3 commander & round-acted status,
 * 1v1 reserve roster size, 2v2/3v3 visible teammate hands, and pick-general / unit scheduling.
 */
export function encodeCompetitiveDecisionInto(
  g: Game,
  bufs: BinaryBatchBuffers,
  envIdx: number,
  includePrivileged = true,
  blockedPlayOpts?: Set<string>,
): { seat: number; numOptions: number; optionIds: string[] } {
  const d = g.decision;
  if (!d) throw new Error('encodeCompetitiveDecisionInto called when g.decision is null');
  const seat = d.seat;
  const n = g.players.length;
  const selfP = g.players[seat];
  const promptType = classifyPrompt(d.prompt);
  const res = g.resolutionStack?.length ? g.resolutionStack[g.resolutionStack.length - 1] : g.lastResolution;
  const comp = g.competition;
  const isDuel = g.mode === 'duel1v1';
  const is3v3 = g.mode === 'team3v3';
  const isCommander = (idx: number) => is3v3 && (idx === 1 || idx === 4);

  // --- 1. Global features [GLOBAL_DIM = 40] ---
  const gOff = envIdx * GLOBAL_DIM;
  const gf = bufs.globalFeats;
  gf.fill(0, gOff, gOff + GLOBAL_DIM);

  const phaseIdx = PHASES.indexOf(g.phase as (typeof PHASES)[number]);
  gf[gOff + (phaseIdx >= 0 ? phaseIdx : 7)] = 1;
  gf[gOff + 8] = clamp01(g.round / 25);
  gf[gOff + 9] = clamp01(g.pile.length / 108);
  gf[gOff + 10] = clamp01(g.discard.length / 108);
  gf[gOff + 11] = n / MAX_SEATS;

  let aliveCount = 0;
  let allyHpSum = 0, enemyHpSum = 0;
  let unactedAllies = 0, aliveAllies = 0;
  const actedSet = new Set(comp?.acted ?? []);
  for (let i = 0; i < n; i++) {
    const p = g.players[i];
    if (p.alive) aliveCount++;
    const hpVal = p.alive ? Math.max(0, p.hp) : 0;
    if (p.role === selfP.role) {
      allyHpSum += hpVal;
      if (p.alive) {
        aliveAllies++;
        if (!actedSet.has(i)) unactedAllies++;
      }
    } else {
      enemyHpSum += hpVal;
    }
  }
  gf[gOff + 12] = aliveCount / MAX_SEATS;
  gf[gOff + 13] = selfP.role === '暖色' ? 1 : 0;
  gf[gOff + 14] = selfP.role === '冷色' ? 1 : 0;
  gf[gOff + 15] = isDuel ? 1 : 0;
  gf[gOff + 16] = is3v3 ? 1 : 0;
  gf[gOff + 17] = g.active === seat ? 1 : 0;
  gf[gOff + 18] = relSeat(g.active, seat, n) / MAX_SEATS;
  gf[gOff + 19] = res && res.phase === 'resolving' ? 1 : 0;
  gf[gOff + 20] = res && res.source === seat ? 1 : 0;
  gf[gOff + 21] = res && res.currentTarget === seat ? 1 : 0;
  gf[gOff + 22] = res && res.counter ? 1 : 0;
  gf[gOff + 23] = Math.min(1.5, promptType / 18);
  gf[gOff + 24] = isCommander(seat) ? 1 : 0;

  const myReserves = isDuel && comp ? (comp.lineup[seat]?.length ?? 0) : 0;
  const enemyReserves = isDuel && comp ? (comp.lineup[1 - seat]?.length ?? 0) : 0;
  gf[gOff + 25] = clamp01(myReserves / 2);
  gf[gOff + 26] = clamp01(enemyReserves / 2);
  gf[gOff + 27] = aliveAllies > 0 ? unactedAllies / aliveAllies : 0;

  let dPeach = 0, dDodge = 0, dSlash = 0, dNullify = 0, dAoe = 0, dControl = 0, dIndulge = 0, dDraw2 = 0;
  const discardArr = g.discard;
  for (let i = 0; i < discardArr.length; i++) {
    const cname = g.cards[discardArr[i]]?.name;
    if (cname === '桃') dPeach++;
    else if (cname === '闪') dDodge++;
    else if (cname === '杀' || cname === '火杀' || cname === '雷杀') dSlash++;
    else if (cname === '无懈可击') dNullify++;
    else if (cname === '南蛮入侵' || cname === '万箭齐发') dAoe++;
    else if (cname === '顺手牵羊' || cname === '过河拆桥') dControl++;
    else if (cname === '乐不思蜀' || cname === '兵粮寸断') dIndulge++;
    else if (cname === '无中生有') dDraw2++;
  }
  gf[gOff + 28] = clamp01(dPeach / 8);
  gf[gOff + 29] = clamp01(dDodge / 15);
  gf[gOff + 30] = clamp01(dSlash / 30);
  gf[gOff + 31] = clamp01(dNullify / 4);
  gf[gOff + 32] = clamp01(dAoe / 4);
  gf[gOff + 33] = clamp01(dControl / 11);
  gf[gOff + 34] = clamp01(dIndulge / 3);
  gf[gOff + 35] = clamp01(dDraw2 / 4);
  gf[gOff + 36] = g.active === seat ? clamp01((g.turn?.slashes ?? 0) / 3) : 0;
  let hasCrossbow = selfP.hero === '张飞';
  if (!hasCrossbow) {
    for (let i = 0; i < selfP.equip.length; i++) {
      if (g.cards[selfP.equip[i]].name === '诸葛连弩') { hasCrossbow = true; break; }
    }
  }
  gf[gOff + 37] = hasCrossbow ? 1 : 0;
  gf[gOff + 38] = clamp01((aliveCount - 1) / 5);
  if (is3v3) {
    const myCmd = seat < 3 ? 1 : 4;
    const enCmd = 5 - myCmd;
    gf[gOff + 39] = clamp01(0.5 + (g.players[myCmd].hp - g.players[enCmd].hp) / 10);
  } else {
    gf[gOff + 39] = clamp01(0.5 + (allyHpSum - enemyHpSum) / 10);
  }
  writeRemainingKeyCardRatios(g, seat, gf, gOff, 40, false, true);
  writeDeepResolutionGlobals(g, res, d.prompt, promptType, d.options, gf, gOff, 48);

  // --- 2. Seat features rotated around self [MAX_SEATS, 9] & [MAX_SEATS, 28] ---
  const siOff = envIdx * MAX_SEATS * SEAT_INT_DIM;
  const sfOff = envIdx * MAX_SEATS * COMP_SEAT_FLOAT_DIM;
  const si = bufs.seatInts;
  const sf = bufs.seatFloats;
  si.fill(0, siOff, siOff + MAX_SEATS * SEAT_INT_DIM);
  sf.fill(0, sfOff, sfOff + MAX_SEATS * COMP_SEAT_FLOAT_DIM);

  const myRange = selfP.alive ? attackRange(g, seat) : 1;
  const isDraft = g.phase === '选将';
  const compRolesByAbs = g.players.map((p) => p.role);
  const { knownCount: compKnownCnt, knownDefCount: compKnownDefCnt } = computePublicKnownHands(g);

  for (let rel = 0; rel < n; rel++) {
    const abs = (seat + rel) % n;
    const gp = g.players[abs];
    const known = abs === seat || !!g.winner || teammateHand(g, seat, abs);
    const showHero = !isDraft || known;
    const visHero = showHero ? gp.hero : '';
    const visFaction = showHero ? gp.faction : '';
    const visHp = showHero ? gp.hp : 0;
    const visMaxHp = showHero ? gp.maxHp : 0;

    const iBase = siOff + rel * SEAT_INT_DIM;
    const fBase = sfOff + rel * COMP_SEAT_FLOAT_DIM;

    si[iBase + 0] = heroToId.get(visHero) ?? 0;
    si[iBase + 1] = factionToId.get(visFaction) ?? 0;
    si[iBase + 2] = gp.role === '暖色' ? 1 : gp.role === '冷色' ? 2 : 0;

    let weaponId = 0, armorId = 0, plusId = 0, minusId = 0;
    for (let k = 0; k < gp.equip.length; k++) {
      const cname = g.cards[gp.equip[k]].name;
      const t = cardMeta[cname]?.type;
      const cid = cardNameToId.get(cname) ?? 0;
      if (t === '武器') weaponId = cid;
      else if (t === '防具') armorId = cid;
      else if (t === '+1马') plusId = cid;
      else if (t === '-1马') minusId = cid;
    }
    si[iBase + 3] = weaponId;
    si[iBase + 4] = armorId;
    si[iBase + 5] = plusId;
    si[iBase + 6] = minusId;
    if (gp.judge.length > 0) {
      const j0 = gp.judge[0];
      const j0Name = gp.flags.delayedAs?.[j0] ?? g.cards[j0].name;
      si[iBase + 7] = cardNameToId.get(j0Name) ?? 0;
    }
    if (gp.judge.length > 1) {
      const j1 = gp.judge[1];
      const j1Name = gp.flags.delayedAs?.[j1] ?? g.cards[j1].name;
      si[iBase + 8] = cardNameToId.get(j1Name) ?? 0;
    }

    const dDist = gp.alive && selfP.alive && abs !== seat ? distance(g, seat, abs) : 0;
    const isAlly = gp.role === selfP.role;
    sf[fBase + 0] = 1;
    sf[fBase + 1] = gp.alive ? 1 : 0;
    sf[fBase + 2] = rel === 0 ? 1 : 0;
    sf[fBase + 3] = g.active === abs ? 1 : 0;
    sf[fBase + 4] = clamp01(visHp / 5);
    sf[fBase + 5] = clamp01(visMaxHp / 5);
    sf[fBase + 6] = clamp01((visMaxHp - visHp) / 5);
    sf[fBase + 7] = gp.alive && showHero && visHp <= 1 ? 1 : 0;
    sf[fBase + 8] = clamp01(gp.hand.length / 10);
    sf[fBase + 9] = gp.flags.flipped ? 1 : 0;
    sf[fBase + 10] = gp.flags.chained ? 1 : 0;
    sf[fBase + 11] = gp.flags.silenced ? 1 : 0;
    sf[fBase + 12] = gp.alive && abs !== seat ? clamp01(dDist / 5) : 0;
    sf[fBase + 13] = gp.alive && abs !== seat && dDist <= myRange ? 1 : 0;
    sf[fBase + 14] = res && res.source === abs ? 1 : 0;
    sf[fBase + 15] = res && res.currentTarget === abs ? 1 : 0;
    // Competitive extended slots [16..23]
    sf[fBase + 16] = isAlly ? 1 : 0;
    sf[fBase + 17] = isAlly ? 0 : 1;
    sf[fBase + 18] = isCommander(abs) ? 1 : 0;
    sf[fBase + 19] = actedSet.has(abs) ? 1 : 0;
    sf[fBase + 20] = isDuel && comp ? clamp01((comp.lineup[abs]?.length ?? 0) / 2) : 0;

    if (abs !== seat && teammateHand(g, seat, abs)) {
      let aSlash = 0, aDodge = 0, aSave = 0;
      for (let k = 0; k < gp.hand.length; k++) {
        const cn = g.cards[gp.hand[k]].name;
        if (cn === '杀' || cn === '火杀' || cn === '雷杀') aSlash++;
        else if (cn === '闪') aDodge++;
        else if (cn === '桃' || cn === '无懈可击') aSave++;
      }
      sf[fBase + 21] = clamp01(aSlash / 4);
      sf[fBase + 22] = clamp01(aDodge / 4);
      sf[fBase + 23] = clamp01(aSave / 4);
    }
    sf[fBase + 24] = clamp01(compKnownCnt[abs] / 4);
    sf[fBase + 25] = clamp01(compKnownDefCnt[abs] / 2);
    sf[fBase + 26] = hasLimitedUsed(gp.flags) ? 1 : 0;
    sf[fBase + 27] = hasAwakened(gp.flags) ? 1 : 0;
  }
  writePairwiseMatrix(
    g,
    seat,
    bufs.pairFloats,
    envIdx * MAX_SEATS * MAX_SEATS * PAIR_FLOAT_DIM,
    'comp',
    compRolesByAbs,
    new Array<number>(n).fill(0),
    -1,
    false,
  );

  // --- 3. Own hand cards ---
  const hiOff = envIdx * MAX_HAND * HAND_INT_DIM;
  const hi = bufs.handInts;
  hi.fill(0, hiOff, hiOff + MAX_HAND * HAND_INT_DIM);
  const handCount = Math.min(selfP.hand.length, MAX_HAND);
  for (let i = 0; i < handCount; i++) {
    const c = g.cards[selfP.hand[i]];
    const base = hiOff + i * HAND_INT_DIM;
    hi[base + 0] = cardNameToId.get(c.name) ?? 0;
    hi[base + 1] = cardTypeToId.get(cardMeta[c.name]?.type ?? '无') ?? 0;
    hi[base + 2] = suitToId.get(c.suit) ?? 0;
    hi[base + 3] = c.rank;
  }

  // --- 4. Recent public events ---
  const eiOff = envIdx * MAX_EVENTS * EVENT_INT_DIM;
  const ei = bufs.eventInts;
  ei.fill(0, eiOff, eiOff + MAX_EVENTS * EVENT_INT_DIM);
  const events = g.events;
  if (events && events.length > 0) {
    const startEv = Math.max(0, events.length - MAX_EVENTS);
    for (let i = startEv; i < events.length; i++) {
      const ev = events[i];
      const base = eiOff + (i - startEv) * EVENT_INT_DIM;
      ei[base + 0] = eventTypeToId.get(ev.type) ?? 0;
      ei[base + 1] = relSeat(ev.from, seat, n);
      ei[base + 2] = relSeat(ev.to, seat, n);
      ei[base + 3] = lookupSymbolId(ev.label);
      ei[base + 4] = eventStageToId.get(ev.stage ?? 'none') ?? 0;
      const amt = ev.amount ?? 0;
      ei[base + 5] = amt < 0 ? 0 : amt > 5 ? 5 : amt;
    }
  }

  // --- 5. Legal candidate options ---
  const oiOff = envIdx * MAX_OPTIONS * OPT_INT_DIM;
  const ofOff = envIdx * MAX_OPTIONS * OPT_FLOAT_DIM;
  const oi = bufs.optInts;
  const of = bufs.optFloats;
  oi.fill(0, oiOff, oiOff + MAX_OPTIONS * OPT_INT_DIM);
  of.fill(0, ofOff, ofOff + MAX_OPTIONS * OPT_FLOAT_DIM);

  const rawOptions = d.options;
  const numOpts = Math.min(rawOptions.length, MAX_OPTIONS);
  const optionIds = new Array<string>(numOpts);
  let hasEnd = false;
  for (let k = 0; k < numOpts; k++) {
    optionIds[k] = rawOptions[k].id;
    if (rawOptions[k].id === 'end') hasEnd = true;
  }

  const visibleCards = new Set<number>(selfP.hand);
  for (let i = 0; i < n; i++) {
    const p = g.players[i];
    if (i !== seat && teammateHand(g, seat, i)) {
      for (let k = 0; k < p.hand.length; k++) visibleCards.add(p.hand[k]);
    }
    for (let k = 0; k < p.equip.length; k++) visibleCards.add(p.equip[k]);
    for (let k = 0; k < p.judge.length; k++) visibleCards.add(p.judge[k]);
  }
  if (g.reveals) {
    for (let i = 0; i < g.reveals.length; i++) {
      const cards = g.reveals[i].cards;
      for (let k = 0; k < cards.length; k++) {
        const c = cards[k] as { id?: number };
        if (typeof c.id === 'number') visibleCards.add(c.id);
      }
    }
  }

  let validCount = 0;
  const compPromptSkillSym = extractPromptSkillId(d.prompt, false);
  for (let k = 0; k < numOpts; k++) {
    const o = rawOptions[k];
    const colon = o.id.indexOf(':');
    const prefix = colon >= 0 ? o.id.slice(0, colon) : o.id;
    const pId = prefixToId.get(prefix) ?? 0;
    const cId = cardIdFromOption(o.id);
    const cardObj =
      cId !== undefined && (visibleCards.has(cId) || prefix === 'top' || prefix === 'bottom' || prefix === 'pick')
        ? g.cards[cId]
        : undefined;
    const targetAbs = targetSeatFromOption(o.id, o.label, n, g.players);
    const tRel = relSeat(targetAbs, seat, n);

    let symId = 0;
    let isOpenPoolHero = false;
    if (prefix === 'hero') symId = lookupSymbolId(o.id.slice(5));
    else if (prefix === 'pick-general') {
      if (!o.label.startsWith('暗将')) {
        symId = lookupSymbolId(o.label.trim());
        isOpenPoolHero = true;
      }
    } else if (prefix === 'skill') symId = lookupSymbolId(o.id.slice(6));
    else if (cardObj) symId = lookupSymbolId(cardObj.name);
    else {
      const head = o.label.split(/[ ·：（(]/)[0];
      symId = lookupSymbolId(head);
    }

    const iBase = oiOff + k * OPT_INT_DIM;
    const fBase = ofOff + k * OPT_FLOAT_DIM;
    oi[iBase + 0] = pId;
    oi[iBase + 1] = cardObj ? (cardNameToId.get(cardObj.name) ?? 0) : 0;
    oi[iBase + 2] = cardObj ? (suitToId.get(cardObj.suit) ?? 0) : 0;
    oi[iBase + 3] = cardObj ? cardObj.rank : 0;
    oi[iBase + 4] = tRel;
    oi[iBase + 5] = symId;
    oi[iBase + 6] = promptType;
    oi[iBase + 7] = compPromptSkillSym;

    const blocked = hasEnd && o.id !== 'end' && blockedPlayOpts && blockedPlayOpts.has(o.id);
    of[fBase + 0] = blocked ? 0 : 1;
    if (!blocked) validCount++;
    of[fBase + 1] = CONSERVATIVE_PREFIXES.has(prefix) ? 1 : 0;
    of[fBase + 2] = cardObj && AGGRESSIVE_CARDS.has(cardObj.name) ? 1 : 0;
    of[fBase + 3] = cardObj && DEFENSIVE_CARDS.has(cardObj.name) ? 1 : 0;

    if (targetAbs !== undefined && targetAbs >= 0 && targetAbs < n) {
      const tPlayer = g.players[targetAbs];
      const sameSide = tPlayer.role === selfP.role;
      of[fBase + 4] = sameSide ? 1 : 0;
      of[fBase + 5] = sameSide ? 0 : 1;
      of[fBase + 6] = isCommander(targetAbs) || (tPlayer.alive && tPlayer.hp <= 1) ? 1 : 0;
    }
    of[fBase + 7] = isOpenPoolHero ? 1 : 0;
  }
  if (validCount === 0 && numOpts > 0) {
    for (let k = 0; k < numOpts; k++) of[ofOff + k * OPT_FLOAT_DIM + 0] = 1;
  }

  bufs.seats[envIdx] = seat;
  bufs.numOptions[envIdx] = numOpts;

  // --- 6. Privileged Critic (training only) ---
  const trOff = envIdx * MAX_SEATS;
  const omOff = envIdx * MAX_SEATS * OMNI_SEAT_FLOAT_DIM;
  bufs.trueRoles.fill(-1, trOff, trOff + MAX_SEATS);
  bufs.omniSeatFloats.fill(0, omOff, omOff + MAX_SEATS * OMNI_SEAT_FLOAT_DIM);

  if (includePrivileged) {
    for (let rel = 0; rel < n; rel++) {
      const abs = (seat + rel) % n;
      const gp = g.players[abs];
      const rIdx = gp.role === '暖色' ? 0 : gp.role === '冷色' ? 1 : -1;
      bufs.trueRoles[trOff + rel] = rIdx;
      const base = omOff + rel * OMNI_SEAT_FLOAT_DIM;
      if (rIdx >= 0) bufs.omniSeatFloats[base + rIdx] = 1;
      bufs.omniSeatFloats[base + 2] = isCommander(abs) ? 1 : 0;
      bufs.omniSeatFloats[base + 3] = isDuel && comp ? clamp01((comp.lineup[abs]?.length ?? 0) / 2) : 0;
      let slash = 0, dodge = 0, peach = 0, nullify = 0, trick = 0, equip = 0, redC = 0, blackC = 0;
      for (let k = 0; k < gp.hand.length; k++) {
        const c = g.cards[gp.hand[k]];
        const t = cardMeta[c.name]?.type;
        if (c.name === '杀' || c.name === '火杀' || c.name === '雷杀') slash++;
        else if (c.name === '闪') dodge++;
        else if (c.name === '桃') peach++;
        else if (c.name === '无懈可击') nullify++;
        if (t === '锦囊' || t === '延时') trick++;
        if (t === '武器' || t === '防具' || t === '+1马' || t === '-1马') equip++;
        if (c.suit === '红桃' || c.suit === '方块') redC++;
        else blackC++;
      }
      bufs.omniSeatFloats[base + 4] = clamp01(slash / 4);
      bufs.omniSeatFloats[base + 5] = clamp01(dodge / 4);
      bufs.omniSeatFloats[base + 6] = clamp01(peach / 3);
      bufs.omniSeatFloats[base + 7] = clamp01(nullify / 2);
      bufs.omniSeatFloats[base + 8] = clamp01(trick / 4);
      bufs.omniSeatFloats[base + 9] = clamp01(equip / 4);
      bufs.omniSeatFloats[base + 10] = clamp01(redC / 6);
      bufs.omniSeatFloats[base + 11] = clamp01(blackC / 6);
    }
  }

  return { seat, numOptions: numOpts, optionIds };
}

export function encodeAnyDecisionInto(
  g: Game,
  bufs: BinaryBatchBuffers,
  envIdx: number,
  includePrivileged = true,
  blockedPlayOpts?: Set<string>,
): { seat: number; numOptions: number; optionIds: string[] } {
  if (g.mode === 'kingdoms') {
    return encodeKingdomDecisionInto(g, bufs, envIdx, includePrivileged, blockedPlayOpts);
  }
  if (isCompetitiveMode(g.mode)) {
    return encodeCompetitiveDecisionInto(g, bufs, envIdx, includePrivileged, blockedPlayOpts);
  }
  return encodeDecisionInto(g, bufs, envIdx, includePrivileged, blockedPlayOpts);
}

/** Convenience single-step wrapper returning plain arrays (used by tests, collect-bc, and HTTP /decide). */
export function encodeDecision(g: Game, includePrivileged = false): EncodedStep {
  const buf = g.mode === 'kingdoms' ? singleKgBuf : isCompetitiveMode(g.mode) ? singleCompBuf : singleBuf;
  const { seat, numOptions, optionIds } = encodeAnyDecisionInto(g, buf, 0, includePrivileged);
  const out: EncodedStep = {
    seat,
    numOptions,
    optionIds,
    globalFeats: Array.from(buf.globalFeats),
    seatInts: Array.from(buf.seatInts),
    seatFloats: Array.from(buf.seatFloats),
    handInts: Array.from(buf.handInts),
    eventInts: Array.from(buf.eventInts),
    optInts: Array.from(buf.optInts),
    optFloats: Array.from(buf.optFloats),
    pairFloats: Array.from(buf.pairFloats),
  };
  if (includePrivileged) {
    out.trueRoles = Array.from(buf.trueRoles);
    out.omniSeatFloats = Array.from(buf.omniSeatFloats);
  }
  return out;
}

/**
 * Serializes strict public-legal view of Game + Decision matching HTTP /decide payloads,
 * enabling automated TS <-> Python feature parity verification.
 */
export function exportPublicTableSnapshot(g: Game, seat = g.decision?.seat ?? 0) {
  const n = g.players.length;
  const selfP = g.players[seat];
  const isKg = g.mode === 'kingdoms';
  const isComp = isCompetitiveMode(g.mode);
  const isDraft = g.phase === '选将';
  const freeDraft = g.draftMode === 'free';
  let rulesetHeroes: ReturnType<typeof heroesForRuleset> | null = null;
  const mapCard = (cid: number) => {
    const c = g.cards[cid];
    return c ? { id: c.id, name: c.name, suit: c.suit, rank: c.rank } : null;
  };
  const players = g.players.map((p, abs) => {
    const known = abs === seat || !!g.winner || (isComp && teammateHand(g, seat, abs));
    const showHero = isKg ? !isDraft : (!isDraft || known || p.role === '主公' || freeDraft);
    let visFaction = showHero ? p.faction : '';
    if (!isKg && !isComp && isDraft && freeDraft && !known && p.hero) {
      rulesetHeroes ??= heroesForRuleset(g.ruleset);
      visFaction = rulesetHeroes.find((h) => h.name === p.hero)?.faction ?? '';
    }
    const visRole = isComp
      ? p.role
      : isKg
        ? p.role
        : (known || !p.alive || p.role === '主公' ? p.role : '');
    const k = p.kingdom;
    return {
      seat: abs,
      name: p.name,
      hero: isKg ? '' : (showHero ? p.hero : ''),
      faction: visFaction,
      hp: isKg || showHero ? p.hp : 0,
      maxHp: isKg || showHero ? p.maxHp : 0,
      alive: p.alive,
      role: visRole,
      handCount: p.hand.length,
      hand: known ? p.hand.map(mapCard).filter(Boolean) : [],
      equip: p.equip.map(mapCard).filter(Boolean),
      judge: p.judge.map((jid) => {
        const c = g.cards[jid];
        if (!c) return null;
        return { id: c.id, name: p.flags.delayedAs?.[jid] ?? c.name, suit: c.suit, rank: c.rank };
      }).filter(Boolean),
      flipped: !!p.flags.flipped,
      chained: !!p.flags.chained,
      silenced: !!p.flags.silenced,
      limitedUsed: hasLimitedUsed(p.flags),
      awakened: hasAwakened(p.flags),
      skills: showHero ? (p.hero === '马超' || p.hero === '庞德' || p.hero === '界马超' ? ['马术'] : []) : [],
      ...(k
        ? {
            kingdom: {
              head: known || k.headShown ? k.head : '',
              deputy: known || k.deputyShown ? k.deputy : '',
              headShown: k.headShown,
              deputyShown: k.deputyShown,
            },
          }
        : {}),
    };
  });
  return {
    mode: g.mode ?? 'identity',
    ruleset: g.ruleset ?? 'standard',
    totalCards: g.cards.length,
    phase: g.phase,
    round: g.round,
    active: g.active,
    turn: { slashes: g.turn?.slashes ?? 0 },
    deckCount: g.pile.length,
    discardCount: g.discard.length,
    discardCards: g.discard.map(mapCard).filter(Boolean),
    tableCards: g.table.map(mapCard).filter(Boolean),
    kingdomFirstReveal: !!g.kingdomFirstReveal,
    reveals: structuredClone(g.reveals ?? []),
    events: structuredClone(g.events ?? []),
    resolving: structuredClone(g.resolutionStack?.length ? g.resolutionStack : (g.lastResolution ? [g.lastResolution] : null)),
    competition: g.competition
      ? {
          acted: [...(g.competition.acted ?? [])],
          rosters: g.players.map((_, idx) => ({ remaining: g.competition!.lineup[idx]?.length ?? 0 })),
        }
      : null,
    yourSeat: seat,
    players,
  };
}

export function kingdomWinReward(g: Game, seat: number, winner: string | null): number {
  if (!winner || winner === '和局') return 0;
  const p = g.players[seat];
  const side = p.role || (p.kingdom ? (kingdomHero(p.kingdom.head)?.faction ?? '') : '');
  if (!side) return 0;
  if (side === winner) return side.startsWith('野心家') ? 1.5 : 1.0;
  return -1.0;
}

export function competitiveWinReward(role: string, winner: string | null): number {
  if (!winner || winner === '和局') return 0;
  const winSide = winner.replace(/胜利$/, '');
  if (role === winSide) return 1.0;
  return -1.0;
}

export function roleWinReward(role: string, winner: string | null): number {
  if (!winner || winner === '和局') return 0;
  if (role === '主公' || role === '忠臣') return winner === '主公与忠臣' ? 1.0 : -1.0;
  if (role === '反贼') return winner === '反贼' ? 1.0 : -1.0;
  if (role === '内奸') return winner === '内奸' ? 1.5 : -1.0;
  return 0;
}

export { CARD_TYPES };
