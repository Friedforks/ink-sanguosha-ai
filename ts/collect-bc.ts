import * as fs from 'node:fs';
import * as path from 'node:path';
import type { Ruleset } from '../../ink-sanguosha/game/catalog';
import type { TableMode } from '../../ink-sanguosha/game/room-rules';
import { act, createGame } from '../../ink-sanguosha/game/engine';
import { competitiveWinReward, encodeDecision, kingdomWinReward, roleWinReward } from './featurizer';
import { HeroBalancer, isHeroPickDecision } from './hero-balancer';
import { chooseHeuristicOption } from './heuristic';
import {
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
  SEAT_FLOAT_DIM,
  SEAT_INT_DIM,
  isCompetitiveMode,
  vocabSpecForMode,
} from './vocab';

const args = process.argv.slice(2);
function argNum(name: string, fallback: number): number {
  const idx = args.indexOf('--' + name);
  return idx >= 0 && args[idx + 1] ? Number(args[idx + 1]) : fallback;
}
function argStr(name: string, fallback: string): string {
  const idx = args.indexOf('--' + name);
  return idx >= 0 && args[idx + 1] ? args[idx + 1] : fallback;
}

const numGames = argNum('games', 3000);
const numPlayers = argNum('players', 5);
const rulesetArg = argStr('ruleset', 'standard');
const mode = argStr('mode', 'identity') as TableMode;
const seedStart = argNum('seed', 10000);
const balancedRatio = Math.max(0, Math.min(1, argNum('balanced-hero-ratio', 0.7)));
const outDir = argStr('out', path.resolve('ink-sanguosha-ai/data/bc'));
const isKg = mode === 'kingdoms';
const isComp = isCompetitiveMode(mode);
const heroBalancer = new HeroBalancer(mode, rulesetArg as Ruleset | 'mixed');
const activeVocab = vocabSpecForMode(mode);
const sIntDim = activeVocab.seatIntDim;
const sFloatDim = isKg ? KINGDOM_SEAT_FLOAT_DIM : isComp ? COMP_SEAT_FLOAT_DIM : SEAT_FLOAT_DIM;
fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, 'vocab.json'), JSON.stringify(activeVocab, null, 2));

const names = Array.from({ length: numPlayers }, (_, i) => 'P' + (i + 1));

// Pre-estimate buffer capacity (avg ~260 multi-option decisions per 8p game)
const MAX_SAMPLES = Math.min(800_000, numGames * (numPlayers >= 7 ? 320 : 240));

const globalBuf = new Float32Array(MAX_SAMPLES * GLOBAL_DIM);
const seatIntBuf = new Int16Array(MAX_SAMPLES * MAX_SEATS * sIntDim);
const seatFloatBuf = new Float32Array(MAX_SAMPLES * MAX_SEATS * sFloatDim);
const handIntBuf = new Int16Array(MAX_SAMPLES * MAX_HAND * HAND_INT_DIM);
const eventIntBuf = new Int16Array(MAX_SAMPLES * MAX_EVENTS * EVENT_INT_DIM);
const optIntBuf = new Int16Array(MAX_SAMPLES * MAX_OPTIONS * OPT_INT_DIM);
const optFloatBuf = new Float32Array(MAX_SAMPLES * MAX_OPTIONS * OPT_FLOAT_DIM);
const pairFloatBuf = new Float32Array(MAX_SAMPLES * MAX_SEATS * MAX_SEATS * PAIR_FLOAT_DIM);
const trueRolesBuf = new Int8Array(MAX_SAMPLES * MAX_SEATS);
const omniSeatBuf = new Float32Array(MAX_SAMPLES * MAX_SEATS * OMNI_SEAT_FLOAT_DIM);
const actionBuf = new Int16Array(MAX_SAMPLES);
const valueTargetBuf = new Float32Array(MAX_SAMPLES);

const t0 = performance.now();
let count = 0;
let completedGames = 0;
const winnerCounts: Record<string, number> = {};

const balancedMod = Math.round(balancedRatio * 10);

for (let gi = 0; gi < numGames; gi++) {
  if (count >= MAX_SAMPLES - 900) break;
  const rs: Ruleset = rulesetArg === 'mixed' ? (gi % 2 === 0 ? 'all' : 'standard') : (rulesetArg as Ruleset);
  const useBalanced = (gi % 10) < balancedMod;
  const draftMode = useBalanced && !isKg && !isComp ? 'free' : 'random';
  const g = createGame(names, seedStart + gi, rs, draftMode, mode);
  const gameSampleSeats: number[] = [];
  const startIdx = count;
  let steps = 0;
  const maxSteps = numPlayers >= 7 || isKg ? 2600 : mode === 'team3v3' ? 1800 : 1200;

  let crashed = false;
  while (!g.winner && g.decision && steps < maxSteps) {
    const opts = g.decision.options;
    const isBalancedPick = useBalanced && g.phase === '选将' && isHeroPickDecision(opts);
    const chosenId = isBalancedPick ? heroBalancer.pickOption(opts) : chooseHeuristicOption(g);
    if (!useBalanced && g.phase === '选将' && isHeroPickDecision(opts)) {
      heroBalancer.recordChoice(opts, chosenId);
    }
    // Only record non-trivial decisions (>1 legal option), skipping forced balanced-draft picks
    if (!isBalancedPick && opts.length > 1 && count < MAX_SAMPLES) {
      const enc = encodeDecision(g, true);
      const actionIdx = enc.optionIds.indexOf(chosenId);
      if (actionIdx >= 0) {
        globalBuf.set(enc.globalFeats, count * GLOBAL_DIM);
        seatIntBuf.set(enc.seatInts, count * MAX_SEATS * sIntDim);
        seatFloatBuf.set(enc.seatFloats, count * MAX_SEATS * sFloatDim);
        handIntBuf.set(enc.handInts, count * MAX_HAND * HAND_INT_DIM);
        eventIntBuf.set(enc.eventInts, count * MAX_EVENTS * EVENT_INT_DIM);
        optIntBuf.set(enc.optInts, count * MAX_OPTIONS * OPT_INT_DIM);
        optFloatBuf.set(enc.optFloats, count * MAX_OPTIONS * OPT_FLOAT_DIM);
        pairFloatBuf.set(enc.pairFloats, count * MAX_SEATS * MAX_SEATS * PAIR_FLOAT_DIM);
        trueRolesBuf.set(enc.trueRoles!, count * MAX_SEATS);
        omniSeatBuf.set(enc.omniSeatFloats!, count * MAX_SEATS * OMNI_SEAT_FLOAT_DIM);
        actionBuf[count] = actionIdx;
        gameSampleSeats.push(enc.seat);
        count++;
      }
    }
    try {
      act(g, g.decision.seat, g.decision.id, chosenId);
    } catch {
      crashed = true;
      break;
    }
    steps++;
  }
  if (crashed) {
    count = startIdx;
    continue;
  }

  const w = g.winner ?? '和局';
  winnerCounts[w] = (winnerCounts[w] ?? 0) + 1;
  if (g.winner) completedGames++;

  // Backfill exact terminal value targets for every decision in this game
  for (let k = 0; k < gameSampleSeats.length; k++) {
    const seat = gameSampleSeats[k];
    valueTargetBuf[startIdx + k] = isKg
      ? kingdomWinReward(g, seat, w)
      : isComp
        ? competitiveWinReward(g.players[seat].role, w)
        : roleWinReward(g.players[seat].role, w);
  }
}

function writeSlice(name: string, arr: ArrayBufferView, elements: number, bytesPerElem: number) {
  const buf = Buffer.from(arr.buffer, arr.byteOffset, elements * bytesPerElem);
  fs.writeFileSync(path.join(outDir, name), buf);
}

writeSlice('global_feats.f32', globalBuf, count * GLOBAL_DIM, 4);
writeSlice('seat_ints.i16', seatIntBuf, count * MAX_SEATS * sIntDim, 2);
writeSlice('seat_floats.f32', seatFloatBuf, count * MAX_SEATS * sFloatDim, 4);
writeSlice('hand_ints.i16', handIntBuf, count * MAX_HAND * HAND_INT_DIM, 2);
writeSlice('event_ints.i16', eventIntBuf, count * MAX_EVENTS * EVENT_INT_DIM, 2);
writeSlice('opt_ints.i16', optIntBuf, count * MAX_OPTIONS * OPT_INT_DIM, 2);
writeSlice('opt_floats.f32', optFloatBuf, count * MAX_OPTIONS * OPT_FLOAT_DIM, 4);
writeSlice('pair_floats.f32', pairFloatBuf, count * MAX_SEATS * MAX_SEATS * PAIR_FLOAT_DIM, 4);
writeSlice('true_roles.i8', trueRolesBuf, count * MAX_SEATS, 1);
writeSlice('omni_seat_floats.f32', omniSeatBuf, count * MAX_SEATS * OMNI_SEAT_FLOAT_DIM, 4);
writeSlice('actions.i16', actionBuf, count, 2);
writeSlice('value_targets.f32', valueTargetBuf, count, 4);

const meta = {
  samples: count,
  games: completedGames,
  numPlayers,
  ruleset: rulesetArg,
  mode,
  balancedHeroRatio: balancedRatio,
  heroCoverage: heroBalancer.stats(),
  winnerCounts,
  vocab: activeVocab,
};
fs.writeFileSync(path.join(outDir, 'meta.json'), JSON.stringify(meta, null, 2));

const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
console.log(JSON.stringify({ elapsedSec, ...meta, vocab: undefined }, null, 2));
