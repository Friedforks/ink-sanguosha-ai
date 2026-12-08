import test from 'node:test';
import assert from 'node:assert/strict';
import { act, createGame } from '../../ink-sanguosha/game/engine';
import { encodeDecision } from './featurizer';
import { chooseHeuristicOption } from './heuristic';
import { VOCAB_SPEC } from './vocab';

test('featurizer produces finite, in-range tensors across 200 5p & 8p games', () => {
  let totalSteps = 0;
  for (const size of [5, 8]) {
    const names = Array.from({ length: size }, (_, i) => 'P' + (i + 1));
    for (let seed = 1; seed <= 100; seed++) {
      const g = createGame(names, seed + size * 1000, 'standard', 'random', 'identity');
      let steps = 0;
      while (!g.winner && g.decision && steps < 1000) {
        const enc = encodeDecision(g, true);
        assert.equal(enc.globalFeats.length, VOCAB_SPEC.globalDim);
        assert.equal(enc.seatInts.length, VOCAB_SPEC.maxSeats * VOCAB_SPEC.seatIntDim);
        assert.equal(enc.seatFloats.length, VOCAB_SPEC.maxSeats * VOCAB_SPEC.seatFloatDim);
        assert.equal(enc.handInts.length, VOCAB_SPEC.maxHand * VOCAB_SPEC.handIntDim);
        assert.equal(enc.eventInts.length, VOCAB_SPEC.maxEvents * VOCAB_SPEC.eventIntDim);
        assert.equal(enc.optInts.length, VOCAB_SPEC.maxOptions * VOCAB_SPEC.optIntDim);
        assert.equal(enc.optFloats.length, VOCAB_SPEC.maxOptions * VOCAB_SPEC.optFloatDim);
        assert.ok(enc.numOptions >= 1 && enc.numOptions <= VOCAB_SPEC.maxOptions);

        for (const v of [...enc.globalFeats, ...enc.seatFloats, ...enc.optFloats, ...(enc.omniSeatFloats ?? [])]) {
          assert.ok(Number.isFinite(v), `Non-finite float found: ${v}`);
        }
        const optId = chooseHeuristicOption(g);
        act(g, g.decision.seat, g.decision.id, optId);
        steps++;
        totalSteps++;
      }
    }
  }
  assert.ok(totalSteps > 10000, `Expected >10000 steps, got ${totalSteps}`);
  console.log(`Featurizer stress test passed over ${totalSteps} steps (5p + 8p).`);
});

test('strict zero information leakage: hidden hands & roles never affect Actor features', () => {
  const g = createGame(['P1', 'P2', 'P3', 'P4', 'P5'], 42, 'standard', 'random', 'identity');
  // Advance past draft until a non-draft play decision
  while (!g.winner && g.decision && g.phase === '选将') {
    act(g, g.decision.seat, g.decision.id, chooseHeuristicOption(g));
  }
  assert.ok(g.decision, 'Expected play decision');
  const seat = g.decision!.seat;
  const encA = encodeDecision(g, false);

  // Clone and mutate hidden information of OTHER alive non-Lord players (roles + swap their hands)
  const gMut = structuredClone(g);
  const others = gMut.players
    .map((p, idx) => ({ p, idx }))
    .filter(({ p, idx }) => idx !== seat && p.alive && p.role !== '主公');
  assert.ok(others.length >= 2);
  // Swap roles & hands among hidden opponents
  const tmpRole = others[0].p.role;
  others[0].p.role = others[1].p.role;
  others[1].p.role = tmpRole;
  const tmpHand = others[0].p.hand;
  others[0].p.hand = others[1].p.hand;
  others[1].p.hand = tmpHand;

  const encB = encodeDecision(gMut, false);
  assert.deepEqual(encA.globalFeats, encB.globalFeats);
  assert.deepEqual(encA.seatInts, encB.seatInts);
  assert.deepEqual(encA.seatFloats, encB.seatFloats);
  assert.deepEqual(encA.handInts, encB.handInts);
  assert.deepEqual(encA.eventInts, encB.eventInts);
  assert.deepEqual(encA.optInts, encB.optInts);
  assert.deepEqual(encA.optFloats, encB.optFloats);
});

test('heuristic bot strongly beats random bots in 5p standard', () => {
  let heurWins = 0;
  let total = 150;
  for (let i = 0; i < total; i++) {
    const heurSeat = i % 5;
    const g = createGame(['P1', 'P2', 'P3', 'P4', 'P5'], 7000 + i, 'standard', 'random', 'identity');
    let steps = 0;
    while (!g.winner && g.decision && steps < 1000) {
      const s = g.decision.seat;
      const optId =
        s === heurSeat
          ? chooseHeuristicOption(g)
          : g.decision.options[Math.floor(Math.random() * g.decision.options.length)].id;
      act(g, s, g.decision.id, optId);
      steps++;
    }
    const r = g.players[heurSeat].role;
    const won =
      ((r === '主公' || r === '忠臣') && g.winner === '主公与忠臣') ||
      (r === '反贼' && g.winner === '反贼') ||
      (r === '内奸' && g.winner === '内奸');
    if (won) heurWins++;
  }
  const winRate = heurWins / total;
  console.log(`1 Heuristic vs 4 Random win rate: ${(winRate * 100).toFixed(1)}% (${heurWins}/${total})`);
  assert.ok(winRate > 0.55, `Expected heuristic win rate > 55% in 5p (random baseline ~36%), got ${(winRate * 100).toFixed(1)}%`);
});
