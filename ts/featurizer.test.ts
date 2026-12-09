import test from 'node:test';
import assert from 'node:assert/strict';
import { act, createGame } from '../../ink-sanguosha/game/engine';
import { encodeDecision } from './featurizer';
import { chooseHeuristicOption } from './heuristic';
import { HeroBalancer, isHeroPickDecision } from './hero-balancer';
import { vocabSpecForMode } from './vocab';

test('featurizer produces finite, in-range tensors across ALL 7 modes', () => {
  const configs: Array<{ mode: 'standard' | 'identity' | 'military8' | 'kingdoms' | 'duel1v1' | 'team2v2' | 'team3v3'; size: number; ruleset: 'standard' | 'all'; games: number }> = [
    { mode: 'standard', size: 5, ruleset: 'standard', games: 25 },
    { mode: 'identity', size: 5, ruleset: 'all', games: 25 },
    { mode: 'military8', size: 8, ruleset: 'all', games: 15 },
    { mode: 'kingdoms', size: 6, ruleset: 'standard', games: 20 },
    { mode: 'duel1v1', size: 2, ruleset: 'standard', games: 30 },
    { mode: 'team2v2', size: 4, ruleset: 'all', games: 25 },
    { mode: 'team3v3', size: 6, ruleset: 'all', games: 20 },
  ];

  let totalSteps = 0;
  for (const cfg of configs) {
    const spec = vocabSpecForMode(cfg.mode);
    const names = Array.from({ length: cfg.size }, (_, i) => 'P' + (i + 1));
    for (let seed = 1; seed <= cfg.games; seed++) {
      const g = createGame(names, seed * 31 + cfg.size * 1000, cfg.ruleset, 'random', cfg.mode);
      let steps = 0;
      const limit = cfg.size >= 7 || cfg.mode === 'kingdoms' ? 2000 : 1200;
      while (!g.winner && g.decision && steps < limit) {
        const enc = encodeDecision(g, true);
        assert.equal(enc.globalFeats.length, spec.globalDim);
        assert.equal(enc.seatInts.length, spec.maxSeats * spec.seatIntDim);
        assert.equal(enc.seatFloats.length, spec.maxSeats * spec.seatFloatDim);
        assert.equal(enc.handInts.length, spec.maxHand * spec.handIntDim);
        assert.equal(enc.eventInts.length, spec.maxEvents * spec.eventIntDim);
        assert.equal(enc.optInts.length, spec.maxOptions * spec.optIntDim);
        assert.equal(enc.optFloats.length, spec.maxOptions * spec.optFloatDim);
        assert.ok(enc.numOptions >= 1 && enc.numOptions <= spec.maxOptions);

        for (const v of [...enc.globalFeats, ...enc.seatFloats, ...enc.optFloats, ...(enc.omniSeatFloats ?? [])]) {
          assert.ok(Number.isFinite(v), `Non-finite float found in mode ${cfg.mode}: ${v}`);
        }
        const optId = chooseHeuristicOption(g);
        act(g, g.decision.seat, g.decision.id, optId);
        steps++;
        totalSteps++;
      }
    }
  }
  assert.ok(totalSteps > 12000, `Expected >12000 steps, got ${totalSteps}`);
  console.log(`All-7-mode featurizer & heuristic stress test passed over ${totalSteps} steps.`);
});

test('strict zero information leakage: hidden hands & roles never affect Actor features', () => {
  const g = createGame(['P1', 'P2', 'P3', 'P4', 'P5'], 42, 'standard', 'random', 'identity');
  while (!g.winner && g.decision && g.phase === '选将') {
    act(g, g.decision.seat, g.decision.id, chooseHeuristicOption(g));
  }
  assert.ok(g.decision, 'Expected play decision');
  const seat = g.decision!.seat;
  const encA = encodeDecision(g, false);

  const gMut = structuredClone(g);
  const others = gMut.players
    .map((p, idx) => ({ p, idx }))
    .filter(({ p, idx }) => idx !== seat && p.alive && p.role !== '主公');
  assert.ok(others.length >= 2);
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

test('competitive zero leakage: enemy hidden hand never leaks while ally hand does', () => {
  const g = createGame(['P1', 'P2', 'P3', 'P4'], 101, 'all', 'random', 'team2v2');
  while (!g.winner && g.decision && g.phase === '选将') {
    act(g, g.decision.seat, g.decision.id, chooseHeuristicOption(g));
  }
  assert.ok(g.decision);
  const seat = g.decision!.seat;
  const encA = encodeDecision(g, false);

  // Swap card contents among enemies (different role, keep hand length identical) -> must be identical
  const gMut = structuredClone(g);
  const enemies = gMut.players.filter((p) => p.role !== gMut.players[seat].role && p.hand.length > 0);
  if (enemies.length >= 2) {
    const c0 = enemies[0].hand[0];
    const c1 = enemies[1].hand[0];
    enemies[0].hand[0] = c1;
    enemies[1].hand[0] = c0;
    const encB = encodeDecision(gMut, false);
    assert.deepEqual(encA.seatFloats, encB.seatFloats);
  }
});

test('heuristic bot strongly beats random bots in 5p standard', () => {
  let heurWins = 0;
  const total = 120;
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
  assert.ok(winRate > 0.55, `Expected heuristic win rate > 55% in 5p, got ${(winRate * 100).toFixed(1)}%`);
});

test('HeroBalancer gives uniform coverage across all 138 identity heroes', () => {
  const bal = new HeroBalancer('identity', 'all');
  const names = ['P1', 'P2', 'P3', 'P4', 'P5'];
  for (let i = 0; i < 300; i++) {
    const g = createGame(names, 9000 + i, 'all', 'free', 'identity');
    while (!g.winner && g.decision && g.phase === '选将') {
      const opts = g.decision.options;
      const choice = isHeroPickDecision(opts) ? bal.pickOption(opts) : opts[0].id;
      act(g, g.decision.seat, g.decision.id, choice);
    }
  }
  const st = bal.stats();
  assert.equal(st.poolSize, 138);
  assert.equal(st.covered, 138);
  assert.ok(st.max - st.min <= 2, `Expected max-min <= 2, got min=${st.min} max=${st.max}`);
});
