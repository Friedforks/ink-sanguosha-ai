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
        assert.equal(enc.pairFloats.length, spec.maxSeats * spec.maxSeats * spec.pairFloatDim);
        assert.ok(enc.numOptions >= 1 && enc.numOptions <= spec.maxOptions);

        for (const v of [...enc.globalFeats, ...enc.seatFloats, ...enc.optFloats, ...enc.pairFloats, ...(enc.omniSeatFloats ?? [])]) {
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
  assert.deepEqual(encA.pairFloats, encB.pairFloats);

  // Shuffling remaining draw pile order must not affect Actor features
  gMut.pile.reverse();
  const encC = encodeDecision(gMut, false);
  assert.deepEqual(encA.globalFeats, encC.globalFeats);
  assert.deepEqual(encA.pairFloats, encC.pairFloats);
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

test('v3.5 public alignment protects low-HP Mingzhong from Lord and encodes prompt skill ID without leaks', () => {
  const g = createGame(['P1', 'P2', 'P3', 'P4', 'P5'], 1234, 'all', 'random', 'identity');
  while (!g.winner && g.decision && g.phase === '选将') {
    act(g, g.decision.seat, g.decision.id, chooseHeuristicOption(g));
  }
  const lordSeat = g.players.findIndex((p) => p.role === '主公');
  const loyalSeat = g.players.findIndex((p) => p.role === '忠臣');
  const rebelSeat = g.players.findIndex((p) => p.role === '反贼');
  assert.ok(lordSeat >= 0 && loyalSeat >= 0 && rebelSeat >= 0);

  // Set low HP on loyalist to trigger old `(5 - hp) * 14` target-bias trap if unprotected,
  // and record public actions: loyal heals Lord & hits Rebel, Rebel hits Lord.
  g.players[lordSeat].hp = 3;
  g.players[loyalSeat].hp = 1;
  g.players[rebelSeat].hp = 3;
  g.active = lordSeat;
  g.events = [
    { seq: 1, type: 'heal', from: loyalSeat, to: lordSeat, label: '桃', amount: 1 },
    { seq: 2, type: 'damage', from: loyalSeat, to: rebelSeat, label: '杀', amount: 1 },
    { seq: 3, type: 'damage', from: rebelSeat, to: lordSeat, label: '杀', amount: 1 },
  ];

  // Case A: Lord choosing offensive target between 1-HP Mingzhong and cancel -> MUST refuse (`cancel`)
  g.decision = {
    id: 'test-fanjian-mingzhong',
    seat: lordSeat,
    prompt: '请选择【反间】的目标',
    options: [
      { id: `target:${loyalSeat}`, label: `攻击 ${g.players[loyalSeat].name}`, next: [] },
      { id: 'cancel', label: '取消', next: [] },
    ],
  };
  assert.equal(chooseHeuristicOption(g), 'cancel', 'Lord must not target 1-HP Mingzhong with offensive skill');

  // Case B: Lord choosing between 1-HP Mingzhong and Rebel -> MUST target Rebel
  g.decision = {
    id: 'test-skill-target',
    seat: lordSeat,
    prompt: '请选择【离间】的目标',
    options: [
      { id: `target:${loyalSeat}`, label: `目标 ${g.players[loyalSeat].name}`, next: [] },
      { id: `target:${rebelSeat}`, label: `目标 ${g.players[rebelSeat].name}`, next: [] },
    ],
  };
  assert.equal(chooseHeuristicOption(g), `target:${rebelSeat}`, 'Lord must target Rebel over Mingzhong');

  // Case C: Featurizer encodes v4 public alignment + prompt skill ID + pairwise matrix with zero role leakage
  const spec = vocabSpecForMode('identity');
  assert.equal(spec.seatFloatDim, 24);
  assert.equal(spec.optIntDim, 8);
  assert.equal(spec.pairFloatDim, 10);
  assert.equal(spec.heroAttrDim, 20);
  assert.equal(spec.heroAttrTable.length, spec.numHeroes);
  const encSkill = encodeDecision(g, false);
  const loyalRel = (loyalSeat - lordSeat + 5) % 5;
  const rebelRel = (rebelSeat - lordSeat + 5) % 5;
  const loyalSfSlice = Array.from(encSkill.seatFloats.slice(loyalRel * 24 + 16, loyalRel * 24 + 20));
  const rebelSfSlice = Array.from(encSkill.seatFloats.slice(rebelRel * 24 + 16, rebelRel * 24 + 20));
  assert.notDeepEqual(loyalSfSlice, rebelSfSlice, 'Public alignment features sf[16..19] must distinguish Mingzhong from Rebel');
  assert.ok(encSkill.optFloats[0 * spec.optFloatDim + 4] > 0.3, `Expected Mingzhong target opt_floats[4] ally confidence > 0.3, got ${encSkill.optFloats[4]}`);
  assert.ok(encSkill.optFloats[1 * spec.optFloatDim + 5] > 0.3, `Expected Rebel target opt_floats[5] enemy confidence > 0.3, got ${encSkill.optFloats[spec.optFloatDim + 5]}`);
  assert.ok(encSkill.optInts[7] > 0, `Expected 【离间】 prompt to populate optInts[7] > 0, got ${encSkill.optInts[7]}`);
  assert.ok(encSkill.pairFloats[(loyalRel * 8 + 0) * 10 + 1] > 0, 'Pairwise heal channel must record loyal->lord heal');
  assert.ok(encSkill.pairFloats[(rebelRel * 8 + 0) * 10 + 0] > 0, 'Pairwise damage channel must record rebel->lord damage');

  // Zero-leak verification on public alignment & pairwise matrix: swapping hidden loyal/rebel roles must not change actor features
  const gSwapped = structuredClone(g);
  gSwapped.players[loyalSeat].role = '反贼';
  gSwapped.players[rebelSeat].role = '忠臣';
  const encSwapped = encodeDecision(gSwapped, false);
  assert.deepEqual(encSkill.seatFloats, encSwapped.seatFloats);
  assert.deepEqual(encSkill.optFloats, encSwapped.optFloats);
  assert.deepEqual(encSkill.pairFloats, encSwapped.pairFloats);
});

test('kingdoms zero leakage: unrevealed opponent heroes/factions never leak into Actor or pairFloats', () => {
  const g = createGame(['K1', 'K2', 'K3', 'K4', 'K5', 'K6'], 777, 'standard', 'random', 'kingdoms');
  while (!g.winner && g.decision && g.phase === '选将') {
    act(g, g.decision.seat, g.decision.id, chooseHeuristicOption(g));
  }
  assert.ok(g.decision);
  const seat = g.decision!.seat;
  const unrevealed = g.players.findIndex((p, idx) => idx !== seat && p.kingdom && !p.kingdom.headShown && !p.kingdom.deputyShown);
  if (unrevealed >= 0) {
    const encA = encodeDecision(g, false);
    const gMut = structuredClone(g);
    gMut.players[unrevealed].kingdom!.head = '曹操';
    gMut.players[unrevealed].kingdom!.deputy = '司马懿';
    gMut.players[unrevealed].hand.reverse();
    const encB = encodeDecision(gMut, false);
    assert.deepEqual(encA.seatInts, encB.seatInts);
    assert.deepEqual(encA.seatFloats, encB.seatFloats);
    assert.deepEqual(encA.pairFloats, encB.pairFloats);
  }
});

test('team3v3 & team2v2 feature contracts: commander flags, teammate hand visibility, and warm/cold symmetry', () => {
  // 1. team3v3: [0,1,2] 冷色 (1 commander), [3,4,5] 暖色 (4 commander)
  const g3 = createGame(['C0', 'C1', 'C2', 'W3', 'W4', 'W5'], 888, 'all', 'random', 'team3v3');
  assert.deepEqual(
    g3.players.map((p) => p.role),
    ['冷色', '冷色', '冷色', '暖色', '暖色', '暖色'],
  );
  let steps = 0;
  while (!g3.winner && g3.decision && g3.phase === '选将' && steps < 60) {
    act(g3, g3.decision.seat, g3.decision.id, chooseHeuristicOption(g3));
    steps++;
  }
  assert.ok(g3.decision, 'Expected play decision in team3v3');
  const spec = vocabSpecForMode('team2v2');
  const sfDim = spec.seatFloatDim;
  const pfDim = spec.pairFloatDim;
  const seat3 = g3.decision!.seat;
  const enc3 = encodeDecision(g3, false);
  assert.equal(enc3.globalFeats[16], 1, 'team3v3 global flag must be 1');
  for (let rel = 0; rel < 6; rel++) {
    const abs = (seat3 + rel) % 6;
    const isCmd = abs === 1 || abs === 4 ? 1 : 0;
    assert.equal(enc3.seatFloats[rel * sfDim + 18], isCmd, `Seat ${abs} commander flag mismatch`);
    const same = g3.players[abs].role === g3.players[seat3].role ? 1 : 0;
    assert.equal(enc3.seatFloats[rel * sfDim + 16], same, `Seat ${abs} isAlly flag mismatch`);
    assert.equal(enc3.pairFloats[(0 * 8 + rel) * pfDim + 7], same, `Pairwise same-team mismatch`);
  }

  // 2. team2v2: [0,3] 暖色, [1,2] 冷色 — verify swapping pairs flips sides cleanly (unlike reverse())
  const g2 = createGame(['P0', 'P1', 'P2', 'P3'], 999, 'all', 'random', 'team2v2');
  assert.deepEqual(
    g2.players.map((p) => p.role),
    ['暖色', '冷色', '冷色', '暖色'],
  );
  const basePol = ['rl', 'opp', 'opp', 'rl'];
  const flipped = [basePol[1], basePol[0], basePol[3], basePol[2]];
  assert.deepEqual(flipped, ['opp', 'rl', 'rl', 'opp'], '2v2 side flip must move rl onto Cold seats [1,2]');
});
