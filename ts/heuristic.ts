import { cardMeta } from '../../ink-sanguosha/game/catalog';
import { isPerfectPair, kingdomHero } from '../../ink-sanguosha/game/kingdoms-catalog';
import { getDecision, view } from '../../ink-sanguosha/game/engine';
import type { Game } from '../../ink-sanguosha/game/types';

const HERO_TIERS: Record<string, number> = {
  神曹操: 99, 神周瑜: 97, 神赵云: 96, 神甘宁: 96, 神吕蒙: 95, 神诸葛亮: 94, 神司马懿: 95,
  孙权: 95, 华佗: 93, 郭嘉: 92, 荀彧: 92, 鲁肃: 92, 贾诩: 91, 貂蝉: 90, 曹操: 89, 曹丕: 89,
  张辽: 88, 张郃: 88, 司马懿: 87, 甄姬: 86, 袁绍: 86, 周瑜: 85, 刘备: 84, 徐晃: 84, 郝昭: 86,
  黄月英: 83, 孙尚香: 82, 甘宁: 81, 大乔: 80, 太史慈: 82, 庞统: 83, 卧龙诸葛亮: 82,
  诸葛亮: 79, 赵云: 78, 吕布: 77, 马超: 75, 关羽: 74, 夏侯惇: 72, 陆逊: 71, 孙策: 76,
  张飞: 70, 许褚: 68, 黄盖: 66, 吕蒙: 62, 乐进: 76, 甘夫人: 75, 丁奉: 77, 孔融: 74,
  田丰: 76, 纪灵: 74, 邹氏: 78, 马腾: 80, 潘凤: 72,
};

const KEEP_VALUE: Record<string, number> = {
  桃: 100, 无懈可击: 86, 闪: 82, 酒: 84, 无中生有: 78, 以逸待劳: 80, 远交近攻: 78,
  顺手牵羊: 75, 乐不思蜀: 74, 兵粮寸断: 73, 过河拆桥: 70, 知己知彼: 70, 火攻: 68,
  决斗: 66, 南蛮入侵: 64, 万箭齐发: 63, 铁索连环: 56, 杀: 55, 火杀: 59, 雷杀: 59,
  桃园结义: 52, 五谷丰登: 50, 借刀杀人: 44, 闪电: 20,
};

/**
 * Estimate how likely each seat is to be aligned with the Lord (+1 = pro-Lord, -1 = Rebel).
 * Strictly uses only seat-visible information from `view(g, seat, false)`.
 */
function estimateLordAlignment(obs: ReturnType<typeof view>, selfSeat: number): number[] {
  const n = obs.players.length;
  const score = new Array<number>(n).fill(0);
  const lord = obs.players.findIndex((p) => p.role === '主公');
  if (lord >= 0) score[lord] = 1.0;

  for (const ev of obs.events ?? []) {
    if (ev.from === undefined || ev.to === undefined || ev.from === ev.to) continue;
    const from = ev.from, to = ev.to;
    if (ev.type === 'damage') {
      if (to === lord) score[from] -= 0.7;
      else if (score[to] < -0.3) score[from] += 0.35;
      else if (score[to] > 0.3 && from !== lord) score[from] -= 0.25;
    } else if (ev.type === 'heal') {
      if (to === lord) score[from] += 0.65;
      else if (score[to] < -0.3) score[from] -= 0.45;
    } else if (ev.type === 'card' && (ev.label === '杀' || ev.label === '决斗' || ev.label === '乐不思蜀' || ev.label === '顺手牵羊' || ev.label === '过河拆桥')) {
      if (to === lord) score[from] -= 0.55;
      else if (score[to] < -0.3) score[from] += 0.25;
    }
  }

  for (let i = 0; i < n; i++) {
    const r = obs.players[i].role;
    if (r === '主公' || r === '忠臣') score[i] = 1.0;
    else if (r === '反贼') score[i] = -1.0;
    else if (r === '内奸') score[i] = -0.15;
    score[i] = Math.max(-1, Math.min(1, score[i]));
  }
  const myRole = obs.players[selfSeat].role;
  if (myRole === '主公' || myRole === '忠臣') score[selfSeat] = 1.0;
  else if (myRole === '反贼') score[selfSeat] = -1.0;
  return score;
}

/** Positive = ally, negative = enemy from selfSeat's perspective. */
function relationScore(obs: ReturnType<typeof view>, selfSeat: number, targetSeat: number, align: number[]): number {
  if (targetSeat === selfSeat) return 1.0;
  const myRole = obs.players[selfSeat].role;
  const a = align[targetSeat];
  if (myRole === '主公' || myRole === '忠臣') return a;
  if (myRole === '反贼') return -a;
  // Renegade (内奸): keep Lord alive while rebels live, eliminate weaker/stronger threats to balance
  const lord = obs.players.findIndex((p) => p.role === '主公');
  const aliveOthers = obs.players.filter((p, idx) => idx !== selfSeat && p.alive).length;
  if (aliveOthers === 1) return -1.0; // 1v1 endgame vs Lord -> attack!
  if (targetSeat === lord) {
    return obs.players[lord].hp <= 2 ? 0.8 : -0.15;
  }
  // Prefer attacking rebels when rebels seem strong, or loyalists if lord is healthy
  return -Math.abs(a) * 0.5 - 0.1;
}

function cardKeepScore(name: string): number {
  if (KEEP_VALUE[name] !== undefined) return KEEP_VALUE[name];
  const t = cardMeta[name]?.type;
  if (t === '防具' || t === '+1马') return 72;
  if (t === '武器' || t === '-1马') return 60;
  return 45;
}

const cancelMemory = new WeakMap<Game, { turn: number; seat: number; blocked: Set<string>; lastPlayOpt?: string }>();

function getMem(g: Game, seat: number) {
  let m = cancelMemory.get(g);
  if (!m || m.turn !== g.turns || m.seat !== seat) {
    m = { turn: g.turns, seat, blocked: new Set() };
    cancelMemory.set(g, m);
  }
  return m;
}

export function chooseHeuristicOption(g: Game): string {
  if (g.mode === 'kingdoms') return chooseKingdomHeuristicOption(g);
  const d = getDecision(g);
  if (!d) throw new Error('No decision');
  const options = d.options;
  if (options.length === 1) return options[0].id;

  const seat = d.seat;
  const mem = getMem(g, seat);
  const obs = view(g, seat, false);
  const self = obs.players[seat];
  const myHand = self.hand ?? [];
  const handById = new Map(myHand.map((c) => [c.id, c]));
  const align = estimateLordAlignment(obs, seat);
  const prompt = d.prompt;

  // 1. Hero draft
  if (options[0].id.startsWith('hero:')) {
    let best = options[0], bestScore = -1e9;
    for (const o of options) {
      const hName = o.id.slice(5);
      let s = HERO_TIERS[hName] ?? 65;
      if (self.role === '主公' && (hName === '曹操' || hName === '孙权' || hName === '刘备')) s += 8;
      if (self.role === '内奸' && (hName === '孙权' || hName === '貂蝉' || hName === '吕布' || hName === '华佗')) s += 6;
      if (s > bestScore) { bestScore = s; best = o; }
    }
    return best.id;
  }

  // 2. Discard phase: discard lowest keep-value card
  if (prompt.includes('弃牌') || prompt.includes('弃置')) {
    let worst = options[0], lowest = 1e9;
    for (const o of options) {
      const m = /:(\d+)$/.exec(o.id);
      if (m) {
        const c = handById.get(Number(m[1]));
        const val = c ? cardKeepScore(c.name) : 50;
        if (val < lowest) { lowest = val; worst = o; }
      }
    }
    return worst.id;
  }

  // 3. Dying / save with Peach
  if (prompt.includes('濒死') || prompt.includes('求桃')) {
    const dyingSeat = obs.resolution?.currentTarget ?? obs.players.findIndex((p) => p.alive && p.hp <= 0);
    const rel = dyingSeat >= 0 ? relationScore(obs, seat, dyingSeat, align) : 0;
    const peachOpt = options.find((o) => o.id !== 'pass' && o.id !== 'cancel');
    const passOpt = options.find((o) => o.id === 'pass' || o.id === 'cancel');
    if (dyingSeat === seat || rel > 0.25) {
      if (peachOpt) return peachOpt.id;
    }
    if (passOpt) return passOpt.id;
  }

  // 4. Response to Slash (闪) or 南蛮/决斗 (杀)
  if (prompt.includes('打出') || prompt.includes('响应') || prompt.includes('需要')) {
    const playOpt = options.find((o) => o.id !== 'pass' && o.id !== 'cancel');
    const passOpt = options.find((o) => o.id === 'pass' || o.id === 'cancel');
    // Nullify (无懈可击): only counter if trick hurts ally or helps enemy
    if (prompt.includes('无懈')) {
      const target = obs.resolution?.currentTarget;
      const trickName = obs.resolution?.name ?? '';
      const isHelpfulTrick = trickName === '无中生有' || trickName === '桃园结义' || trickName === '五谷丰登';
      const rel = target != null ? relationScore(obs, seat, target, align) : 0;
      const isCounteringNullify = !!obs.resolution?.counter;
      const shouldNullify = !isCounteringNullify && ((isHelpfulTrick && rel < -0.3) || (!isHelpfulTrick && rel > 0.35));
      if (shouldNullify && playOpt) return playOpt.id;
      if (passOpt) return passOpt.id;
    }
    // Always dodge or respond to avoid damage (except 郭嘉/曹操 when healthy & want to take 1? keep simple: always dodge!)
    if (playOpt) return playOpt.id;
  }

  // 5. Target selection (seat:* or target:*)
  const targetOpts = options.filter((o) => o.targetSeat !== undefined);
  if (targetOpts.length > 0) {
    const isHelpful = prompt.includes('仁德') || prompt.includes('遗计') || prompt.includes('青囊') || prompt.includes('结姻') || prompt.includes('交给') || prompt.includes('回复');
    let best = targetOpts[0], bestScore = -1e9;
    for (const o of targetOpts) {
      const t = o.targetSeat!;
      const tp = obs.players[t];
      const rel = relationScore(obs, seat, t, align);
      let s = isHelpful ? rel * 100 : -rel * 100;
      if (isHelpful) {
        s += (tp.maxHp - tp.hp) * 18;
      } else {
        // Focus fire low-HP enemies, and Rebels focus Lord
        s += (5 - tp.hp) * 14;
        if (self.role === '反贼' && tp.role === '主公') s += 35;
        if (tp.handCount === 0) s += 10;
      }
      if (s > bestScore) { bestScore = s; best = o; }
    }
    const cancelOpt = options.find((o) => o.id === 'cancel' || o.id === 'pass' || o.id === 'done');
    if (cancelOpt && bestScore < -20) {
      if (mem.lastPlayOpt) mem.blocked.add(mem.lastPlayOpt);
      return cancelOpt.id;
    }
    return best.id;
  }

  // 6. Skill invoke (yes/no): generally invoke positive skills (英姿/闭月/奸雄/反馈/遗计/集智/天妒/连营/枭姬/洛神/观星/铁骑)
  const invokeOpt = options.find((o) => o.id === 'invoke');
  const passOpt = options.find((o) => o.id === 'pass');
  if (invokeOpt && passOpt) {
    if (prompt.includes('苦肉') && self.hp <= 2) return passOpt.id;
    if (prompt.includes('裸衣') && !myHand.some((c) => c.name === '杀' || c.name === '决斗')) return passOpt.id;
    return invokeOpt.id;
  }

  // 7. Play phase: score each playable card / skill vs ending turn
  const endOpt = options.find((o) => o.id === 'end');
  if (endOpt) {
    let best = endOpt, bestScore = 0;
    const hasEnemy = obs.players.some((p, i) => i !== seat && p.alive && relationScore(obs, seat, i, align) < 0);
    for (const o of options) {
      if (o.id === 'end' || mem.blocked.has(o.id)) continue;
      let s = 5;
      const m = /^card:(\d+)$/.exec(o.id);
      if (m) {
        const c = handById.get(Number(m[1]));
        if (c) {
          const t = cardMeta[c.name]?.type;
          if (c.name === '无中生有') s = 95;
          else if (c.name === '桃') s = self.hp < self.maxHp ? 92 : -50;
          else if (t === '防具' || t === '+1马' || t === '-1马' || t === '武器') {
            const alreadyHas = self.equip.some((e) => cardMeta[e.name]?.type === t);
            s = alreadyHas ? 2 : 84;
          } else if (c.name === '顺手牵羊' || c.name === '乐不思蜀' || c.name === '兵粮寸断') s = 82;
          else if (c.name === '过河拆桥' || c.name === '火攻') s = 76;
          else if (c.name === '酒') s = hasEnemy && myHand.some((x) => x.name === '杀' || x.name === '火杀' || x.name === '雷杀') ? 80 : -20;
          else if (c.name === '铁索连环') s = 30;
          else if (c.name === '五谷丰登') s = 68;
          else if (c.name === '杀' || c.name === '火杀' || c.name === '雷杀') s = hasEnemy ? 74 : 25;
          else if (c.name === '决斗') s = hasEnemy && myHand.filter((x) => x.name === '杀').length >= 1 ? 72 : 15;
          else if (c.name === '南蛮入侵' || c.name === '万箭齐发') s = 65;
          else if (c.name === '桃园结义') {
            let net = 0;
            for (let i = 0; i < obs.players.length; i++) {
              const p = obs.players[i];
              if (p.alive && p.hp < p.maxHp) net += relationScore(obs, seat, i, align);
            }
            s = net > 0.2 ? 70 : -10;
          } else if (c.name === '闪电') s = -5;
        }
      } else if (o.id.startsWith('skill:')) {
        if (o.label.includes('苦肉')) s = self.hp >= 3 && myHand.length < 4 ? 55 : -20;
        else if (o.label.includes('制衡')) s = myHand.length >= 2 ? 78 : 10;
        else if (o.label.includes('青囊') || o.label.includes('结姻')) s = 75;
        else if (o.label.includes('离间') || o.label.includes('反间')) s = 73;
        else s = 40;
      } else if (o.id.startsWith('wusheng:') || o.id.startsWith('qixi:') || o.id.startsWith('guose:')) {
        s = 60;
      }
      if (s > bestScore) { bestScore = s; best = o; }
    }
    mem.lastPlayOpt = best.id !== 'end' ? best.id : undefined;
    return best.id;
  }

  // Fallback: prefer non-cancel/non-pass if active choice, else first option
  const nonCancel = options.find((o) => o.id !== 'cancel');
  if (!nonCancel && mem.lastPlayOpt) mem.blocked.add(mem.lastPlayOpt);
  return (nonCancel ?? options[0]).id;
}

// =============================================================================
// Kingdoms (国战) Strategic Heuristic Bot
// =============================================================================
function kingdomRelation(g: Game, selfSeat: number, targetSeat: number): number {
  if (targetSeat === selfSeat) return 1.0;
  const selfP = g.players[selfSeat];
  const tp = g.players[targetSeat];
  const myPrivFac = selfP.kingdom ? (kingdomHero(selfP.kingdom.head)?.faction ?? '') : '';
  const mySide = selfP.role || myPrivFac;
  const iAmAmb = selfP.role.startsWith('野心家');
  if (!tp.role) return -0.2;
  if (iAmAmb || tp.role.startsWith('野心家')) return -1.0;
  if (mySide && tp.role === mySide) return 1.0;
  return -1.0;
}

export function chooseKingdomHeuristicOption(g: Game): string {
  const d = getDecision(g);
  if (!d) throw new Error('No decision');
  const options = d.options;
  if (options.length === 1) return options[0].id;

  const seat = d.seat;
  const mem = getMem(g, seat);
  const selfP = g.players[seat];
  const myHand = selfP.hand.map((id) => g.cards[id]);
  const handById = new Map(myHand.map((c) => [c.id, c]));
  const prompt = d.prompt;
  const n = g.players.length;
  const myPrivFac = selfP.kingdom ? (kingdomHero(selfP.kingdom.head)?.faction ?? '') : '';
  const sameFacRevealed = myPrivFac ? g.players.filter((p) => p.role === myPrivFac).length : 0;
  const ambitionistRisk = !selfP.role && !!myPrivFac && sameFacRevealed + 1 > n / 2;

  // 1. Kingdoms Draft (kgHero:)
  if (options[0].id.startsWith('kgHero:')) {
    const cands: string[] = (selfP.flags.kingdomDraft as string[]) ?? [];
    const headMatch = /为(.+)选择同势力副将/.exec(prompt);
    const chosenHead = headMatch ? headMatch[1] : undefined;
    let best = options[0], bestScore = -1e9;
    for (const o of options) {
      const name = o.id.slice(7);
      let s = HERO_TIERS[name] ?? 70;
      const h = kingdomHero(name);
      if (h) s += h.hp * 6;
      if (chosenHead) {
        if (isPerfectPair(chosenHead, name)) s += 24;
        const hh = kingdomHero(chosenHead);
        if (hh && h && (hh.hp + h.hp) % 1 === 0) s += 8;
      } else {
        if (cands.some((other) => other !== name && isPerfectPair(name, other))) s += 16;
      }
      if (s > bestScore) { bestScore = s; best = o; }
    }
    return best.id;
  }

  // 2. Reward selection (首亮 / 珠联璧合 / 半阴阳鱼)
  if (prompt.includes('选择奖励')) {
    const healOpt = options.find((o) => o.id === 'heal');
    const drawOpt = options.find((o) => o.id === 'draw');
    if (healOpt && selfP.hp <= 2 && selfP.hp < selfP.maxHp) return healOpt.id;
    if (drawOpt) return drawOpt.id;
    if (healOpt) return healOpt.id;
  }

  // 3. Reveal windows (准备阶段 · 是否明置 / 发动暗将技能 · 是否明置)
  if (prompt.includes('是否明置')) {
    const bothOpt = options.find((o) => o.id === 'both');
    const headOpt = options.find((o) => o.id === 'head');
    const depOpt = options.find((o) => o.id === 'deputy');
    const passOpt = options.find((o) => o.id === 'pass');
    if (prompt.includes('发动暗将技能')) {
      if (!ambitionistRisk || selfP.hp <= 2) {
        return (bothOpt ?? headOpt ?? depOpt ?? options[0]).id;
      }
      if (passOpt) return passOpt.id;
    }
    if (ambitionistRisk && g.round <= 2 && passOpt) return passOpt.id;
    if (!g.kingdomFirstReveal && (headOpt || bothOpt)) {
      return (bothOpt ?? headOpt)!.id;
    }
    if (selfP.kingdom && isPerfectPair(selfP.kingdom.head, selfP.kingdom.deputy) && bothOpt && !ambitionistRisk) {
      return bothOpt.id;
    }
    if (!ambitionistRisk && (g.round >= 2 || selfP.role)) {
      return (headOpt ?? depOpt ?? bothOpt ?? passOpt ?? options[0]).id;
    }
    if (passOpt) return passOpt.id;
  }

  // 4. Discard phase
  if (prompt.includes('弃牌') || prompt.includes('弃置')) {
    let worst = options[0], lowest = 1e9;
    for (const o of options) {
      const m = /:(\d+)$/.exec(o.id);
      if (m) {
        const c = handById.get(Number(m[1]));
        const val = c ? cardKeepScore(c.name) : 50;
        if (val < lowest) { lowest = val; worst = o; }
      }
    }
    return worst.id;
  }

  // 5. Dying / save with Peach
  if (prompt.includes('濒死') || prompt.includes('求桃')) {
    const res = g.resolutionStack?.length ? g.resolutionStack[g.resolutionStack.length - 1] : g.lastResolution;
    const dyingSeat = res?.currentTarget ?? g.players.findIndex((p) => p.alive && p.hp <= 0);
    const rel = dyingSeat >= 0 ? kingdomRelation(g, seat, dyingSeat) : 0;
    const peachOpt = options.find((o) => o.id !== 'pass' && o.id !== 'cancel');
    const passOpt = options.find((o) => o.id === 'pass' || o.id === 'cancel');
    if (dyingSeat === seat || rel > 0.5) {
      if (peachOpt) return peachOpt.id;
    }
    if (passOpt) return passOpt.id;
  }

  // 6. Response (闪 / 杀 / 无懈)
  if (prompt.includes('打出') || prompt.includes('响应') || prompt.includes('需要')) {
    const playOpt = options.find((o) => o.id !== 'pass' && o.id !== 'cancel');
    const passOpt = options.find((o) => o.id === 'pass' || o.id === 'cancel');
    if (prompt.includes('无懈')) {
      const res = g.resolutionStack?.length ? g.resolutionStack[g.resolutionStack.length - 1] : g.lastResolution;
      const target = res?.currentTarget;
      const trickName = res?.name ?? '';
      const isHelpful = trickName === '无中生有' || trickName === '桃园结义' || trickName === '五谷丰登' || trickName === '以逸待劳' || trickName === '远交近攻';
      const rel = target != null ? kingdomRelation(g, seat, target) : 0;
      const isCounter = !!res?.counter;
      const should = !isCounter && ((isHelpful && rel < -0.5) || (!isHelpful && rel > 0.5));
      if (should && playOpt) return playOpt.id;
      if (passOpt) return passOpt.id;
    }
    if (playOpt) return playOpt.id;
  }

  // 7. Target selection (strictly avoid hitting known same-faction allies!)
  const targetOpts = options.filter((o) => o.targetSeat !== undefined || o.id.startsWith('kgRange:'));
  if (targetOpts.length > 0) {
    const isHelpful = prompt.includes('仁德') || prompt.includes('遗计') || prompt.includes('青囊') || prompt.includes('结姻') || prompt.includes('交给') || prompt.includes('回复') || prompt.includes('直谏') || prompt.includes('淑慎') || prompt.includes('礼让');
    let best = targetOpts[0], bestScore = -1e9;
    for (const o of targetOpts) {
      let t = o.targetSeat;
      if (t === undefined && o.id.startsWith('kgRange:')) {
        const seg = o.id.split(':')[2];
        if (seg !== undefined && /^\d+$/.test(seg)) t = Number(seg);
      }
      if (t === undefined) continue;
      const tp = g.players[t];
      const rel = kingdomRelation(g, seat, t);
      let s = isHelpful ? rel * 100 : -rel * 100;
      if (isHelpful) {
        s += (tp.maxHp - tp.hp) * 18;
      } else {
        if (rel > 0.5) s -= 200;
        s += (5 - tp.hp) * 15;
        if (tp.role.startsWith('野心家')) s += 20;
        if (tp.hand.length === 0) s += 8;
      }
      if (s > bestScore) { bestScore = s; best = o; }
    }
    const cancelOpt = options.find((o) => o.id === 'cancel' || o.id === 'pass' || o.id === 'done');
    if (cancelOpt && bestScore < -40) {
      if (mem.lastPlayOpt) mem.blocked.add(mem.lastPlayOpt);
      return cancelOpt.id;
    }
    return best.id;
  }

  // 8. Invoke skill
  const invokeOpt = options.find((o) => o.id === 'invoke');
  const passOpt = options.find((o) => o.id === 'pass');
  if (invokeOpt && passOpt) {
    if (prompt.includes('苦肉') && selfP.hp <= 2) return passOpt.id;
    if (prompt.includes('裸衣') && !myHand.some((c) => c.name === '杀' || c.name === '决斗')) return passOpt.id;
    return invokeOpt.id;
  }

  // 9. Play phase
  const endOpt = options.find((o) => o.id === 'end');
  if (endOpt) {
    let best = endOpt, bestScore = 0;
    const hasEnemy = g.players.some((p, i) => i !== seat && p.alive && kingdomRelation(g, seat, i) < -0.5);
    for (const o of options) {
      if (o.id === 'end' || mem.blocked.has(o.id)) continue;
      let s = 5;
      let inner = o.id;
      let revealPenalty = 0;
      if (o.id.startsWith('kg:')) {
        const parts = o.id.split(':');
        if (parts.length >= 3) inner = parts.slice(2).join(':');
        if (ambitionistRisk && g.round <= 2) revealPenalty = 45;
      }
      const m = /^card:(\d+)$/.exec(inner);
      if (m) {
        const c = handById.get(Number(m[1]));
        if (c) {
          const t = cardMeta[c.name]?.type;
          if (c.name === '无中生有' || c.name === '以逸待劳' || c.name === '远交近攻') s = 95;
          else if (c.name === '桃') s = selfP.hp < selfP.maxHp ? 92 : -50;
          else if (t === '防具' || t === '+1马' || t === '-1马' || t === '武器') {
            const alreadyHas = selfP.equip.some((eid) => cardMeta[g.cards[eid].name]?.type === t);
            s = alreadyHas ? 2 : 84;
          } else if (c.name === '顺手牵羊' || c.name === '乐不思蜀' || c.name === '兵粮寸断') s = 82;
          else if (c.name === '过河拆桥' || c.name === '知己知彼' || c.name === '火攻') s = 76;
          else if (c.name === '酒') s = hasEnemy && myHand.some((x) => x.name === '杀' || x.name === '火杀' || x.name === '雷杀') ? 78 : -20;
          else if (c.name === '五谷丰登') s = 66;
          else if (c.name === '杀' || c.name === '火杀' || c.name === '雷杀') s = hasEnemy ? 74 : 25;
          else if (c.name === '决斗') s = hasEnemy && myHand.filter((x) => x.name === '杀').length >= 1 ? 72 : 15;
          else if (c.name === '南蛮入侵' || c.name === '万箭齐发') s = 60;
          else if (c.name === '桃园结义') {
            let net = 0;
            for (let i = 0; i < g.players.length; i++) {
              const p = g.players[i];
              if (p.alive && p.hp < p.maxHp) net += kingdomRelation(g, seat, i);
            }
            s = net > 0.2 ? 70 : -10;
          } else if (c.name === '闪电') s = -5;
        }
      } else if (inner.startsWith('skill:')) {
        if (o.label.includes('苦肉')) s = selfP.hp >= 3 && myHand.length < 4 ? 55 : -20;
        else if (o.label.includes('制衡') || o.label.includes('雄异')) s = 80;
        else if (o.label.includes('青囊') || o.label.includes('结姻')) s = 75;
        else if (o.label.includes('离间') || o.label.includes('反间') || o.label.includes('强袭') || o.label.includes('驱虎')) s = 73;
        else s = 42;
      } else if (inner.startsWith('wusheng:') || inner.startsWith('qixi:') || inner.startsWith('guose:')) {
        s = 60;
      }
      s -= revealPenalty;
      if (s > bestScore) { bestScore = s; best = o; }
    }
    mem.lastPlayOpt = best.id !== 'end' ? best.id : undefined;
    return best.id;
  }

  const nonCancel = options.find((o) => o.id !== 'cancel');
  if (!nonCancel && mem.lastPlayOpt) mem.blocked.add(mem.lastPlayOpt);
  return (nonCancel ?? options[0]).id;
}
