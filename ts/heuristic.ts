import { cardMeta } from '../../ink-sanguosha/game/catalog';
import { isPerfectPair, kingdomHero } from '../../ink-sanguosha/game/kingdoms-catalog';
import { getDecision, view } from '../../ink-sanguosha/game/engine';
import type { Game } from '../../ink-sanguosha/game/types';

const HERO_TIERS: Record<string, number> = {
  // 神将 & 强力核心
  神曹操: 99, 神周瑜: 97, 神赵云: 96, 神甘宁: 96, 神吕蒙: 95, 神诸葛亮: 94, 神司马懿: 95,
  神关羽: 86, 神吕布: 90, 神刘备: 91, 神陆逊: 92, 神张辽: 91,
  // 界限突破 / 高强度常驻
  界孙权: 96, 界徐盛: 94, 界黄盖: 91, 界吕布: 90, 界张辽: 92, 界郭嘉: 94, 界司马懿: 91,
  界马超: 88, 界赵云: 89, 界甘宁: 88, 界周瑜: 89, 界大乔: 86, 界陆逊: 88, 界张飞: 87,
  界曹操: 90, 界吴国太: 88, 界凌统: 87, 界法正: 89, 界高顺: 88, 界华佗: 94, 界许褚: 85,
  // 标准 & 扩展名将
  孙权: 95, 华佗: 93, 郭嘉: 92, 荀彧: 92, 鲁肃: 92, 贾诩: 91, 貂蝉: 90, 曹操: 89, 曹丕: 89,
  许攸: 93, 陈琳: 88, 钟会: 86, 邓艾: 86, 王基: 88, 李典: 86, 步练师: 85, 刘禅: 84,
  张辽: 88, 张郃: 88, 司马懿: 87, 甄姬: 86, 袁绍: 86, 周瑜: 85, 刘备: 84, 徐晃: 84, 郝昭: 86,
  黄月英: 83, 孙尚香: 82, 甘宁: 81, 大乔: 80, 太史慈: 82, 庞统: 83, 卧龙诸葛亮: 82,
  荀攸: 87, 法正: 85, 曹植: 82, 曹冲: 86, 郭淮: 78, 曹彰: 81, 曹昂: 84, 徐庶: 83, SP徐庶: 86,
  诸葛亮: 79, 赵云: 78, 吕布: 77, 马超: 75, 关羽: 74, 夏侯惇: 72, 陆逊: 71, 孙策: 76,
  夏侯渊: 82, 黄忠: 82, 魏延: 80, 庞德: 79, 张春华: 85, 陆抗: 87, 蒯良蒯越: 86, 周妃: 84,
  张飞: 70, 许褚: 68, 黄盖: 66, 吕蒙: 62, 姜维: 83, 祝融: 79, 孟获: 77, 左慈: 87,
  张角: 80, 于吉: 81, 蔡文姬: 83, 小乔: 82, 周泰: 81, 典韦: 80, 颜良文丑: 83,
  // 国战强将补充
  乐进: 79, 甘夫人: 78, 丁奉: 79, 孔融: 76, 田丰: 78, 纪灵: 75, 邹氏: 81, 马腾: 82,
  潘凤: 72, 沙摩柯: 82, 蒋钦: 76, 崔琰毛玠: 80, 君刘备: 88, 君张角: 86, 君孙权: 89, 君曹操: 90,
};

const COMMANDER_BONUS: Record<string, number> = {
  孙权: 12, 华佗: 14, 界华佗: 14, 刘备: 12, 曹操: 10, 界曹操: 11, 郭嘉: 11, 界郭嘉: 12,
  曹丕: 10, 步练师: 10, 荀彧: 10, 鲁肃: 9, 左慈: 9, 刘禅: 10,
};

const DUEL_BONUS: Record<string, number> = {
  孙权: 12, 貂蝉: 11, 吕布: 10, 界吕布: 12, 黄月英: 10, 界徐盛: 12, 司马懿: 9, 界司马懿: 10,
  甘宁: 9, 界甘宁: 10, 太史慈: 9, 张辽: 9, 界张辽: 10, 许褚: 7, 赵云: 8, 界赵云: 10,
};

const KEEP_VALUE: Record<string, number> = {
  桃: 100, 无懈可击: 86, '无懈可击·国': 86, 闪: 82, 酒: 84, 无中生有: 78, 以逸待劳: 80, 远交近攻: 78,
  顺手牵羊: 75, 乐不思蜀: 74, 兵粮寸断: 73, 过河拆桥: 70, 知己知彼: 70, 火攻: 68,
  决斗: 66, 南蛮入侵: 64, 万箭齐发: 63, 铁索连环: 56, 杀: 55, 火杀: 59, 雷杀: 59,
  桃园结义: 52, 五谷丰登: 50, 借刀杀人: 44, 闪电: 20,
};

const ALIGN_ATTACK_CARDS = new Set([
  '杀', '火杀', '雷杀', '决斗', '火攻', '乐不思蜀', '兵粮寸断', '顺手牵羊', '过河拆桥', '铁索连环',
]);
const ALIGN_HELPFUL_SKILLS = new Set([
  '仁德', '青囊', '结姻', '护驾', '激将', '救援', '黄天', '颂威', '暴虐',
  '遗计', '节命', '补益', '举荐', '安恤', '直谏', '好施', '恩怨', '甘露', '明策', '授印',
]);

function estimateLordAlignment(obs: ReturnType<typeof view>, selfSeat: number): number[] {
  const n = obs.players.length;
  const score = new Array<number>(n).fill(0);
  const lord = obs.players.findIndex((p) => p.role === '主公');
  if (lord >= 0) score[lord] = 1.0;

  for (const ev of obs.events ?? []) {
    if (ev.from === undefined || ev.to === undefined || ev.from === ev.to) continue;
    const from = ev.from, to = ev.to;
    if (from < 0 || from >= n || to < 0 || to >= n) continue;
    if (ev.type === 'damage') {
      if (to === lord) score[from] -= 0.75;
      else if (score[to] <= -0.3) score[from] += 0.38;
      else if (score[to] >= 0.3 && from !== lord) score[from] -= 0.3;
    } else if (ev.type === 'heal') {
      if (to === lord) score[from] += 0.8;
      else if (score[to] <= -0.3) score[from] -= 0.5;
      else if (score[to] >= 0.35) score[from] += 0.35;
    } else if (ev.type === 'card' && ALIGN_ATTACK_CARDS.has(ev.label)) {
      if (ev.stage && ev.stage !== 'target') continue;
      if (to === lord) score[from] -= 0.55;
      else if (score[to] <= -0.3) score[from] += 0.25;
      else if (score[to] >= 0.35 && from !== lord) score[from] -= 0.2;
    } else if (ev.type === 'skill') {
      if (ALIGN_HELPFUL_SKILLS.has(ev.label)) {
        if (to === lord) score[from] += 0.5;
        else if (score[to] <= -0.3) score[from] -= 0.35;
        else if (score[to] >= 0.35) score[from] += 0.25;
      } else {
        if (to === lord) score[from] -= 0.45;
        else if (score[to] <= -0.3) score[from] += 0.22;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const r = obs.players[i].role;
    if (r === '主公' || r === '忠臣') score[i] = 1.0;
    else if (r === '反贼') score[i] = -1.0;
    else if (r === '内奸') score[i] = -0.15;
    else score[i] = Math.max(-1, Math.min(1, score[i]));
  }
  const myRole = obs.players[selfSeat].role;
  if (myRole === '主公' || myRole === '忠臣') score[selfSeat] = 1.0;
  else if (myRole === '反贼') score[selfSeat] = -1.0;
  return score;
}

const HELPFUL_PROMPT_KEYS = [
  '仁德', '遗计', '节命', '青囊', '结姻', '交给', '回复', '补益', '举荐',
  '安恤', '直谏', '好施', '明策', '恩怨', '护驾', '激将', '救援', '授印',
];
const HOSTILE_INVOKE_KEYS = [
  '铁骑', '烈弓', '狂斧', '猛进', '刚烈', '反馈', '雷击', '天香', '伏枥',
  '寒冰剑', '麒麟弓', '雌雄', '贯石斧', '青龙', '放逐', '断肠', '流离',
  '破军', '潜袭', '烈刃', '焚心', '狂骨', '诛害', '暴虐', '鸩毒',
];

function extractTargetSeatFromOpt(
  o: { id: string; label: string; targetSeat?: number },
  players: ReturnType<typeof view>['players'],
): number | undefined {
  if (o.targetSeat !== undefined) return o.targetSeat;
  const m = /^(?:seat|target|unit|opening):(\d+)$/.exec(o.id);
  if (m) return Number(m[1]);
  const m2 = /^(?:give|yiji|fanjian|lijian):(\d+)$/.exec(o.id);
  if (m2) {
    const idx = Number(m2[1]);
    if (idx >= 0 && idx < players.length) return idx;
  }
  for (let i = 0; i < players.length; i++) {
    const pn = players[i].name;
    if (pn && o.label.includes(pn)) return i;
  }
  return undefined;
}

function relationScore(obs: ReturnType<typeof view>, selfSeat: number, targetSeat: number, align: number[]): number {
  if (targetSeat === selfSeat) return 1.0;
  const myRole = obs.players[selfSeat].role;
  if (myRole === '暖色' || myRole === '冷色') return obs.players[targetSeat].role === myRole ? 1.0 : -1.0;
  const a = align[targetSeat];
  if (myRole === '主公' || myRole === '忠臣') return a;
  if (myRole === '反贼') return -a;
  const lord = obs.players.findIndex((p) => p.role === '主公');
  const aliveOthers = obs.players.filter((p, idx) => idx !== selfSeat && p.alive).length;
  if (aliveOthers === 1) return -1.0;
  if (targetSeat === lord) {
    return obs.players[lord].hp <= 2 ? 0.8 : -0.15;
  }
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

function aoeNetScore(
  obs: ReturnType<typeof view>,
  selfSeat: number,
  align: number[],
  mode: string | undefined,
  cardName: string,
): number {
  const is3v3 = mode === 'team3v3';
  const mySide = obs.players[selfSeat].role;
  let allyRisk = 0, enemyGain = 0;
  for (let i = 0; i < obs.players.length; i++) {
    if (i === selfSeat) continue;
    const p = obs.players[i];
    if (!p.alive) continue;
    const rel = relationScore(obs, selfSeat, i, align);
    const weight = is3v3 && (i === 1 || i === 4) ? 2.6 : 1.0;
    const lethalBoost = p.hp <= 1 ? 1.8 : 1.0;
    if (rel > 0.3) {
      // Check legally visible ally hand for Dodge/Slash
      let covered = false;
      if (p.hand) {
        covered = cardName === '万箭齐发'
          ? p.hand.some((c) => c.name === '闪')
          : p.hand.some((c) => c.name === '杀' || c.name === '火杀' || c.name === '雷杀');
      }
      if (!covered) allyRisk += weight * lethalBoost;
      if (is3v3 && p.role === mySide && (i === 1 || i === 4) && p.hp <= 1 && !covered) {
        allyRisk += 5.0; // Never risk killing own 1-HP commander!
      }
    } else if (rel < -0.3) {
      enemyGain += weight * lethalBoost;
    }
  }
  return enemyGain > allyRisk * 1.1 ? 68 : allyRisk >= 4.0 ? -30 : 28;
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
  const is3v3 = g.mode === 'team3v3';
  const isDuel = g.mode === 'duel1v1';
  const is2v2 = g.mode === 'team2v2';

  // 0a. Competitive general pool snake draft (pick-general:<idx>)
  if (options[0].id.startsWith('pick-general:')) {
    let best = options[0], bestScore = -1e9;
    for (const o of options) {
      let s: number;
      if (o.label.startsWith('暗将')) {
        s = 73; // Expected blind slot value
      } else {
        const hName = o.label.trim();
        s = HERO_TIERS[hName] ?? 70;
        if (isDuel) s += DUEL_BONUS[hName] ?? 0;
        else if (is3v3) s += (COMMANDER_BONUS[hName] ?? 0) * 0.6;
      }
      if (s > bestScore) { bestScore = s; best = o; }
    }
    return best.id;
  }

  // 0b. Competitive draft order / 3v3 first-turn / 3v3 commander unit scheduling
  if (options[0].id.startsWith('draft:') || options[0].id.startsWith('opening:')) {
    return options[0].id;
  }
  if (options[0].id.startsWith('unit:')) {
    let best = options[0], bestScore = -1e9;
    for (const o of options) {
      const uSeat = Number(o.id.slice(5));
      const up = obs.players[uSeat];
      if (!up) continue;
      const isCmd = uSeat === 1 || uSeat === 4;
      let s = up.handCount * 10 + (isCmd ? 6 : 16);
      if (up.hp <= 1) s -= 12;
      if (up.hand?.some((c) => c.name === '杀' || c.name === '无中生有' || c.name === '顺手牵羊')) s += 14;
      if (s > bestScore) { bestScore = s; best = o; }
    }
    return best.id;
  }

  // 1. Hero draft & competitive lineup
  if (options[0].id.startsWith('hero:')) {
    const isCommanderPick = is3v3 && prompt.includes('主帅');
    let best = options[0], bestScore = -1e9;
    for (const o of options) {
      const hName = o.id.slice(5);
      let s = HERO_TIERS[hName] ?? 68;
      if (self.role === '主公' && (hName === '曹操' || hName === '孙权' || hName === '刘备' || hName === '界曹操')) s += 9;
      if (self.role === '内奸' && (hName === '孙权' || hName === '貂蝉' || hName === '吕布' || hName === '华佗' || hName === '界孙权')) s += 7;
      if (isCommanderPick) s += COMMANDER_BONUS[hName] ?? 0;
      if (isDuel) s += DUEL_BONUS[hName] ?? 0;
      if (is2v2) s += (DUEL_BONUS[hName] ?? 0) * 0.5 + (COMMANDER_BONUS[hName] ?? 0) * 0.4;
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

  // 4. Response to Slash (闪) or 南蛮/决斗 (杀) or Nullify
  if (prompt.includes('打出') || prompt.includes('响应') || prompt.includes('需要')) {
    const playOpt = options.find((o) => o.id !== 'pass' && o.id !== 'cancel');
    const passOpt = options.find((o) => o.id === 'pass' || o.id === 'cancel');
    if (prompt.includes('无懈')) {
      const target = obs.resolution?.currentTarget;
      const trickName = obs.resolution?.name ?? '';
      const isHelpfulTrick = trickName === '无中生有' || trickName === '桃园结义' || trickName === '五谷丰登';
      const rel = target != null ? relationScore(obs, seat, target, align) : 0;
      const isCounteringNullify = !!obs.resolution?.counter;
      const targetPriority = is3v3 && (target === 1 || target === 4) ? 0.45 : 0.35;
      const shouldNullify = !isCounteringNullify && ((isHelpfulTrick && rel < -0.3) || (!isHelpfulTrick && rel > targetPriority));
      if (shouldNullify && playOpt) return playOpt.id;
      if (passOpt) return passOpt.id;
    }
    if (playOpt) return playOpt.id;
  }

  // 5. Target selection (seat:* / target:* / named target options)
  const resolvedTargets = options
    .map((o) => ({ o, t: extractTargetSeatFromOpt(o, obs.players) }))
    .filter((x): x is { o: (typeof options)[number]; t: number } => x.t !== undefined);
  if (resolvedTargets.length > 0) {
    const isHelpful = HELPFUL_PROMPT_KEYS.some((k) => prompt.includes(k));
    let best = resolvedTargets[0].o, bestScore = -1e9, bestRel = 0;
    for (const { o, t } of resolvedTargets) {
      const tp = obs.players[t];
      const rel = relationScore(obs, seat, t, align);
      let s = isHelpful ? rel * 100 : -rel * 100;
      if (isHelpful) {
        if (rel < -0.2) s -= 250;
        s += (tp.maxHp - tp.hp) * 18;
        if (is3v3 && (t === 1 || t === 4)) s += 35;
      } else {
        if (rel > 0.2) s -= 300;
        s += (5 - tp.hp) * 14;
        if (self.role === '反贼' && tp.role === '主公') s += 35;
        if (is3v3 && (t === 1 || t === 4) && rel < 0) s += 55;
        if (tp.handCount === 0) s += 10;
      }
      if (s > bestScore) { bestScore = s; best = o; bestRel = rel; }
    }
    const cancelOpt = options.find((o) => o.id === 'cancel' || o.id === 'pass' || o.id === 'done');
    if (cancelOpt) {
      if (!isHelpful && bestRel > 0.2) {
        if (mem.lastPlayOpt) mem.blocked.add(mem.lastPlayOpt);
        return cancelOpt.id;
      }
      if (isHelpful && bestRel < -0.2) {
        if (mem.lastPlayOpt) mem.blocked.add(mem.lastPlayOpt);
        return cancelOpt.id;
      }
      if (bestScore < -20) {
        if (mem.lastPlayOpt) mem.blocked.add(mem.lastPlayOpt);
        return cancelOpt.id;
      }
    }
    return best.id;
  }

  // 6. Skill invoke (yes/no with strict friendly-fire protection)
  const invokeOpt = options.find((o) => o.id === 'invoke');
  const passOpt = options.find((o) => o.id === 'pass');
  if (invokeOpt && passOpt) {
    if (prompt.includes('苦肉') && self.hp <= 2) return passOpt.id;
    if (prompt.includes('裸衣') && !myHand.some((c) => c.name === '杀' || c.name === '火杀' || c.name === '雷杀' || c.name === '决斗')) return passOpt.id;
    if (HOSTILE_INVOKE_KEYS.some((k) => prompt.includes(k))) {
      let tgt = obs.players.findIndex((p, idx) => idx !== seat && p.name && prompt.includes(p.name));
      if (tgt < 0 && obs.resolution?.currentTarget != null && obs.resolution.currentTarget !== seat) {
        tgt = obs.resolution.currentTarget;
      } else if (tgt < 0 && obs.resolution?.source != null && obs.resolution.source !== seat) {
        tgt = obs.resolution.source;
      }
      if (tgt >= 0 && relationScore(obs, seat, tgt, align) > 0.25) {
        return passOpt.id;
      }
    }
    return invokeOpt.id;
  }

  // 7. Play phase
  const endOpt = options.find((o) => o.id === 'end');
  if (endOpt) {
    let best = endOpt, bestScore = 0;
    const hasEnemy = obs.players.some((p, i) => i !== seat && p.alive && relationScore(obs, seat, i, align) < -0.15);
    const hasAlly = obs.players.some((p, i) => i !== seat && p.alive && relationScore(obs, seat, i, align) > 0.25);
    const hasInjuredAlly = obs.players.some((p, i) => p.alive && p.hp < p.maxHp && (i === seat || relationScore(obs, seat, i, align) > 0.25));
    const aliveEnemies = obs.players.filter((p, i) => i !== seat && p.alive && relationScore(obs, seat, i, align) < -0.15).length;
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
          } else if (c.name === '顺手牵羊' || c.name === '乐不思蜀' || c.name === '兵粮寸断') s = hasEnemy ? 82 : 20;
          else if (c.name === '过河拆桥' || c.name === '火攻') s = hasEnemy ? 76 : 20;
          else if (c.name === '酒') s = hasEnemy && myHand.some((x) => x.name === '杀' || x.name === '火杀' || x.name === '雷杀') ? 80 : -20;
          else if (c.name === '铁索连环') s = 30;
          else if (c.name === '五谷丰登') s = 68;
          else if (c.name === '杀' || c.name === '火杀' || c.name === '雷杀') s = hasEnemy ? 74 : 25;
          else if (c.name === '决斗') s = hasEnemy && myHand.some((x) => x.name === '杀' || x.name === '火杀' || x.name === '雷杀') ? 72 : 15;
          else if (c.name === '南蛮入侵' || c.name === '万箭齐发') s = aoeNetScore(obs, seat, align, g.mode, c.name);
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
        if (o.label.includes('苦肉')) s = self.hp >= 3 && myHand.length < 4 ? 58 : -20;
        else if (o.label.includes('制衡')) s = myHand.length >= 2 ? 84 : 15;
        else if (o.label.includes('青囊')) s = hasInjuredAlly ? 86 : -20;
        else if (o.label.includes('结姻')) s = hasInjuredAlly && myHand.length >= 2 ? 85 : -20;
        else if (o.label.includes('仁德') || o.label.includes('明策') || o.label.includes('安恤') || o.label.includes('直谏') || o.label.includes('举荐')) s = hasAlly && myHand.length >= 2 ? 77 : -10;
        else if (o.label.includes('离间')) s = aliveEnemies >= 2 ? 81 : -10;
        else if (o.label.includes('强袭')) s = hasEnemy && (self.equip.some((e) => cardMeta[e.name]?.type === '武器') || self.hp >= 3) ? 79 : -10;
        else if (
          o.label.includes('反间') || o.label.includes('驱虎') || o.label.includes('缔盟') ||
          o.label.includes('挑衅') || o.label.includes('散谣') || o.label.includes('峻刑') ||
          o.label.includes('攻心') || o.label.includes('灭计') || o.label.includes('排异') ||
          o.label.includes('弓骑') || o.label.includes('解烦') || o.label.includes('乱击') ||
          o.label.includes('奇策') || o.label.includes('眩惑') || o.label.includes('业炎') ||
          o.label.includes('琴音') || o.label.includes('甘露')
        ) {
          s = hasEnemy ? 78 : -10;
        } else {
          s = hasEnemy ? 66 : 30;
        }
      } else if (
        o.id.startsWith('wusheng:') || o.id.startsWith('longdan:') ||
        o.id.startsWith('qixi:') || o.id.startsWith('guose:') || o.id.startsWith('spear:')
      ) {
        s = hasEnemy ? 68 : 20;
      }
      if (s > bestScore) { bestScore = s; best = o; }
    }
    mem.lastPlayOpt = best.id !== 'end' ? best.id : undefined;
    return best.id;
  }

  // 8. Smart card/multi-card sub-menu fallback (avoid dumping 桃/无懈 unnecessarily)
  const addOpts = options.filter((o) => /^(?:add|hand|card|discard|top|bottom|visible|pick):(\d+)$/.test(o.id));
  const doneOpt = options.find((o) => o.id === 'done' || o.id === 'confirm');
  if (addOpts.length > 0) {
    const isTakeMenu = prompt.includes('获得') || prompt.includes('顺手') || prompt.includes('五谷') || prompt.includes('观星') || prompt.includes('挑选') || prompt.includes('拿') || prompt.includes('取');
    let chosenAdd = addOpts[0], bestCardScore = isTakeMenu ? -1e9 : 1e9;
    for (const o of addOpts) {
      const m = /:(\d+)$/.exec(o.id);
      const cid = m ? Number(m[1]) : undefined;
      const c = cid !== undefined ? (handById.get(cid) ?? g.cards[cid]) : undefined;
      const val = c ? cardKeepScore(c.name) : 50;
      if (isTakeMenu ? val > bestCardScore : val < bestCardScore) {
        bestCardScore = val;
        chosenAdd = o;
      }
    }
    if (doneOpt && !isTakeMenu && bestCardScore >= 76) {
      return doneOpt.id;
    }
    return chosenAdd.id;
  }
  if (doneOpt) return doneOpt.id;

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
      let s = HERO_TIERS[name] ?? 72;
      const h = kingdomHero(name);
      if (h) s += h.hp * 6;
      if (chosenHead) {
        if (isPerfectPair(chosenHead, name)) s += 26;
        const hh = kingdomHero(chosenHead);
        if (hh && h && Number.isInteger(hh.hp + h.hp)) s += 8;
      } else {
        if (cands.some((other) => other !== name && isPerfectPair(name, other))) s += 18;
      }
      if (s > bestScore) { bestScore = s; best = o; }
    }
    return best.id;
  }

  // 2. Reward selection
  if (prompt.includes('选择奖励')) {
    const healOpt = options.find((o) => o.id === 'heal');
    const drawOpt = options.find((o) => o.id === 'draw');
    if (healOpt && selfP.hp <= 2 && selfP.hp < selfP.maxHp) return healOpt.id;
    if (drawOpt) return drawOpt.id;
    if (healOpt) return healOpt.id;
  }

  // 3. Reveal windows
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

  // 6. Response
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

  // 7. Target selection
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
    if (prompt.includes('裸衣') && !myHand.some((c) => c.name === '杀' || c.name === '火杀' || c.name === '雷杀' || c.name === '决斗')) return passOpt.id;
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
          else if (c.name === '决斗') s = hasEnemy && myHand.some((x) => x.name === '杀' || x.name === '火杀' || x.name === '雷杀') ? 72 : 15;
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
