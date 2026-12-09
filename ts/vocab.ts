import { cardMeta, heroes } from '../../ink-sanguosha/game/catalog';
import { kingdomHeroes, isPerfectPair } from '../../ink-sanguosha/game/kingdoms-catalog';

export const MAX_SEATS = 8;
export const MAX_HAND = 20;
export const MAX_EVENTS = 48;
export const MAX_OPTIONS = 48;

export const GLOBAL_DIM = 56;
export const SEAT_INT_DIM = 9;
export const SEAT_FLOAT_DIM = 24;
export const COMP_SEAT_FLOAT_DIM = 28;
export const HAND_INT_DIM = 4;
export const EVENT_INT_DIM = 6;
export const OPT_INT_DIM = 8;
export const OPT_FLOAT_DIM = 8;
export const OMNI_SEAT_FLOAT_DIM = 12;
export const PAIR_FLOAT_DIM = 10;
export const HERO_ATTR_DIM = 20;

export function isCompetitiveMode(mode?: string): boolean {
  return mode === 'duel1v1' || mode === 'team2v2' || mode === 'team3v3';
}

export const PHASES = [
  '选将',
  '准备阶段',
  '判定阶段',
  '摸牌阶段',
  '出牌阶段',
  '弃牌阶段',
  '结束阶段',
] as const;

export const FACTIONS = ['未知', '魏', '蜀', '吴', '群', '神'] as const;
export const ROLES = ['主公', '忠臣', '反贼', '内奸'] as const;
export const SUITS = ['无', '黑桃', '红桃', '梅花', '方块'] as const;
export const CARD_TYPES = ['无', '基本', '锦囊', '延时', '武器', '防具', '+1马', '-1马'] as const;
export const EVENT_TYPES = [
  'pad',
  'skill',
  'damage',
  'heal',
  'draw',
  'judge',
  'dying',
  'death',
  'equip',
  'card',
  'status',
] as const;

export const EVENT_STAGES = [
  'none',
  'start',
  'target',
  'response',
  'redirect',
  'counter',
  'result',
  'finish',
] as const;

export const ACTION_PREFIXES = [
  'other',
  'card',
  'seat',
  'target',
  'hero',
  'skill',
  'pass',
  'end',
  'cancel',
  'invoke',
  'done',
  'recast',
  'pick',
  'spear',
  'qixi',
  'wusheng',
  'longdan',
  'guose',
  'liuli',
  'discard',
  'add',
  'top',
  'bottom',
  'hand',
  'visible',
  'faction',
  'axe',
  'confirm',
  'pick-general',
  'unit',
  'opening',
  'draft',
] as const;

export const PROMPT_TYPES = [
  'other',
  'draft',
  'play_phase',
  'choose_target',
  'respond_dodge',
  'respond_slash',
  'respond_peach',
  'respond_nullify',
  'discard_phase',
  'invoke_skill',
  'stargaze',
  'harvest',
  'extract_card',
  'rejudge',
  'give_card',
  'choose_suit',
  'choose_faction',
  'duel',
  'dying',
  'redirect_target',
  'discard_multi',
  'limited_awaken',
  'pin_dian',
  'recast_or_chain',
] as const;

export const KEY_DECK_CARD_KEYS = ['桃', '闪', '杀', '无懈可击', 'AOE', '延时', '拆顺', '过牌'] as const;

export function buildHeroAttrVector(
  hp: number,
  skills: ReadonlyArray<{ name: string; description: string }>,
  isKg = false,
): number[] {
  const txt = skills.map((s) => `${s.name}:${s.description}`).join('\n');
  const vec = new Array<number>(HERO_ATTR_DIM).fill(0);
  // 0: draw / card advantage
  if (/摸[一两三四五六七八九十\dXx]+张|多摸|补至/.test(txt)) vec[0] = 1;
  // 1: 卖血 (triggered by taking damage)
  if (/受到.*伤害[后时]|每受到[一\d]+点伤害/.test(txt)) vec[1] = 1;
  // 2: 强命 / 必中 / 无双 / 忽略防具
  if (/不能.*闪|不可被.*闪|需.*两张闪|忽略.*防具|不能响应/.test(txt)) vec[2] = 1;
  // 3: 改判 / 判定
  if (/判定牌.*替换|改判|连续判定|判定/.test(txt)) vec[3] = 1;
  // 4: 多目标 / 攻击范围 / 距离
  if (/距离|攻击范围|额外.*目标|至多[两三四]名/.test(txt)) vec[4] = 1;
  // 5: 牌面转化
  if (/当.*使用|当.*打出|视为.*使用|视为.*打出/.test(txt)) vec[5] = 1;
  // 6: 回复体力 / 救人
  if (/回复[一两三\d]+点体力|濒死/.test(txt)) vec[6] = 1;
  // 7: 拆迁 / 拿牌 / 弃置他人牌
  if (/获得.*牌|弃置.*角色.*牌|交换.*手牌/.test(txt)) vec[7] = 1;
  // 8: 防御 / 减伤 / 无效 / 免伤
  if (/防止.*伤害|伤害减|对你无效|取消自己|减少[一\d]点/.test(txt)) vec[8] = 1;
  // 9: 限定技
  if (/限定技/.test(txt)) vec[9] = 1;
  // 10: 觉醒技
  if (/觉醒技/.test(txt)) vec[10] = 1;
  // 11: 锁定技
  if (/锁定技/.test(txt)) vec[11] = 1;
  // 12: 主公技 / 君主协作
  if (/主公技|其他.*势力角色/.test(txt)) vec[12] = 1;
  // 13: 连击 / 无限杀 / 额外出杀 / 额外回合
  if (/没有次数限制|多使用.*杀|额外回合|再对/.test(txt)) vec[13] = 1;
  // 14: 翻面 / 控制 / 跳过阶段
  if (/翻面|跳过|乐不思蜀|兵粮寸断/.test(txt)) vec[14] = 1;
  // 15: 拼点 / 猜花色
  if (/拼点|猜一种花色|展示.*手牌/.test(txt)) vec[15] = 1;
  // 16: 属性伤害 / 铁索 / 闪电 / 火攻
  if (/火焰伤害|雷电伤害|铁索连环|火攻|闪电/.test(txt)) vec[16] = 1;
  // 17: 配合 / 给牌 / 团队辅助
  if (/交给.*角色|令.*角色摸|令另一名/.test(txt)) vec[17] = 1;
  // 18: 体力上限归一化
  vec[18] = Math.max(0, Math.min(1, hp / (isKg ? 3 : 5)));
  // 19: 主动出牌阶段收益技 (出牌阶段限一次等)
  if (/出牌阶段/.test(txt)) vec[19] = 1;
  return vec;
}

const stdHeroByName = new Map(heroes.map((h) => [h.name, h]));
const kgHeroByName = new Map(kingdomHeroes.map((h) => [h.name, h]));

// Deterministic tables built from ink-sanguosha catalog
const heroNames = Array.from(new Set(heroes.map((h) => h.name))).sort();
const stdHeroAttrTable: number[][] = [
  new Array<number>(HERO_ATTR_DIM).fill(0),
  ...heroNames.map((n) => {
    const h = stdHeroByName.get(n);
    return h ? buildHeroAttrVector(h.hp, h.skills, false) : new Array<number>(HERO_ATTR_DIM).fill(0);
  }),
];
const cardNames = Array.from(new Set(Object.keys(cardMeta))).sort();
const skillNames = Array.from(
  new Set(heroes.flatMap((h) => h.skills.map((s) => s.name))),
).sort();

export const heroToId = new Map<string, number>(heroNames.map((n, i) => [n, i + 1]));
export const cardNameToId = new Map<string, number>(cardNames.map((n, i) => [n, i + 1]));
export const skillToId = new Map<string, number>(skillNames.map((n, i) => [n, i + 1]));
export const heroFactionMap = Object.fromEntries(heroes.map((h) => [h.name, h.faction]));

// Shared symbol table for events / option hero-or-skill slot:
// 0 = pad/none, 1..C = cards, C+1..C+H = heroes, C+H+1..C+H+S = skills
const CARD_OFFSET = 1;
const HERO_OFFSET = CARD_OFFSET + cardNames.length;
const SKILL_OFFSET = HERO_OFFSET + heroNames.length;
export const SYMBOL_VOCAB_SIZE = SKILL_OFFSET + skillNames.length + 1;

export function lookupSymbolId(name: string | undefined): number {
  if (!name) return 0;
  const c = cardNameToId.get(name);
  if (c !== undefined) return c;
  const h = heroToId.get(name);
  if (h !== undefined) return HERO_OFFSET + h - 1;
  const s = skillToId.get(name);
  if (s !== undefined) return SKILL_OFFSET + s - 1;
  return 0;
}

export const factionToId = new Map<string, number>(FACTIONS.map((f, i) => [f, i]));
export const roleToIndex = new Map<string, number>(ROLES.map((r, i) => [r, i]));
export const suitToId = new Map<string, number>(SUITS.map((s, i) => [s, i]));
export const cardTypeToId = new Map<string, number>(CARD_TYPES.map((t, i) => [t, i]));
export const eventTypeToId = new Map<string, number>(EVENT_TYPES.map((t, i) => [t, i]));
export const eventStageToId = new Map<string, number>(EVENT_STAGES.map((s, i) => [s, i]));
export const prefixToId = new Map<string, number>(ACTION_PREFIXES.map((p, i) => [p, i]));

const skillNamesByLen = [...skillNames].sort((a, b) => b.length - a.length);

export function extractPromptSkillId(prompt: string, isKg = false): number {
  if (!prompt) return 0;
  if (isKg) {
    const head = prompt.split(/[ ·：:（(]/)[0];
    if (kgSkillToId.has(head)) return lookupKgSymbolId(head);
    const m = /发动([^\s，,。：:·（(？?！!]{2,6})/.exec(prompt);
    if (m) {
      for (const s of kgSkillNamesByLen) {
        if (m[1].includes(s)) return lookupKgSymbolId(s);
      }
    }
    for (const s of kgSkillNamesByLen) {
      if (s.length >= 2 && prompt.includes(s)) return lookupKgSymbolId(s);
    }
    return 0;
  }
  const head = prompt.split(/[ ·：:（(]/)[0];
  if (skillToId.has(head)) return lookupSymbolId(head);
  const m = /发动([^\s，,。：:·（(？?！!]{2,6})/.exec(prompt);
  if (m) {
    for (const s of skillNamesByLen) {
      if (m[1].includes(s)) return lookupSymbolId(s);
    }
  }
  for (const s of skillNamesByLen) {
    if (s.length >= 2 && prompt.includes(s)) return lookupSymbolId(s);
  }
  return 0;
}

export function classifyPrompt(prompt: string): number {
  if (!prompt) return 0;
  if (
    prompt.includes('选择你的武将') ||
    prompt.includes('选将') ||
    prompt.includes('轮选') ||
    prompt.includes('出场武将') ||
    prompt.includes('布阵') ||
    prompt.includes('先后')
  ) {
    return 1;
  }
  if (prompt.includes('转移') || prompt.includes('流离')) return 19;
  if (prompt.includes('多张') || prompt.includes('任意张') || prompt.includes('选择手牌') && prompt.includes('确定')) return 20;
  if (prompt.includes('限定技') || prompt.includes('觉醒')) return 21;
  if (prompt.includes('拼点')) return 22;
  if (prompt.includes('重铸') || prompt.includes('铁索')) return 23;
  if (prompt.includes('出牌阶段')) return 2;
  if (prompt.includes('选择目标') || prompt.includes('指定') || prompt.includes('目标') || prompt.includes('行动权') || prompt.includes('先行动')) return 3;
  if (prompt.includes('闪')) return 4;
  if (prompt.includes('决斗')) return 17;
  if (prompt.includes('濒死') || prompt.includes('求桃')) return 18;
  if (prompt.includes('桃')) return 6;
  if (prompt.includes('无懈')) return 7;
  if (prompt.includes('弃牌') || prompt.includes('弃置')) return 8;
  if (prompt.includes('观星')) return 10;
  if (prompt.includes('五谷丰登')) return 11;
  if (prompt.includes('获得') || prompt.includes('抽') || prompt.includes('顺手') || prompt.includes('过河')) return 12;
  if (prompt.includes('改判') || prompt.includes('判定')) return 13;
  if (prompt.includes('交给') || prompt.includes('仁德') || prompt.includes('遗计')) return 14;
  if (prompt.includes('花色')) return 15;
  if (prompt.includes('势力')) return 16;
  if (prompt.includes('打出') && prompt.includes('杀')) return 5;
  if (prompt.includes('发动') || prompt.includes('是否')) return 9;
  return 0;
}

export const VOCAB_SPEC = {
  maxSeats: MAX_SEATS,
  maxHand: MAX_HAND,
  maxEvents: MAX_EVENTS,
  maxOptions: MAX_OPTIONS,
  globalDim: GLOBAL_DIM,
  seatIntDim: SEAT_INT_DIM,
  seatFloatDim: SEAT_FLOAT_DIM,
  handIntDim: HAND_INT_DIM,
  eventIntDim: EVENT_INT_DIM,
  optIntDim: OPT_INT_DIM,
  optFloatDim: OPT_FLOAT_DIM,
  omniSeatFloatDim: OMNI_SEAT_FLOAT_DIM,
  pairFloatDim: PAIR_FLOAT_DIM,
  heroAttrDim: HERO_ATTR_DIM,
  heroAttrTable: stdHeroAttrTable,
  numHeroes: heroNames.length + 1,
  numCards: cardNames.length + 1,
  numSymbols: SYMBOL_VOCAB_SIZE,
  numFactions: FACTIONS.length,
  numRoles: ROLES.length,
  numSuits: SUITS.length,
  numCardTypes: CARD_TYPES.length,
  numEventTypes: EVENT_TYPES.length,
  numEventStages: EVENT_STAGES.length,
  numPrefixes: ACTION_PREFIXES.length,
  numPrompts: PROMPT_TYPES.length,
};

export const COMP_VOCAB_SPEC = {
  ...VOCAB_SPEC,
  seatFloatDim: COMP_SEAT_FLOAT_DIM,
};

// =============================================================================
// Kingdoms (国战) dedicated vocabulary
// =============================================================================
export const KINGDOM_SEAT_INT_DIM = 10;    // adds slot 9 = deputyHeroId
export const KINGDOM_SEAT_FLOAT_DIM = 24;  // v3[0..19] + public hand/defense/ambition/bothShown[20..23]
export const KINGDOM_FACTIONS = ['未知', '魏', '蜀', '吴', '群', '野心家'] as const;
export const KINGDOM_TRUE_FACTIONS = ['魏', '蜀', '吴', '群'] as const;
export const KINGDOM_ACTION_PREFIXES = [
  ...ACTION_PREFIXES,
  'kgHero',
  'kg',
  'kgRange',
  'head',
  'deputy',
  'both',
  'draw',
  'heal',
] as const;

const kgHeroNames = Array.from(new Set(kingdomHeroes.map((h) => h.name))).sort();
const kgHeroAttrTable: number[][] = [
  new Array<number>(HERO_ATTR_DIM).fill(0),
  ...kgHeroNames.map((n) => {
    const h = kgHeroByName.get(n);
    return h ? buildHeroAttrVector(h.hp, h.skills, true) : new Array<number>(HERO_ATTR_DIM).fill(0);
  }),
];
const kgSkillNames = Array.from(
  new Set(kingdomHeroes.flatMap((h) => h.skills.map((s) => s.name))),
).sort();
const kgSkillNamesByLen = [...kgSkillNames].sort((a, b) => b.length - a.length);

export const kgHeroToId = new Map<string, number>(kgHeroNames.map((n, i) => [n, i + 1]));
export const kgSkillToId = new Map<string, number>(kgSkillNames.map((n, i) => [n, i + 1]));
export const kgFactionToId = new Map<string, number>(KINGDOM_FACTIONS.map((f, i) => [f, i]));
export const kgTrueFactionToIndex = new Map<string, number>(KINGDOM_TRUE_FACTIONS.map((f, i) => [f, i]));
export const kgPrefixToId = new Map<string, number>(KINGDOM_ACTION_PREFIXES.map((p, i) => [p, i]));
export const kgHeroFactionMap = Object.fromEntries(kingdomHeroes.map((h) => [h.name, h.faction]));

const KG_CARD_OFFSET = 1;
const KG_HERO_OFFSET = KG_CARD_OFFSET + cardNames.length;
const KG_SKILL_OFFSET = KG_HERO_OFFSET + kgHeroNames.length;
export const KG_SYMBOL_VOCAB_SIZE = KG_SKILL_OFFSET + kgSkillNames.length + 1;

export function lookupKgSymbolId(name: string | undefined): number {
  if (!name) return 0;
  const c = cardNameToId.get(name);
  if (c !== undefined) return c;
  const h = kgHeroToId.get(name);
  if (h !== undefined) return KG_HERO_OFFSET + h - 1;
  const s = kgSkillToId.get(name);
  if (s !== undefined) return KG_SKILL_OFFSET + s - 1;
  return 0;
}

export function classifyKingdomPrompt(prompt: string): number {
  if (!prompt) return 0;
  if (prompt.includes('选择主将') || prompt.includes('选择同势力副将')) return 1;
  if (prompt.includes('是否明置')) return 16;
  if (prompt.includes('选择奖励')) return 9;
  return classifyPrompt(prompt);
}

export const KINGDOM_VOCAB_SPEC = {
  maxSeats: MAX_SEATS,
  maxHand: MAX_HAND,
  maxEvents: MAX_EVENTS,
  maxOptions: MAX_OPTIONS,
  globalDim: GLOBAL_DIM,
  seatIntDim: KINGDOM_SEAT_INT_DIM,
  seatFloatDim: KINGDOM_SEAT_FLOAT_DIM,
  handIntDim: HAND_INT_DIM,
  eventIntDim: EVENT_INT_DIM,
  optIntDim: OPT_INT_DIM,
  optFloatDim: OPT_FLOAT_DIM,
  omniSeatFloatDim: OMNI_SEAT_FLOAT_DIM,
  pairFloatDim: PAIR_FLOAT_DIM,
  heroAttrDim: HERO_ATTR_DIM,
  heroAttrTable: kgHeroAttrTable,
  numHeroes: kgHeroNames.length + 1,
  numCards: cardNames.length + 1,
  numSymbols: KG_SYMBOL_VOCAB_SIZE,
  numFactions: KINGDOM_FACTIONS.length,
  numRoles: KINGDOM_TRUE_FACTIONS.length,
  numSuits: SUITS.length,
  numCardTypes: CARD_TYPES.length,
  numEventTypes: EVENT_TYPES.length,
  numEventStages: EVENT_STAGES.length,
  numPrefixes: KINGDOM_ACTION_PREFIXES.length,
  numPrompts: PROMPT_TYPES.length,
};

export const KG_HERO_OFFSET_EXPORT = KG_HERO_OFFSET;
export const KG_SKILL_OFFSET_EXPORT = KG_SKILL_OFFSET;

export function vocabSpecForMode(mode?: string) {
  if (mode === 'kingdoms') return KINGDOM_VOCAB_SPEC;
  if (isCompetitiveMode(mode)) return COMP_VOCAB_SPEC;
  return VOCAB_SPEC;
}

export function buildVocabMaps(kind: 'standard' | 'kingdoms' | 'competitive') {
  const cardMetaType = Object.fromEntries(
    Object.entries(cardMeta).map(([k, v]) => [k, v.type]),
  );
  const cardMetaRange = Object.fromEntries(
    Object.entries(cardMeta)
      .filter(([, v]) => v.range !== undefined)
      .map(([k, v]) => [k, v.range]),
  );
  if (kind === 'kingdoms') {
    return {
      vocab: KINGDOM_VOCAB_SPEC,
      phases: [...PHASES],
      factions: [...KINGDOM_FACTIONS],
      roles: [...KINGDOM_TRUE_FACTIONS],
      suits: [...SUITS],
      cardTypes: [...CARD_TYPES],
      eventTypes: [...EVENT_TYPES],
      eventStages: [...EVENT_STAGES],
      actionPrefixes: [...KINGDOM_ACTION_PREFIXES],
      heroToId: Object.fromEntries(kgHeroToId),
      cardNameToId: Object.fromEntries(cardNameToId),
      skillToId: Object.fromEntries(kgSkillToId),
      heroFaction: kgHeroFactionMap,
      cardMetaType,
      cardMetaRange,
      heroOffset: KG_HERO_OFFSET,
      skillOffset: KG_SKILL_OFFSET,
      perfectPairs: kgHeroNames.flatMap((a) =>
        kgHeroNames.filter((b) => a < b && isPerfectPair(a, b)).map((b) => `${a}|${b}`),
      ),
    };
  }
  return {
    vocab: kind === 'competitive' ? COMP_VOCAB_SPEC : VOCAB_SPEC,
    phases: [...PHASES],
    factions: [...FACTIONS],
    roles: [...ROLES],
    suits: [...SUITS],
    cardTypes: [...CARD_TYPES],
    eventTypes: [...EVENT_TYPES],
    eventStages: [...EVENT_STAGES],
    actionPrefixes: [...ACTION_PREFIXES],
    heroToId: Object.fromEntries(heroToId),
    cardNameToId: Object.fromEntries(cardNameToId),
    skillToId: Object.fromEntries(skillToId),
    heroFaction: heroFactionMap,
    cardMetaType,
    cardMetaRange,
    heroOffset: HERO_OFFSET,
    skillOffset: SKILL_OFFSET,
  };
}
