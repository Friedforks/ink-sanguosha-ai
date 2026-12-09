import { cardMeta, heroes } from '../../ink-sanguosha/game/catalog';
import { kingdomHeroes } from '../../ink-sanguosha/game/kingdoms-catalog';

export const MAX_SEATS = 8;
export const MAX_HAND = 16;
export const MAX_EVENTS = 48;
export const MAX_OPTIONS = 32;

export const GLOBAL_DIM = 40;
export const SEAT_INT_DIM = 9;
export const SEAT_FLOAT_DIM = 16;
export const COMP_SEAT_FLOAT_DIM = 24;
export const HAND_INT_DIM = 4;
export const EVENT_INT_DIM = 6;
export const OPT_INT_DIM = 7;
export const OPT_FLOAT_DIM = 8;
export const OMNI_SEAT_FLOAT_DIM = 12;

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
] as const;

// Deterministic tables built from ink-sanguosha catalog
const heroNames = Array.from(new Set(heroes.map((h) => h.name))).sort();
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
export const KINGDOM_SEAT_FLOAT_DIM = 20;  // adds headShown, deputyShown, isKnownAlly, isKnownEnemy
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
const kgSkillNames = Array.from(
  new Set(kingdomHeroes.flatMap((h) => h.skills.map((s) => s.name))),
).sort();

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
