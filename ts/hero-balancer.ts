import { heroesForRuleset, type Ruleset } from '../../ink-sanguosha/game/catalog';
import { kingdomHeroes } from '../../ink-sanguosha/game/kingdoms-catalog';
import { duelHeroes } from '../../ink-sanguosha/game/ranked-pool';
import type { TableMode } from '../../ink-sanguosha/game/room-rules';

export interface BalancerOption {
  id: string;
  label: string;
}

export interface HeroCoverageStats {
  poolSize: number;
  covered: number;
  totalPicks: number;
  min: number;
  max: number;
  mean: number;
  std: number;
}

export function isHeroPickDecision(options: readonly BalancerOption[]): boolean {
  if (!options.length) return false;
  const id = options[0].id;
  return id.startsWith('hero:') || id.startsWith('kgHero:') || id.startsWith('pick-general:');
}

export function heroNameFromOption(opt: BalancerOption): string | null {
  if (opt.id.startsWith('hero:')) return opt.id.slice(5);
  if (opt.id.startsWith('kgHero:')) return opt.id.slice(7);
  if (opt.id.startsWith('pick-general:')) {
    const lbl = opt.label.trim();
    if (!lbl || lbl.startsWith('暗将')) return null;
    return lbl;
  }
  return null;
}

/**
 * Tracks per-hero appearance counts across BC data collection & PPO rollouts,
 * picking the least-played legal hero during balanced-draft episodes so every
 * hero in the mode's eligible pool receives uniform experience.
 */
export class HeroBalancer {
  private readonly counts = new Map<string, number>();

  constructor(mode: TableMode, ruleset: Ruleset | 'mixed') {
    const names = HeroBalancer.eligibleHeroes(mode, ruleset);
    for (const n of names) this.counts.set(n, 0);
  }

  static eligibleHeroes(mode: TableMode, ruleset: Ruleset | 'mixed'): string[] {
    if (mode === 'kingdoms') return kingdomHeroes.map((h) => h.name);
    if (mode === 'duel1v1') return duelHeroes().map((h) => h.name);
    const rs: Ruleset = ruleset === 'mixed' ? 'all' : ruleset;
    return heroesForRuleset(rs).map((h) => h.name);
  }

  /** Pick the least-played legal hero option (random tie-breaking) and increment its count. */
  pickOption(options: readonly BalancerOption[], randFn: () => number = Math.random): string {
    let minCount = Infinity;
    const best: BalancerOption[] = [];
    for (const o of options) {
      const hero = heroNameFromOption(o);
      if (!hero) continue;
      const c = this.counts.get(hero) ?? 0;
      if (c < minCount) {
        minCount = c;
        best.length = 0;
        best.push(o);
      } else if (c === minCount) {
        best.push(o);
      }
    }
    if (best.length === 0) {
      return options[Math.floor(randFn() * options.length)].id;
    }
    const chosen = best[Math.floor(randFn() * best.length)];
    const chosenHero = heroNameFromOption(chosen);
    if (chosenHero) {
      this.counts.set(chosenHero, (this.counts.get(chosenHero) ?? 0) + 1);
    }
    return chosen.id;
  }

  /** Record a hero selected by an organic/strategic policy (heuristic or RL) so balanced games compensate. */
  recordChoice(options: readonly BalancerOption[], choiceId: string): void {
    const opt = options.find((o) => o.id === choiceId);
    if (!opt) return;
    const hero = heroNameFromOption(opt);
    if (hero) {
      this.counts.set(hero, (this.counts.get(hero) ?? 0) + 1);
    }
  }

  stats(): HeroCoverageStats {
    const vals = Array.from(this.counts.values());
    const poolSize = vals.length;
    if (poolSize === 0) {
      return { poolSize: 0, covered: 0, totalPicks: 0, min: 0, max: 0, mean: 0, std: 0 };
    }
    let min = Infinity;
    let max = 0;
    let sum = 0;
    let covered = 0;
    for (const v of vals) {
      if (v < min) min = v;
      if (v > max) max = v;
      if (v > 0) covered++;
      sum += v;
    }
    const mean = sum / poolSize;
    let varSum = 0;
    for (const v of vals) varSum += (v - mean) ** 2;
    return {
      poolSize,
      covered,
      totalPicks: sum,
      min,
      max,
      mean: Number(mean.toFixed(2)),
      std: Number(Math.sqrt(varSum / poolSize).toFixed(2)),
    };
  }
}
