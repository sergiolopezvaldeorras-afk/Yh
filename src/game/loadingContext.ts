import { LEVEL_METADATA, type LevelMetadata } from './levelMetadata';
import type { BirdType } from './types';

export interface ChapterVisualTheme {
  numeral: string;
  shortTitle: string;
  backdropSrc: string;
  accentHex: string;
  accentGlow: string;
  emberColor: string;
}

export const CHAPTER_VISUAL_THEMES: Record<string, ChapterVisualTheme> = {
  'I · Campamento del Bosque': {
    numeral: 'I',
    shortTitle: 'Bosque',
    backdropSrc: '/src/assets/images/biome_forest_camp_1795733922205.jpg',
    accentHex: '#f4b248',
    accentGlow: 'rgba(244, 178, 72, 0.24)',
    emberColor: '#ffbe55',
  },
  'II · Vigas y Cristales del Valle': {
    numeral: 'II',
    shortTitle: 'Valle',
    backdropSrc: '/src/assets/images/biome_crystal_valley_1795733922311.jpg',
    accentHex: '#7ce8b0',
    accentGlow: 'rgba(130, 224, 170, 0.22)',
    emberColor: '#a8f5c8',
  },
  'III · Pabellones de Cristal': {
    numeral: 'III',
    shortTitle: 'Cristal',
    backdropSrc: '/src/assets/images/biome_crystal_valley_1795733922311.jpg',
    accentHex: '#66d9ff',
    accentGlow: 'rgba(102, 217, 255, 0.25)',
    emberColor: '#7ae8ff',
  },
  'IV · Bastiones de Granito': {
    numeral: 'IV',
    shortTitle: 'Granito',
    backdropSrc: '/src/assets/images/biome_granite_peaks_1795733923204.jpg',
    accentHex: '#f0a54c',
    accentGlow: 'rgba(240, 165, 76, 0.24)',
    emberColor: '#f7b255',
  },
  'V · Alcázares de la Cumbre': {
    numeral: 'V',
    shortTitle: 'Cumbre',
    backdropSrc: '/src/assets/images/biome_granite_peaks_1795733923204.jpg',
    accentHex: '#ffd18a',
    accentGlow: 'rgba(216, 180, 128, 0.24)',
    emberColor: '#ffd18a',
  },
  'VI · Ciudadelas de Acero Imperial': {
    numeral: 'VI',
    shortTitle: 'Acero',
    backdropSrc: '/src/assets/images/biome_steel_citadel_1795733924114.jpg',
    accentHex: '#ff7b3b',
    accentGlow: 'rgba(255, 118, 56, 0.28)',
    emberColor: '#ff7b3b',
  },
};

export interface HeroTacticalBrief {
  name: string;
  ability: string;
  tip: string;
}

export const HERO_TACTICAL_BRIEFS: Record<BirdType, HeroTacticalBrief> = {
  red: {
    name: 'Cocodrilo',
    ability: 'Onda de Choque',
    tip: 'Activa su rugido sísmico cerca de pilares de madera para derribar apoyos completos.',
  },
  yellow: {
    name: 'Lobo Ártico',
    ability: 'Impulso Supersónico',
    tip: 'Dispara su aceleración en pleno vuelo para perforar vitrales y vigas en línea recta.',
  },
  black: {
    name: 'Hipopótamo',
    ability: 'Explosión Radial',
    tip: 'Detona su carga pesada en el núcleo de piedra o acero para abrir brechas estructurales.',
  },
  zeus: {
    name: 'Zeus',
    ability: 'Relámpago Olímpico',
    tip: 'Descarga rayos en cadena sobre estructuras metálicas para conducir daño masivo.',
  },
  specter: {
    name: 'Espectro',
    ability: 'Grieta Abisal',
    tip: 'Invoca el vórtice espectral para disolver juntas de mortero y elevar bloques pesados.',
  },
};

export interface ContextualLoadingInfo {
  level: LevelMetadata;
  theme: ChapterVisualTheme;
  leadHero: HeroTacticalBrief;
  leadHeroType: BirdType;
  stageNum: string;
}

export function getContextualLoadingInfo(levelIndex = 0): ContextualLoadingInfo {
  const safeIdx = Math.max(0, Math.min(LEVEL_METADATA.length - 1, Math.floor(levelIndex)));
  const level = LEVEL_METADATA[safeIdx] ?? LEVEL_METADATA[0];
  const theme = CHAPTER_VISUAL_THEMES[level.chapter] ?? {
    numeral: 'I',
    shortTitle: 'Bosque',
    backdropSrc: '/src/assets/images/biome_forest_camp_1795733922205.jpg',
    accentHex: '#f4b248',
    accentGlow: 'rgba(244, 178, 72, 0.24)',
    emberColor: '#ffbe55',
  };
  const leadHeroType: BirdType = level.birds[0] ?? 'red';
  const leadHero = HERO_TACTICAL_BRIEFS[leadHeroType] ?? HERO_TACTICAL_BRIEFS.red;
  return {
    level,
    theme,
    leadHero,
    leadHeroType,
    stageNum: String(level.id).padStart(2, '0'),
  };
}

export function clampLoadProgress(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, Math.round(value)));
}

export function stepDisplayProgress(
  current: number,
  target: number,
  dtMs: number,
): number {
  const clampedTarget = Math.max(0, Math.min(100, target));
  if (clampedTarget <= current) {
    return clampedTarget === 100 ? 100 : current;
  }
  const dt = Math.min(Math.max(dtMs, 0), 50) / 1000;
  const diff = clampedTarget - current;
  if (diff < 0.25) return clampedTarget;
  const speed = Math.max(22, diff * 7.5);
  return Math.min(clampedTarget, current + speed * dt);
}
