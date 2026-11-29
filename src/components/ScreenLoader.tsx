import { useEffect, useRef, useState } from 'react';
import { getContextualLoadingInfo, stepDisplayProgress } from '../game/loadingContext';
import { FortressDioramaSvg } from './FortressDioramaSvg';

export interface ScreenLoaderProps {
  label?: string;
  stageLabel?: string;
  visible?: boolean;
  levelIndex?: number;
  progress?: number;
  embedded?: boolean;
}

export function ScreenLoader({
  label = 'Preparando escenario...',
  stageLabel,
  visible = true,
  levelIndex = 0,
  progress,
  embedded = false,
}: ScreenLoaderProps) {
  const hasRealProgress = typeof progress === 'number' && Number.isFinite(progress);
  const targetProgress = hasRealProgress ? Math.max(0, Math.min(100, progress)) : 0;
  const [displayProgress, setDisplayProgress] = useState<number>(targetProgress);
  const displayRef = useRef<number>(targetProgress);
  const targetRef = useRef<number>(targetProgress);
  const backdropImgRef = useRef<HTMLImageElement | null>(null);
  targetRef.current = targetProgress;

  useEffect(() => {
    const img = backdropImgRef.current;
    if (img && typeof img.decode === 'function') {
      img.decode().catch(() => {});
    }
  }, [levelIndex]);

  useEffect(() => {
    if (!hasRealProgress) return;
    if (targetProgress < displayRef.current) {
      displayRef.current = targetProgress;
      setDisplayProgress(targetProgress);
      return;
    }

    let rafId = 0;
    let lastTime = performance.now();

    const tick = (now: number) => {
      const dtMs = now - lastTime;
      lastTime = now;
      const next = stepDisplayProgress(displayRef.current, targetRef.current, dtMs);
      if (Math.abs(next - displayRef.current) >= 0.05 || next !== displayRef.current) {
        displayRef.current = next;
        setDisplayProgress(next);
      }
      if (Math.abs(targetRef.current - displayRef.current) > 0.05) {
        rafId = requestAnimationFrame(tick);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [hasRealProgress, targetProgress]);

  const info = getContextualLoadingInfo(levelIndex);
  const roundedPct = Math.max(0, Math.min(100, Math.round(displayProgress)));
  const fillScale = hasRealProgress ? Math.max(0.012, displayProgress / 100) : 0.35;
  const activeStageText = stageLabel?.trim() || label;

  const content = (
    <>
      {/* Layer 0: Atmospheric chapter biome backdrop with deep cinema vignette */}
      <div aria-hidden="true" className="pointer-events-none absolute inset-0 overflow-hidden bg-[#0a0806]">
        <img
          ref={backdropImgRef}
          src={info.theme.backdropSrc}
          alt=""
          referrerPolicy="no-referrer"
          decoding="async"
          className={`${visible ? 'aaa-biome-drift ' : ''}w-full h-full object-cover object-center opacity-40`}
        />
        <div
          className="absolute inset-0"
          style={{
            background: `radial-gradient(ellipse at 50% 44%, ${info.theme.accentGlow} 0%, rgba(11, 8, 6, 0.78) 54%, rgba(7, 6, 5, 0.97) 100%)`,
          }}
        />
        <div className="absolute inset-0 bg-gradient-to-b from-[#080605]/85 via-transparent to-[#080605]/96" />
      </div>

      {/* Subtle architectural inset border */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-5 sm:inset-8 border border-[#d6a95c]/12"
      />

      {/* Top Spacer for centered balance */}
      <div className="h-6 sm:h-10 shrink-0" aria-hidden="true" />

      {/* Layer 1: Clean, spacious AAA Mission Centerpiece (zero cartoon icons/emoticons) */}
      <div className="relative z-10 w-full max-w-2xl mx-auto flex flex-col items-center justify-center px-6 text-center">
        {/* Clean architectural silhouette of the target fortress */}
        <div className="w-28 sm:w-36 [@media(max-height:540px)]:w-24 opacity-85 drop-shadow-[0_12px_28px_rgba(0,0,0,0.9)]">
          <FortressDioramaSvg
            levelIndex={info.level.id - 1}
            active
            unlocked
            className="w-full h-auto"
          />
        </div>

        {/* Unboxed chapter / stage / material metadata */}
        <div className="mt-4 sm:mt-5 flex flex-wrap items-center justify-center gap-2 text-[11px] sm:text-xs font-semibold uppercase tracking-[0.24em] text-[#cbb68e]">
          <span>Capítulo {info.theme.numeral}</span>
          <span aria-hidden="true" className="text-[#6d5c42]">·</span>
          <span className="font-mono-tac tabular-nums text-[#f6cb6b]">Nivel {info.stageNum}</span>
          <span aria-hidden="true" className="text-[#6d5c42]">·</span>
          <span>{info.level.materialLabel}</span>
        </div>

        {/* Display Level Title */}
        <h2 className="font-display mt-2.5 sm:mt-3 text-2xl sm:text-4xl [@media(max-height:540px)]:text-xl font-black tracking-[0.07em] text-[#fff8e8] [text-shadow:0_3px_20px_rgba(0,0,0,0.95)] text-balance">
          {info.level.name}
        </h2>

        {/* Hairline divider */}
        <div
          aria-hidden="true"
          className="mt-3.5 sm:mt-4 w-24 h-px bg-gradient-to-r from-transparent via-[#d6a95c]/55 to-transparent"
        />

        {/* Quiet architectural subtitle */}
        <p className="mt-3 text-xs sm:text-sm text-[#b9ab94] max-w-lg leading-relaxed [@media(max-height:540px)]:hidden">
          {info.level.subtitle}
        </p>
      </div>

      {/* Layer 2: Sleek Minimal AAA Lower Progress Bar & Tabular Percentage */}
      <div className="relative z-10 w-full max-w-xl mx-auto px-6 sm:px-8 pb-8 sm:pb-12 [@media(max-height:540px)]:pb-5">
        <div className="flex items-baseline justify-between gap-4 mb-2.5">
          <span className="text-[11px] sm:text-xs font-medium tracking-[0.16em] uppercase text-[#cfc2ab] truncate">
            {activeStageText}
          </span>

          {hasRealProgress && (
            <span
              data-testid="screen-loader-percent"
              className="font-mono-tac tabular-nums text-lg sm:text-xl font-bold leading-none text-[#f6cb6b] shrink-0"
            >
              {roundedPct}%
            </span>
          )}
        </div>

        {/* Sleek 6px linear progress bar */}
        <div
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={hasRealProgress ? roundedPct : undefined}
          aria-label={activeStageText}
          className="relative h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]"
        >
          <div
            className="relative h-full w-full origin-left transition-transform duration-150 ease-out"
            style={{
              transform: `scaleX(${fillScale})`,
              background:
                'linear-gradient(90deg, #b26d27 0%, #eab452 72%, #fff0bc 100%)',
              boxShadow: '0 0 14px rgba(246, 203, 107, 0.55)',
            }}
          >
            <div
              aria-hidden="true"
              className={`${visible ? 'aaa-progress-sweep ' : ''}absolute inset-y-0 left-0 w-24 bg-gradient-to-r from-transparent via-white/40 to-transparent`}
            />
          </div>
        </div>
      </div>
    </>
  );

  if (embedded) {
    return (
      <div
        role="status"
        aria-live="polite"
        data-testid="screen-loader"
        data-visible={visible ? 'true' : 'false'}
        className="relative w-full h-full flex flex-col justify-between overflow-hidden select-none"
      >
        {content}
      </div>
    );
  }

  return (
    <div
      role="status"
      aria-live="polite"
      aria-hidden={!visible}
      data-testid="screen-loader"
      data-visible={visible ? 'true' : 'false'}
      className={`fixed inset-0 z-40 flex flex-col justify-between bg-[#0a0806] overflow-hidden select-none transition-opacity ease-out will-change-[opacity] ${
        visible
          ? 'opacity-100 duration-200 pointer-events-auto'
          : 'opacity-0 duration-500 pointer-events-none'
      }`}
    >
      {content}
    </div>
  );
}

export default ScreenLoader;
