import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { SkipForward } from 'lucide-react';
import { getContextualLoadingInfo } from '../game/loadingContext';
import {
  computeAudioExitStep,
  easeInOutSine,
  easeOutCubic,
  evaluateIntroMonitorCue,
  INTRO_TRANSITION_TIMING,
  selectIntroExitMode,
  stepClampedFade,
} from '../game/introTransition';
import { ScreenLoader } from './ScreenLoader';

export interface IntroVideoOverlayProps {
  src: string;
  voiceSrc?: string;
  levelIndex?: number;
  levelReady?: boolean;
  loadProgress?: number;
  loadStageLabel?: string;
  onCurtainOpaque: () => void;
  onVideoExitStart?: () => void;
  onFadeOutStart?: () => void;
  onComplete: () => void;
}

const CURTAIN_FADE_MS = 420;
const VIDEO_REVEAL_FADE_MS = 650;
const VIDEO_DUCKED_VOLUME = 0.28;
const PLAY_START_STALL_TIMEOUT_MS = 10000;
const ENGINE_STABILIZE_FRAMES = 5;
const LEVEL_READY_COMPLETE_HOLD_FRAMES = 18;
const LEVEL_READY_FALLBACK_TIMEOUT_MS = 60000;

function waitFrames(count: number, isCancelled: () => boolean): Promise<void> {
  return new Promise((resolve) => {
    let remaining = Math.max(1, count);
    const step = () => {
      if (isCancelled()) {
        resolve();
        return;
      }
      remaining -= 1;
      if (remaining <= 0) {
        resolve();
      } else {
        requestAnimationFrame(step);
      }
    };
    requestAnimationFrame(step);
  });
}

function animateClamped(
  durationMs: number,
  isCancelled: () => boolean,
  onProgress: (p: number, elapsedMs: number, dtMs: number) => void,
): Promise<void> {
  return new Promise((resolve) => {
    let elapsedMs = 0;
    let lastTime = performance.now();

    const step = (now: number) => {
      if (isCancelled()) {
        resolve();
        return;
      }
      const rawDt = now - lastTime;
      lastTime = now;
      const res = stepClampedFade(elapsedMs, rawDt, durationMs);
      const dtMs = res.elapsedMs - elapsedMs;
      elapsedMs = res.elapsedMs;
      onProgress(res.progress, elapsedMs, dtMs);
      if (res.done) {
        resolve();
      } else {
        requestAnimationFrame(step);
      }
    };

    requestAnimationFrame(step);
  });
}

export function IntroVideoOverlay({
  src,
  voiceSrc,
  levelIndex = 0,
  levelReady = true,
  loadProgress = 0,
  loadStageLabel = 'Preparando escenario...',
  onCurtainOpaque,
  onVideoExitStart,
  onFadeOutStart,
  onComplete,
}: IntroVideoOverlayProps) {
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const videoLayerRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const voiceRef = useRef<HTMLAudioElement | null>(null);
  const loaderLayerRef = useRef<HTMLDivElement | null>(null);
  const [activeSrc] = useState(() => src);
  const [activeVoiceSrc] = useState(() => voiceSrc ?? null);

  const onCurtainOpaqueRef = useRef(onCurtainOpaque);
  const onVideoExitStartRef = useRef(onVideoExitStart);
  const onFadeOutStartRef = useRef(onFadeOutStart);
  const onCompleteRef = useRef(onComplete);
  onCurtainOpaqueRef.current = onCurtainOpaque;
  onVideoExitStartRef.current = onVideoExitStart;
  onFadeOutStartRef.current = onFadeOutStart;
  onCompleteRef.current = onComplete;

  const levelReadyRef = useRef(levelReady);
  levelReadyRef.current = levelReady;

  const [curtainSettled, setCurtainSettled] = useState(false);
  const [videoReady, setVideoReady] = useState(false);
  const [stage, setStage] = useState<'entering' | 'playing' | 'fading-out'>('entering');
  const [loaderMounted, setLoaderMounted] = useState(false);
  const [waitingForLevel, setWaitingForLevel] = useState(false);

  const curtainSettledRef = useRef(false);
  const curtainNotifiedRef = useRef(false);
  const exitPrepareSentRef = useRef(false);
  const earlyRenderWokenRef = useRef(false);
  const loaderMountedRef = useRef(false);
  const fadeOutStartedRef = useRef(false);
  const completedRef = useRef(false);
  const mountedRef = useRef(true);
  const volumeRafRef = useRef<number>(0);
  const revealRafCancelRef = useRef(false);

  // Initialize imperative opacity/visibility ONCE on mount so React re-renders
  // NEVER reset imperative fade styles mid-transition.
  useLayoutEffect(() => {
    if (overlayRef.current) {
      overlayRef.current.style.opacity = '0';
    }
    if (loaderLayerRef.current) {
      loaderLayerRef.current.style.opacity = '0';
      loaderLayerRef.current.style.visibility = 'hidden';
    }
    if (videoLayerRef.current) {
      videoLayerRef.current.style.opacity = '1';
      videoLayerRef.current.style.visibility = 'visible';
    }
    if (videoRef.current) {
      videoRef.current.style.opacity = '0';
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    // Prefetch and decode the contextual loading screen backdrop early so it is ready with zero pop
    const info = getContextualLoadingInfo(levelIndex);
    const preloadImg = new Image();
    preloadImg.src = info.theme.backdropSrc;
    preloadImg.decode?.().catch(() => {});
    return () => {
      mountedRef.current = false;
    };
  }, [levelIndex]);

  const ensureLoaderMounted = useCallback(() => {
    if (loaderMountedRef.current) return;
    loaderMountedRef.current = true;
    setLoaderMounted(true);
  }, []);

  const notifyCurtainOpaque = useCallback(() => {
    if (curtainNotifiedRef.current) return;
    curtainNotifiedRef.current = true;
    onCurtainOpaqueRef.current();
  }, []);

  const rampVideoVolumeIn = useCallback((target: number, durationMs: number) => {
    cancelAnimationFrame(volumeRafRef.current);
    const video = videoRef.current;
    if (!video || video.muted) return;

    const startVol = video.volume;
    const startTime = performance.now();

    const step = (now: number) => {
      if (!mountedRef.current || fadeOutStartedRef.current) return;
      const el = videoRef.current;
      if (!el || el.muted) return;
      const t = Math.min(1, (now - startTime) / Math.max(1, durationMs));
      const eased = t * t * (3 - 2 * t);
      el.volume = Math.max(0, Math.min(1, startVol + (target - startVol) * eased));
      if (t < 1) {
        volumeRafRef.current = requestAnimationFrame(step);
      }
    };
    volumeRafRef.current = requestAnimationFrame(step);
  }, []);

  const beginFadeOut = useCallback(() => {
    if (fadeOutStartedRef.current || !mountedRef.current) return;
    fadeOutStartedRef.current = true;
    revealRafCancelRef.current = true;
    cancelAnimationFrame(volumeRafRef.current);

    notifyCurtainOpaque();

    const exitMode = selectIntroExitMode(levelReadyRef.current);
    const needLoadingCrossfade = exitMode === 'loader-crossfade';

    if (needLoadingCrossfade) {
      if (!exitPrepareSentRef.current) {
        exitPrepareSentRef.current = true;
        onVideoExitStartRef.current?.();
      }
      ensureLoaderMounted();
      setWaitingForLevel(true);
    }
    setStage('fading-out');

    const runExitSequence = async () => {
      const isCancelled = () => !mountedRef.current;
      const vid = videoRef.current;
      const voice = voiceRef.current;
      const overlay = overlayRef.current;
      const videoLayer = videoLayerRef.current;
      const loaderLayer = loaderLayerRef.current;

      if (overlay && (curtainSettledRef.current || needLoadingCrossfade)) {
        overlay.style.opacity = '1';
      }

      const startVideoVol = vid && !vid.muted ? vid.volume : 0;
      const startVoiceVol = voice && !voice.muted ? voice.volume : 0;
      let voiceFadeStarted = false;
      let voiceFadeElapsedMs = 0;

      const applyAudioStep = (elapsedMs: number, progress: number, dtMs: number) => {
        const audioState = computeAudioExitStep({
          videoFadeElapsedMs: elapsedMs,
          videoFadeProgress: progress,
          audioFadeMs: INTRO_TRANSITION_TIMING.audioExitFadeMs,
          voiceCurrentTime: voice ? voice.currentTime : 0,
          voiceHoldSec: INTRO_TRANSITION_TIMING.voiceTailHoldSec,
          voiceFadeStarted,
          voiceFadeElapsedMs,
          voiceFadeMs: INTRO_TRANSITION_TIMING.voiceTailFadeMs,
          dtMs,
          startVideoVol,
          startVoiceVol,
        });
        voiceFadeStarted = audioState.voiceFadeStarted;
        voiceFadeElapsedMs = audioState.voiceFadeElapsedMs;
        if (vid && !vid.muted) {
          vid.volume = audioState.videoVolume;
        }
        if (voice && !voice.muted && !voice.paused && !voice.ended) {
          voice.volume = audioState.voiceVolume;
        }
      };

      if (exitMode === 'direct-crossfade') {
        // Direct cinema cross-dissolve straight into the live 3D arena (zero black dip).
        if (!earlyRenderWokenRef.current) {
          earlyRenderWokenRef.current = true;
          onFadeOutStartRef.current?.();
          await waitFrames(ENGINE_STABILIZE_FRAMES, isCancelled);
          if (isCancelled()) return;
        }

        if (overlay) {
          const parsedOverlayOp = Number.parseFloat(overlay.style.opacity || '1');
          const startOverlayOp = Number.isFinite(parsedOverlayOp)
            ? Math.max(0, Math.min(1, parsedOverlayOp))
            : 1;
          overlay.style.pointerEvents = 'none';
          await animateClamped(
            INTRO_TRANSITION_TIMING.directExitFadeMs,
            isCancelled,
            (p, elapsedMs, dtMs) => {
              if (isCancelled()) return;
              const eased = easeInOutSine(p);
              overlay.style.opacity = String(startOverlayOp * (1 - eased));
              applyAudioStep(elapsedMs, p, dtMs);
            },
          );
          if (isCancelled()) return;
          overlay.style.opacity = '0';
          await waitFrames(2, isCancelled);
        }

        if (isCancelled()) return;
        if (vid) {
          if (!vid.muted) {
            vid.volume = 0;
            vid.muted = true;
          }
          if (!vid.paused) vid.pause();
        }
        if (voice) {
          if (!voice.muted) {
            voice.volume = 0;
            voice.muted = true;
          }
          if (!voice.paused) voice.pause();
        }

        if (!isCancelled() && !completedRef.current) {
          completedRef.current = true;
          setWaitingForLevel(false);
          onCompleteRef.current();
        }
        return;
      }

      // Loader crossfade path (3D level still loading when intro video ends):
      // Stage 1: Energy-preserving cross-dissolve from videoLayer (1 -> 0) onto pre-mounted loaderLayer (opacity 1 underneath)
      if (loaderLayer) {
        loaderLayer.style.visibility = 'visible';
        loaderLayer.style.opacity = '1';
      }

      if (videoLayer && vid) {
        // Wait 1 frame so pre-mounted ScreenLoader paints cleanly behind opaque videoLayer before fade starts
        await waitFrames(1, isCancelled);
        if (isCancelled()) return;

        const parsedLayerOp = Number.parseFloat(videoLayer.style.opacity || '1');
        const safeLayerOp = Number.isFinite(parsedLayerOp)
          ? Math.max(0, Math.min(1, parsedLayerOp))
          : 1;

        if (safeLayerOp > 0.005 || startVideoVol > 0.005 || startVoiceVol > 0.005) {
          await animateClamped(
            INTRO_TRANSITION_TIMING.videoExitFadeMs,
            isCancelled,
            (p, elapsedMs, dtMs) => {
              if (isCancelled()) return;
              const eased = easeInOutSine(p);
              videoLayer.style.opacity = String(safeLayerOp * (1 - eased));
              applyAudioStep(elapsedMs, p, dtMs);
            },
          );
        }

        if (isCancelled()) return;
        videoLayer.style.opacity = '0';
        if (!vid.muted) {
          vid.volume = 0;
          vid.muted = true;
        }
        if (voice && !voice.muted) {
          voice.volume = 0;
          voice.muted = true;
        }

        await waitFrames(2, isCancelled);
        if (isCancelled()) return;

        if (!vid.paused) vid.pause();
        if (voice && !voice.paused) voice.pause();
        videoLayer.style.visibility = 'hidden';
      }

      if (isCancelled()) return;

      // Stage 2: Resume background loading and live 3D rendering behind the opaque ScreenLoader
      onFadeOutStartRef.current?.();

      if (!levelReadyRef.current) {
        const waitStart = performance.now();
        while (!isCancelled() && !levelReadyRef.current) {
          if (performance.now() - waitStart > LEVEL_READY_FALLBACK_TIMEOUT_MS) {
            break;
          }
          await waitFrames(1, isCancelled);
        }
      }

      if (isCancelled()) return;

      // Allow ScreenLoader's progress bar to visually complete to 100% and GameEngine to render live frames
      await waitFrames(LEVEL_READY_COMPLETE_HOLD_FRAMES, isCancelled);
      if (isCancelled()) return;

      // Stage 3: Smoothly dissolve ScreenLoader veil directly into the live 3D arena
      if (overlay) {
        overlay.style.pointerEvents = 'none';
        await animateClamped(INTRO_TRANSITION_TIMING.veilExitFadeMs, isCancelled, (p) => {
          if (isCancelled()) return;
          overlay.style.opacity = String(1 - easeInOutSine(p));
        });
        if (isCancelled()) return;
        overlay.style.opacity = '0';
        await waitFrames(2, isCancelled);
      }

      if (!isCancelled() && !completedRef.current) {
        completedRef.current = true;
        setWaitingForLevel(false);
        onCompleteRef.current();
      }
    };

    void runExitSequence();
  }, [ensureLoaderMounted, notifyCurtainOpaque]);

  // Entry curtain fade-in (0 -> 1 over CURTAIN_FADE_MS)
  useEffect(() => {
    let cancelled = false;
    const isCancelled = () => cancelled || !mountedRef.current || fadeOutStartedRef.current;

    const runEntry = async () => {
      await waitFrames(1, isCancelled);
      const overlay = overlayRef.current;
      if (!overlay || isCancelled()) return;

      await animateClamped(CURTAIN_FADE_MS, isCancelled, (p) => {
        if (isCancelled()) return;
        overlay.style.opacity = String(easeInOutSine(p));
      });
      if (isCancelled()) return;
      overlay.style.opacity = '1';
      curtainSettledRef.current = true;
      await waitFrames(1, isCancelled);
      if (!isCancelled()) {
        setCurtainSettled(true);
      }
    };

    void runEntry();

    const stallGuardTimer = window.setTimeout(() => {
      const video = videoRef.current;
      if (!video || (video.readyState === 0 && video.paused && video.currentTime <= 0.02)) {
        beginFadeOut();
      }
    }, PLAY_START_STALL_TIMEOUT_MS);

    return () => {
      cancelled = true;
      cancelAnimationFrame(volumeRafRef.current);
      window.clearTimeout(stallGuardTimer);
      const video = videoRef.current;
      if (video && !video.paused) {
        video.pause();
      }
      const voice = voiceRef.current;
      if (voice && !voice.paused) {
        voice.pause();
      }
    };
  }, [beginFadeOut]);

  // Buffer readiness & synchronized playback start for video + voiceover
  useEffect(() => {
    const video = videoRef.current;
    const voice = voiceRef.current;
    if (!video) return;

    const isInMemoryBlob = activeSrc.startsWith('blob:');
    const minReadyState = isInMemoryBlob ? 2 : 4;

    let cancelled = false;
    let started = false;
    let fallbackTimer = 0;

    const waitMediaReady = (media: HTMLMediaElement, minState: number) =>
      new Promise<void>((resolve) => {
        if (media.readyState >= minState) {
          resolve();
          return;
        }
        let timer = 0;
        const finish = () => {
          window.clearTimeout(timer);
          media.removeEventListener('canplaythrough', onEvent);
          media.removeEventListener('canplay', onEvent);
          media.removeEventListener('loadeddata', onEvent);
          media.removeEventListener('error', finish);
          resolve();
        };
        const onEvent = () => {
          if (media.readyState >= minState) {
            finish();
          }
        };
        media.addEventListener('canplaythrough', onEvent);
        media.addEventListener('canplay', onEvent);
        media.addEventListener('loadeddata', onEvent);
        media.addEventListener('error', finish);
        timer = window.setTimeout(finish, 2500);
        fallbackTimer = timer;
      });

    const startPlayback = async () => {
      await Promise.all([
        waitMediaReady(video, minReadyState),
        voice
          ? waitMediaReady(voice, activeVoiceSrc?.startsWith('blob:') ? 2 : 4)
          : Promise.resolve(),
      ]);
      if (cancelled || started) return;
      started = true;
      try {
        video.muted = false;
        video.volume = 0;
        video.currentTime = 0;
        if (voice) {
          voice.muted = false;
          voice.volume = 1;
          voice.currentTime = 0;
        }
        await video.play();
        if (voice && !cancelled) {
          void voice.play().catch(() => {});
        }
        if (!cancelled) {
          setVideoReady(true);
          const targetBgVolume = voice ? VIDEO_DUCKED_VOLUME : 1;
          rampVideoVolumeIn(targetBgVolume, 520);
        }
      } catch {
        if (cancelled) return;
        try {
          video.muted = true;
          if (voice) {
            voice.muted = true;
          }
          await video.play();
          if (!cancelled) {
            setVideoReady(true);
          }
        } catch {
          if (!cancelled) {
            beginFadeOut();
          }
        }
      }
    };

    void startPlayback();
    return () => {
      cancelled = true;
      window.clearTimeout(fallbackTimer);
    };
  }, [activeSrc, activeVoiceSrc, beginFadeOut, rampVideoVolumeIn]);

  // Smooth video reveal (0 -> 1) once curtain is opaque and video is playing,
  // then mount PlayModeView behind the curtain and pre-mount ScreenLoader quietly.
  useEffect(() => {
    if (!curtainSettled || !videoReady || fadeOutStartedRef.current) return;
    let cancelled = false;
    revealRafCancelRef.current = false;
    setStage('playing');

    const isCancelled = () => cancelled || revealRafCancelRef.current || fadeOutStartedRef.current;

    const runReveal = async () => {
      const vid = videoRef.current;
      if (!vid || isCancelled()) return;

      await animateClamped(VIDEO_REVEAL_FADE_MS, isCancelled, (p) => {
        if (isCancelled()) return;
        vid.style.opacity = String(easeOutCubic(p));
      });
      if (isCancelled()) return;
      vid.style.opacity = '1';
      await waitFrames(2, isCancelled);
      if (!isCancelled()) {
        notifyCurtainOpaque();
        ensureLoaderMounted();
      }
    };

    void runReveal();

    return () => {
      cancelled = true;
    };
  }, [curtainSettled, ensureLoaderMounted, notifyCurtainOpaque, videoReady]);

  // 60fps monitor: keep voiceover synchronized with video, prepare exit ahead of EOF
  // (pausing background load if still loading, or waking 3D render behind video if ready),
  // and trigger smooth cross-dissolve before EOF.
  useEffect(() => {
    if (!videoReady || stage === 'fading-out') return;
    let rafId = 0;
    const monitor = () => {
      const v = videoRef.current;
      const voice = voiceRef.current;
      if (
        v &&
        voice &&
        !v.paused &&
        !voice.paused &&
        !voice.ended &&
        v.currentTime < 14.0 &&
        Math.abs(voice.currentTime - v.currentTime) > 0.14
      ) {
        voice.currentTime = v.currentTime;
      }

      if (v && !fadeOutStartedRef.current && Number.isFinite(v.duration) && v.duration > 2.2) {
        const cue = evaluateIntroMonitorCue({
          currentTime: v.currentTime,
          duration: v.duration,
          levelReady: levelReadyRef.current,
          exitPrepareSent: exitPrepareSentRef.current,
          earlyRenderWoken: earlyRenderWokenRef.current,
          fadeOutStarted: fadeOutStartedRef.current,
        });

        if (cue.shouldPauseLoadEarly) {
          exitPrepareSentRef.current = true;
          ensureLoaderMounted();
          onVideoExitStartRef.current?.();
        }
        if (cue.shouldWakeRenderEarly) {
          earlyRenderWokenRef.current = true;
          onFadeOutStartRef.current?.();
        }
        if (cue.shouldTriggerExit) {
          beginFadeOut();
          return;
        }
      }
      if (!fadeOutStartedRef.current) {
        rafId = requestAnimationFrame(monitor);
      }
    };
    rafId = requestAnimationFrame(monitor);
    return () => cancelAnimationFrame(rafId);
  }, [beginFadeOut, ensureLoaderMounted, stage, videoReady]);

  useEffect(() => {
    if (!curtainSettled || stage === 'fading-out') return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Escape') {
        e.preventDefault();
        beginFadeOut();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [beginFadeOut, curtainSettled, stage]);

  return (
    <div
      ref={overlayRef}
      data-testid="intro-video-overlay"
      data-stage={stage}
      data-waiting={waitingForLevel ? 'true' : 'false'}
      aria-label="Cinemática de introducción"
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#0c0806] overflow-hidden select-none pointer-events-auto will-change-[opacity]"
    >
      {/* Pre-mounted loader container whose opacity/visibility are strictly imperative (zero React style resets) */}
      <div
        ref={loaderLayerRef}
        data-testid="intro-loader-layer"
        className="pointer-events-none absolute inset-0 z-10 will-change-[opacity]"
      >
        {loaderMounted && (
          <ScreenLoader
            embedded
            visible={waitingForLevel}
            levelIndex={levelIndex}
            progress={loadProgress}
            stageLabel={loadStageLabel}
          />
        )}
      </div>

      {activeVoiceSrc && (
        <audio
          ref={voiceRef}
          src={activeVoiceSrc}
          preload="auto"
          data-testid="intro-voiceover-audio"
        />
      )}

      <div
        ref={videoLayerRef}
        data-testid="intro-video-layer"
        className="relative z-20 w-full h-full flex items-center justify-center bg-[#0c0806] will-change-[opacity]"
      >
        <video
          ref={videoRef}
          src={activeSrc}
          playsInline
          preload="auto"
          onPlaying={() => {
            setVideoReady(true);
            const v = voiceRef.current;
            if (v && v.paused && !fadeOutStartedRef.current && !v.ended && videoRef.current) {
              if (videoRef.current.currentTime < (v.duration || 14.4)) {
                v.currentTime = videoRef.current.currentTime;
                void v.play().catch(() => {});
              }
            }
          }}
          onWaiting={() => {
            const v = voiceRef.current;
            if (v && !v.paused) {
              v.pause();
            }
          }}
          onEnded={() => beginFadeOut()}
          onError={() => beginFadeOut()}
          className="w-full h-full object-contain will-change-[opacity]"
        />

        <button
          type="button"
          data-testid="skip-intro-button"
          aria-label="Saltar vídeo introductorio"
          disabled={!curtainSettled || stage === 'fading-out'}
          onClick={() => beginFadeOut()}
          className={`aaa-chamfer-sm absolute bottom-4 right-4 sm:bottom-6 sm:right-6 z-30 flex items-center gap-1.5 px-3 py-1.5 bg-[#0c0806]/50 hover:bg-[#1a110c]/80 border border-[#f5c870]/25 hover:border-[#f5c870]/65 text-[11px] sm:text-xs font-semibold uppercase tracking-[0.16em] text-[#e6dfd2]/85 hover:text-[#fff6e3] shadow-[0_4px_14px_rgba(0,0,0,0.45)] transition-all duration-300 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#ffd978] ${
            curtainSettled && stage !== 'fading-out'
              ? 'opacity-65 hover:opacity-100 pointer-events-auto'
              : 'opacity-0 pointer-events-none'
          }`}
        >
          <span>Saltar</span>
          <SkipForward className="w-3.5 h-3.5" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}

export default IntroVideoOverlay;
