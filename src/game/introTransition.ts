export type IntroExitMode = 'direct-crossfade' | 'loader-crossfade';

export interface IntroTransitionTiming {
  exitPrepareLeadSec: number;
  exitTriggerLeadSec: number;
  maxAnimFrameMs: number;
  videoExitFadeMs: number;
  directExitFadeMs: number;
  veilExitFadeMs: number;
  audioExitFadeMs: number;
  voiceTailHoldSec: number;
  voiceTailFadeMs: number;
}

export const INTRO_TRANSITION_TIMING: IntroTransitionTiming = {
  exitPrepareLeadSec: 3.2,
  exitTriggerLeadSec: 1.25,
  maxAnimFrameMs: 50,
  videoExitFadeMs: 900,
  directExitFadeMs: 1000,
  veilExitFadeMs: 850,
  audioExitFadeMs: 820,
  voiceTailHoldSec: 14.16,
  voiceTailFadeMs: 340,
};

export function easeInOutSine(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return 0.5 - 0.5 * Math.cos(Math.PI * c);
}

export function easeOutCubic(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  const inv = 1 - c;
  return 1 - inv * inv * inv;
}

export function selectIntroExitMode(levelReady: boolean): IntroExitMode {
  return levelReady ? 'direct-crossfade' : 'loader-crossfade';
}

/**
 * Advances a transition timer using clamped per-frame delta time so a single
 * main-thread stall never teleports opacity from 0 to 1 in one frame (hard cut).
 */
export function stepClampedFade(
  prevElapsedMs: number,
  rawDtMs: number,
  durationMs: number,
  maxFrameMs = INTRO_TRANSITION_TIMING.maxAnimFrameMs,
): { elapsedMs: number; progress: number; done: boolean } {
  const safeDt = Number.isFinite(rawDtMs) ? Math.min(Math.max(rawDtMs, 0), maxFrameMs) : 0;
  const elapsedMs = Math.max(0, prevElapsedMs) + safeDt;
  const safeDuration = Math.max(1, durationMs);
  const progress = Math.min(1, elapsedMs / safeDuration);
  return {
    elapsedMs,
    progress,
    done: progress >= 1,
  };
}

export interface IntroMonitorCueParams {
  currentTime: number;
  duration: number;
  levelReady: boolean;
  exitPrepareSent: boolean;
  earlyRenderWoken: boolean;
  fadeOutStarted: boolean;
  timing?: IntroTransitionTiming;
}

export interface IntroMonitorCueResult {
  shouldPauseLoadEarly: boolean;
  shouldWakeRenderEarly: boolean;
  shouldTriggerExit: boolean;
}

export function evaluateIntroMonitorCue({
  currentTime,
  duration,
  levelReady,
  exitPrepareSent,
  earlyRenderWoken,
  fadeOutStarted,
  timing = INTRO_TRANSITION_TIMING,
}: IntroMonitorCueParams): IntroMonitorCueResult {
  if (
    fadeOutStarted ||
    !Number.isFinite(duration) ||
    !Number.isFinite(currentTime) ||
    duration <= timing.exitTriggerLeadSec + 0.5
  ) {
    return {
      shouldPauseLoadEarly: false,
      shouldWakeRenderEarly: false,
      shouldTriggerExit: false,
    };
  }

  const remaining = Math.max(0, duration - currentTime);
  const inPrepareWindow = remaining <= timing.exitPrepareLeadSec;
  const inTriggerWindow = remaining <= timing.exitTriggerLeadSec;

  return {
    shouldPauseLoadEarly: !levelReady && !exitPrepareSent && inPrepareWindow,
    shouldWakeRenderEarly: levelReady && !earlyRenderWoken && remaining <= 2.35,
    shouldTriggerExit: inTriggerWindow,
  };
}

export interface AudioExitStepParams {
  videoFadeElapsedMs: number;
  videoFadeProgress: number;
  audioFadeMs: number;
  voiceCurrentTime: number;
  voiceHoldSec: number;
  voiceFadeStarted: boolean;
  voiceFadeElapsedMs: number;
  voiceFadeMs: number;
  dtMs: number;
  startVideoVol: number;
  startVoiceVol: number;
}

export interface AudioExitStepResult {
  videoVolume: number;
  voiceVolume: number;
  voiceFadeStarted: boolean;
  voiceFadeElapsedMs: number;
}

export function computeAudioExitStep(params: AudioExitStepParams): AudioExitStepResult {
  const ap = Math.min(
    1,
    Math.max(
      params.videoFadeElapsedMs / Math.max(1, params.audioFadeMs),
      params.videoFadeProgress,
    ),
  );
  const videoCurve = (1 - ap) * (1 - ap);
  const videoVolume = Math.max(0, Math.min(1, params.startVideoVol * videoCurve));

  let voiceFadeStarted = params.voiceFadeStarted;
  let voiceFadeElapsedMs = params.voiceFadeElapsedMs;
  if (
    !voiceFadeStarted &&
    (params.voiceCurrentTime >= params.voiceHoldSec || params.videoFadeElapsedMs >= 220)
  ) {
    voiceFadeStarted = true;
  }

  let voiceVolume = params.startVoiceVol;
  if (voiceFadeStarted) {
    voiceFadeElapsedMs += Math.max(0, params.dtMs);
    const vp = Math.min(1, voiceFadeElapsedMs / Math.max(1, params.voiceFadeMs));
    const voiceCurve = (1 - vp) * (1 - vp);
    voiceVolume = Math.max(0, Math.min(1, params.startVoiceVol * voiceCurve));
  }

  return {
    videoVolume,
    voiceVolume,
    voiceFadeStarted,
    voiceFadeElapsedMs,
  };
}
