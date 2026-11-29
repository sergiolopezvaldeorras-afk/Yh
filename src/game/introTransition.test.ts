import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeAudioExitStep,
  easeInOutSine,
  evaluateIntroMonitorCue,
  INTRO_TRANSITION_TIMING,
  selectIntroExitMode,
  stepClampedFade,
} from './introTransition';

test('selectIntroExitMode uses direct crossfade when 3D level is ready and loader crossfade otherwise', () => {
  assert.equal(selectIntroExitMode(true), 'direct-crossfade');
  assert.equal(selectIntroExitMode(false), 'loader-crossfade');
});

test('stepClampedFade prevents single-frame stalls from jumping straight to 100%', () => {
  // Simulate a 2000ms main-thread stall on the very first frame of a 900ms fade
  const firstFrame = stepClampedFade(0, 2000, 900, 50);
  assert.equal(firstFrame.elapsedMs, 50);
  assert.ok(firstFrame.progress < 0.08, `Expected smooth initial step, got ${firstFrame.progress}`);
  assert.equal(firstFrame.done, false);

  // Subsequent 16ms frames advance smoothly until completion
  let elapsed = firstFrame.elapsedMs;
  let steps = 1;
  let done = false;
  while (!done && steps < 200) {
    const res = stepClampedFade(elapsed, 16, 900, 50);
    elapsed = res.elapsedMs;
    done = res.done;
    steps += 1;
  }
  assert.equal(done, true);
  assert.ok(steps >= 50, `Expected smooth multi-frame progression, finished in ${steps} steps`);
});

test('evaluateIntroMonitorCue pauses load early when level not ready, wakes render early when ready', () => {
  const dur = 15.139;

  // Before prepare window (11.0s, rem = 4.139s)
  assert.deepEqual(
    evaluateIntroMonitorCue({
      currentTime: 11.0,
      duration: dur,
      levelReady: false,
      exitPrepareSent: false,
      earlyRenderWoken: false,
      fadeOutStarted: false,
    }),
    {
      shouldPauseLoadEarly: false,
      shouldWakeRenderEarly: false,
      shouldTriggerExit: false,
    },
  );

  // Inside prepare window with level not ready (12.2s, rem = 2.939s <= 3.2s)
  assert.deepEqual(
    evaluateIntroMonitorCue({
      currentTime: 12.2,
      duration: dur,
      levelReady: false,
      exitPrepareSent: false,
      earlyRenderWoken: false,
      fadeOutStarted: false,
    }),
    {
      shouldPauseLoadEarly: true,
      shouldWakeRenderEarly: false,
      shouldTriggerExit: false,
    },
  );

  // Inside early wake window with level ready (13.0s, rem = 2.139s <= 2.35s)
  assert.deepEqual(
    evaluateIntroMonitorCue({
      currentTime: 13.0,
      duration: dur,
      levelReady: true,
      exitPrepareSent: true,
      earlyRenderWoken: false,
      fadeOutStarted: false,
    }),
    {
      shouldPauseLoadEarly: false,
      shouldWakeRenderEarly: true,
      shouldTriggerExit: false,
    },
  );

  // Inside trigger window (13.95s, rem = 1.189s <= 1.25s)
  assert.deepEqual(
    evaluateIntroMonitorCue({
      currentTime: 13.95,
      duration: dur,
      levelReady: true,
      exitPrepareSent: true,
      earlyRenderWoken: true,
      fadeOutStarted: false,
    }),
    {
      shouldPauseLoadEarly: false,
      shouldWakeRenderEarly: false,
      shouldTriggerExit: true,
    },
  );
});

test('computeAudioExitStep holds voiceover until tail threshold and fades smoothly', () => {
  const early = computeAudioExitStep({
    videoFadeElapsedMs: 100,
    videoFadeProgress: 0.11,
    audioFadeMs: INTRO_TRANSITION_TIMING.audioExitFadeMs,
    voiceCurrentTime: 13.95,
    voiceHoldSec: INTRO_TRANSITION_TIMING.voiceTailHoldSec,
    voiceFadeStarted: false,
    voiceFadeElapsedMs: 0,
    voiceFadeMs: INTRO_TRANSITION_TIMING.voiceTailFadeMs,
    dtMs: 16,
    startVideoVol: 0.28,
    startVoiceVol: 1.0,
  });
  assert.equal(early.voiceFadeStarted, false);
  assert.equal(early.voiceVolume, 1.0);
  assert.ok(early.videoVolume < 0.28 && early.videoVolume > 0.15);

  const tail = computeAudioExitStep({
    videoFadeElapsedMs: 300,
    videoFadeProgress: 0.33,
    audioFadeMs: INTRO_TRANSITION_TIMING.audioExitFadeMs,
    voiceCurrentTime: 14.2,
    voiceHoldSec: INTRO_TRANSITION_TIMING.voiceTailHoldSec,
    voiceFadeStarted: false,
    voiceFadeElapsedMs: 0,
    voiceFadeMs: INTRO_TRANSITION_TIMING.voiceTailFadeMs,
    dtMs: 50,
    startVideoVol: 0.28,
    startVoiceVol: 1.0,
  });
  assert.equal(tail.voiceFadeStarted, true);
  assert.equal(tail.voiceFadeElapsedMs, 50);
  assert.ok(tail.voiceVolume < 1.0 && tail.voiceVolume > 0.5);
});

test('easeInOutSine bounds cleanly at 0 and 1', () => {
  assert.equal(easeInOutSine(-0.5), 0);
  assert.equal(easeInOutSine(0), 0);
  assert.ok(Math.abs(easeInOutSine(0.5) - 0.5) < 1e-6);
  assert.equal(easeInOutSine(1), 1);
  assert.equal(easeInOutSine(1.5), 1);
});
