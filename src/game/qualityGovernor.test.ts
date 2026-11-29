import test from 'node:test';
import assert from 'node:assert/strict';
import {
  detectGpuTierProfile,
  evaluateQualityGovernorStep,
  getQualityTierSettings,
} from './qualityGovernor';

test('detectGpuTierProfile identifies desktop, integrated/mobile, iPadOS, and software GL accurately', () => {
  const desktop = detectGpuTierProfile({
    rendererString: 'ANGLE (NVIDIA, NVIDIA GeForce RTX 3070 Direct3D11)',
    userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
    maxTouchPoints: 0,
    platform: 'Win32',
    viewportMinDim: 900,
    devicePixelRatio: 2,
    maxSamples: 4,
    isSoftwareGl: false,
  });
  assert.equal(desktop.isMobileGpu, false);
  assert.equal(desktop.initialTier, 0);
  assert.equal(desktop.maxDpr, 2.0);

  const intelIntegrated = detectGpuTierProfile({
    rendererString: 'ANGLE (Intel, Intel(R) UHD Graphics 630)',
    userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
    maxTouchPoints: 0,
    platform: 'Win32',
    viewportMinDim: 900,
    devicePixelRatio: 1.5,
    maxSamples: 4,
    isSoftwareGl: false,
  });
  assert.equal(intelIntegrated.isIntegratedOrMidGpu, true);
  assert.equal(intelIntegrated.initialTier, 1);

  const ipadSafari = detectGpuTierProfile({
    rendererString: 'Apple GPU',
    userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
    maxTouchPoints: 5,
    platform: 'MacIntel',
    viewportMinDim: 1024,
    devicePixelRatio: 2,
    maxSamples: 4,
    isSoftwareGl: false,
  });
  assert.equal(ipadSafari.isMobileGpu, true);
  assert.equal(ipadSafari.initialTier, 1);
  assert.equal(ipadSafari.maxDpr, 2.0);

  const sw = detectGpuTierProfile({
    rendererString: 'Google SwiftShader',
    userAgent: 'Mozilla/5.0',
    maxTouchPoints: 0,
    platform: 'Linux x86_64',
    viewportMinDim: 900,
    devicePixelRatio: 1,
    maxSamples: 0,
    isSoftwareGl: true,
  });
  assert.equal(sw.initialTier, 3);
  assert.equal(sw.maxDpr, 1);
});

test('getQualityTierSettings sheds heavy passes progressively without breaking DPR bounds', () => {
  const t0 = getQualityTierSettings(0, false, 2.0, 1.15, 4);
  const t1 = getQualityTierSettings(1, false, 2.0, 1.15, 4);
  const t2 = getQualityTierSettings(2, false, 2.0, 1.15, 4);
  const t3 = getQualityTierSettings(3, false, 2.0, 1.15, 4);

  assert.equal(t0.useDepthPrepass, true);
  assert.equal(t0.useContactAo, true);
  assert.equal(t0.msaaSamples, 4);

  assert.equal(t1.useDepthPrepass, false);
  assert.equal(t1.useContactAo, false);
  assert.equal(t1.useComposer, true);

  assert.equal(t2.msaaSamples, 0);
  assert.equal(t2.useComposer, true);

  assert.equal(t3.useComposer, false);
  assert.ok(t3.targetDpr >= 1.15 && t3.targetDpr <= 2.0);
});

test('evaluateQualityGovernorStep downgrades promptly on slow frames and respects upgrade hysteresis', () => {
  const severe = evaluateQualityGovernorStep({
    currentTier: 0,
    currentDpr: 1.5,
    avgFrameMs: 34.0,
    nowMs: 2000,
    lastAdjustMs: 1000,
    isMobileGpu: false,
    maxDpr: 1.5,
    minDpr: 1.0,
  });
  assert.equal(severe.changed, true);
  assert.equal(severe.nextTier, 2);
  assert.equal(severe.reason, 'severe-downgrade');

  const stepDown = evaluateQualityGovernorStep({
    currentTier: 1,
    currentDpr: 1.35,
    avgFrameMs: 21.0,
    nowMs: 3000,
    lastAdjustMs: 2000,
    isMobileGpu: false,
    maxDpr: 1.5,
    minDpr: 1.0,
  });
  assert.equal(stepDown.changed, true);
  assert.equal(stepDown.nextTier, 2);

  // Should NOT upgrade prematurely before 3200ms cooldown
  const prematureUp = evaluateQualityGovernorStep({
    currentTier: 2,
    currentDpr: 1.1,
    avgFrameMs: 9.5,
    nowMs: 4000,
    lastAdjustMs: 2500,
    isMobileGpu: false,
    maxDpr: 1.5,
    minDpr: 1.0,
  });
  assert.equal(prematureUp.changed, false);

  // Upgrades DPR smoothly once cooldown expires with strong 60+ FPS headroom
  const validUp = evaluateQualityGovernorStep({
    currentTier: 2,
    currentDpr: 1.1,
    avgFrameMs: 10.2,
    nowMs: 6500,
    lastAdjustMs: 2500,
    isMobileGpu: false,
    maxDpr: 1.5,
    minDpr: 1.0,
  });
  assert.equal(validUp.changed, true);
  assert.equal(validUp.nextDpr, 1.2);
  assert.equal(validUp.reason, 'upgrade-dpr');
});
