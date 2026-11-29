export type QualityTier = 0 | 1 | 2 | 3;

export interface QualityTierSettings {
  tier: QualityTier;
  useComposer: boolean;
  useDepthPrepass: boolean;
  useContactAo: boolean;
  msaaSamples: number;
  shadowEveryNthFrame: number;
  targetDpr: number;
  edgeAaStrength: number;
}

export interface GpuCapabilityInput {
  rendererString: string;
  userAgent: string;
  maxTouchPoints: number;
  platform: string;
  viewportMinDim: number;
  devicePixelRatio: number;
  maxSamples: number;
  isSoftwareGl: boolean;
}

export interface GpuDetectionResult {
  isMobileGpu: boolean;
  isIntegratedOrMidGpu: boolean;
  initialTier: QualityTier;
  maxDpr: number;
  minDpr: number;
}

const INTEGRATED_OR_MOBILE_GPU_RE =
  /Intel\(R\)\s*(UHD|HD|Iris|Graphics|Arc)|AMD\s*Radeon\(TM\)\s*Graphics|Mali-G[3567]|Adreno\s*\(TM\)\s*[34567]|PowerVR|Vivante|Apple\s*(GPU|M\d)/i;
const MOBILE_UA_RE = /Android|iPhone|iPad|iPod|Mobile/i;

export function detectGpuTierProfile(input: GpuCapabilityInput): GpuDetectionResult {
  if (input.isSoftwareGl) {
    return {
      isMobileGpu: false,
      isIntegratedOrMidGpu: false,
      initialTier: 3,
      maxDpr: 1,
      minDpr: 1,
    };
  }

  const isIpadDesktopUa =
    input.maxTouchPoints > 1 &&
    (/MacIntel/i.test(input.platform) || /Macintosh/i.test(input.userAgent));

  const isMobileGpu =
    MOBILE_UA_RE.test(input.userAgent) ||
    isIpadDesktopUa ||
    (input.maxTouchPoints > 1 && input.viewportMinDim <= 920);

  const isIntegratedOrMidGpu =
    isMobileGpu || INTEGRATED_OR_MOBILE_GPU_RE.test(input.rendererString);

  const maxDpr = Math.min(
    Math.max(1, input.devicePixelRatio || 1),
    isMobileGpu ? 2.25 : isIntegratedOrMidGpu ? 1.85 : 2.0,
  );
  const minDpr = Math.min(maxDpr, isMobileGpu ? 1.35 : 1.15);

  // Mobile/integrated GPUs start at Tier 1 (skips duplicate full-scene depth pre-pass + 7-tap AO)
  // so the very first frames feel snappy without waiting for slow-frame hysteresis.
  const initialTier: QualityTier = isMobileGpu ? 1 : isIntegratedOrMidGpu ? 1 : 0;

  return {
    isMobileGpu,
    isIntegratedOrMidGpu,
    initialTier,
    maxDpr,
    minDpr,
  };
}

export function getQualityTierSettings(
  tier: QualityTier,
  isMobileGpu: boolean,
  maxDpr: number,
  minDpr: number,
  maxHardwareSamples: number,
): QualityTierSettings {
  const clampDpr = (d: number) => Number(Math.max(minDpr, Math.min(maxDpr, d)).toFixed(2));
  const safeMaxSamples = Math.max(0, maxHardwareSamples);
  const desktopSamples = Math.min(4, safeMaxSamples);
  // On tile-based mobile GPUs (Adreno/Mali/Apple), rendering directly to the native MSAA
  // backbuffer avoids costly offscreen HalfFloatType DRAM tile resolves and keeps hardware MSAA +
  // alphaToCoverage foliage razor-sharp at full high-DPI resolution.
  const allowComposer = !isMobileGpu;

  switch (tier) {
    case 0:
      return {
        tier: 0,
        useComposer: allowComposer,
        useDepthPrepass: allowComposer,
        useContactAo: allowComposer,
        msaaSamples: isMobileGpu ? 0 : desktopSamples,
        shadowEveryNthFrame: 1,
        targetDpr: clampDpr(isMobileGpu ? 2.1 : 2.0),
        edgeAaStrength: 0.0,
      };
    case 1:
      return {
        tier: 1,
        useComposer: allowComposer,
        useDepthPrepass: false,
        useContactAo: false,
        msaaSamples: isMobileGpu ? 0 : desktopSamples,
        shadowEveryNthFrame: isMobileGpu ? 1 : 2,
        targetDpr: clampDpr(isMobileGpu ? 2.0 : 1.85),
        edgeAaStrength: 0.0,
      };
    case 2:
      return {
        tier: 2,
        useComposer: allowComposer,
        useDepthPrepass: false,
        useContactAo: false,
        msaaSamples: 0,
        shadowEveryNthFrame: 2,
        targetDpr: clampDpr(isMobileGpu ? 1.65 : 1.6),
        edgeAaStrength: 0.0,
      };
    case 3:
    default:
      return {
        tier: 3,
        useComposer: false,
        useDepthPrepass: false,
        useContactAo: false,
        msaaSamples: 0,
        shadowEveryNthFrame: 3,
        targetDpr: clampDpr(isMobileGpu ? 1.4 : 1.35),
        edgeAaStrength: 0.0,
      };
  }
}

export interface GovernorStepInput {
  currentTier: QualityTier;
  currentDpr: number;
  avgFrameMs: number;
  nowMs: number;
  lastAdjustMs: number;
  isMobileGpu: boolean;
  maxDpr: number;
  minDpr: number;
}

export interface GovernorStepResult {
  changed: boolean;
  nextTier: QualityTier;
  nextDpr: number;
  reason: 'none' | 'severe-downgrade' | 'downgrade-tier' | 'downgrade-dpr' | 'upgrade-dpr' | 'upgrade-tier';
}

/**
 * Evaluates rolling average frame time with hysteresis so sluggish GPUs rapidly shed
 * heavy post-processing / duplicate pre-passes while keeping 60 FPS lock without oscillation.
 */
export function evaluateQualityGovernorStep(input: GovernorStepInput): GovernorStepResult {
  const {
    currentTier,
    currentDpr,
    avgFrameMs,
    nowMs,
    lastAdjustMs,
    isMobileGpu,
    maxDpr,
    minDpr,
  } = input;

  // Severe hitch (< 35 FPS): jump two tiers or drop directly to single-pass Tier 3
  if (avgFrameMs > 28.5 && nowMs - lastAdjustMs >= 450) {
    if (currentTier < 3) {
      const nextTier = Math.min(3, currentTier + 2) as QualityTier;
      const nextDpr = Math.max(minDpr, Number(Math.min(currentDpr, isMobileGpu ? 1.45 : 1.35).toFixed(2)));
      return {
        changed: true,
        nextTier,
        nextDpr,
        reason: 'severe-downgrade',
      };
    }
  }

  // Below 55 FPS (> 18.2ms): shed expensive pipeline tier first, then trim DPR cleanly
  if (avgFrameMs > 18.2 && nowMs - lastAdjustMs >= 600) {
    if (currentTier < 3) {
      const nextTier = (currentTier + 1) as QualityTier;
      const tierCapDpr = nextTier >= 3 ? (isMobileGpu ? 1.4 : 1.25) : isMobileGpu ? 1.65 : 1.55;
      const nextDpr = Math.max(minDpr, Number(Math.min(currentDpr, tierCapDpr).toFixed(2)));
      return {
        changed: true,
        nextTier,
        nextDpr,
        reason: 'downgrade-tier',
      };
    }
    if (currentDpr > minDpr + 0.01) {
      const nextDpr = Math.max(minDpr, Number((currentDpr - 0.1).toFixed(2)));
      return {
        changed: true,
        nextTier: currentTier,
        nextDpr,
        reason: 'downgrade-dpr',
      };
    }
  }

  // Generous 60+ FPS headroom (< 12.2ms): slowly restore crispness with strong cooldown
  if (avgFrameMs < 12.2 && nowMs - lastAdjustMs >= 3200) {
    if (currentDpr < maxDpr - 0.02) {
      const nextDpr = Math.min(maxDpr, Number((currentDpr + 0.1).toFixed(2)));
      return {
        changed: true,
        nextTier: currentTier,
        nextDpr,
        reason: 'upgrade-dpr',
      };
    }
    if (currentTier > 0) {
      const nextTier = (currentTier - 1) as QualityTier;
      return {
        changed: true,
        nextTier,
        nextDpr: currentDpr,
        reason: 'upgrade-tier',
      };
    }
  }

  return {
    changed: false,
    nextTier: currentTier,
    nextDpr: currentDpr,
    reason: 'none',
  };
}
