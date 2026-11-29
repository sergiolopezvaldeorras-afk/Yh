import * as THREE from 'three';
import { SLINGSHOT_ORIGIN } from './levelMetadata';
import { groundHeightAt } from './terrainMath';

export const CAM_YAW_MIN = -0.19; // ~ -10.9 deg
export const CAM_YAW_MAX = 0.19;  // ~ +10.9 deg
export const CAM_PITCH_MIN = -0.085; // ~ -4.9 deg (look slightly down)
export const CAM_PITCH_MAX = 0.15;   // ~ +8.6 deg (look slightly up)

const PIVOT_PARALLAX_DIST = 6.5;
const WORLD_UP = new THREE.Vector3(0, 1, 0);

const _fwd = new THREE.Vector3();
const _right = new THREE.Vector3();
const _pivot = new THREE.Vector3();
const _fromPivot = new THREE.Vector3();
const _rotQuat = new THREE.Quaternion();
const _pitchQuat = new THREE.Quaternion();

export function clampCameraAngles(yaw: number, pitch: number): { yaw: number; pitch: number } {
  return {
    yaw: THREE.MathUtils.clamp(yaw, CAM_YAW_MIN, CAM_YAW_MAX),
    pitch: THREE.MathUtils.clamp(pitch, CAM_PITCH_MIN, CAM_PITCH_MAX),
  };
}

export function computeCameraFov(aspect: number): number {
  const safeAspect = Math.max(0.35, aspect || 1.6);
  if (safeAspect < 1.15) {
    return Math.min(64, 46 + (1.15 - safeAspect) * 26.0);
  }
  const wideT = THREE.MathUtils.clamp((safeAspect - 1.35) / 0.65, 0, 1);
  return 46 - wideT * 4.5;
}

/**
 * Primary slingshot aiming camera pose (desktop + portrait/ultrawide mobile aspect-compensated).
 */
export function computeAimCameraPose(
  aspect: number,
  pullRatio: number,
  pullY: number,
  pullZ: number,
  posOut: THREE.Vector3,
  lookOut: THREE.Vector3,
): void {
  const safeAspect = Math.max(0.35, aspect || 1.6);
  const portraitT = safeAspect < 1.0 ? THREE.MathUtils.clamp((1.0 - safeAspect) / 0.54, 0, 1) : 0;
  const wideT = THREE.MathUtils.clamp((safeAspect - 1.35) / 0.65, 0, 1);
  posOut.set(
    SLINGSHOT_ORIGIN.x - 11.2 - portraitT * 6.9 + wideT * 0.9 - pullRatio * 1.1,
    6.2 + portraitT * 0.65 - wideT * 0.2 + pullRatio * 0.45,
    14.5 - portraitT * 2.1 - wideT * 0.5 + pullZ * 0.4,
  );
  lookOut.set(
    -0.8 + portraitT * 1.95 + wideT * 0.55,
    3.1 + portraitT * 0.1 - pullY * 0.35,
    -pullZ * 1.4,
  );
}

/**
 * Subtle forward-gliding flight follow pose: smoothly advances ~25-30% toward the
 * impact zone without swinging behind the valley or breaking the forward camera envelope.
 */
export function computeSubtleFollowCameraPose(
  aspect: number,
  birdPos: { x: number; y: number; z: number },
  fortressCenter: { x: number; y: number; z: number },
  posOut: THREE.Vector3,
  lookOut: THREE.Vector3,
): void {
  computeAimCameraPose(aspect, 0, 0, 0, posOut, lookOut);
  const safeAspect = Math.max(0.35, aspect || 1.6);
  const portraitT = safeAspect < 1.0 ? THREE.MathUtils.clamp((1.0 - safeAspect) / 0.54, 0, 1) : 0;
  const spanX = Math.max(12, fortressCenter.x + 2 - SLINGSHOT_ORIGIN.x);
  const forwardT = THREE.MathUtils.clamp((birdPos.x - SLINGSHOT_ORIGIN.x) / spanX, 0, 1);
  const heightGain = THREE.MathUtils.clamp(birdPos.y - 4.0, 0, 11.0);
  const lateralZ = THREE.MathUtils.clamp(birdPos.z, -6.5, 6.5);

  posOut.x += forwardT * (5.6 - portraitT * 0.8);
  posOut.y += heightGain * 0.15 + forwardT * 0.35;
  posOut.z += -forwardT * (1.2 - portraitT * 0.4) + lateralZ * 0.16;

  lookOut.x += forwardT * 7.8;
  lookOut.y += THREE.MathUtils.clamp(birdPos.y - 3.5, -0.5, 10.0) * 0.19;
  lookOut.z += lateralZ * 0.26;
}

/**
 * Applies persistent clamped yaw & pitch offsets around a gentle forward pivot,
 * keeping camera height safely above terrain and preserving forward valley framing.
 */
export function applyCameraAngleOffset(
  basePos: THREE.Vector3,
  baseLook: THREE.Vector3,
  yawOffset: number,
  pitchOffset: number,
  posOut: THREE.Vector3,
  lookOut: THREE.Vector3,
): void {
  const clampedYaw = THREE.MathUtils.clamp(yawOffset, CAM_YAW_MIN, CAM_YAW_MAX);
  const clampedPitch = THREE.MathUtils.clamp(pitchOffset, CAM_PITCH_MIN, CAM_PITCH_MAX);

  if (Math.abs(clampedYaw) < 1e-5 && Math.abs(clampedPitch) < 1e-5) {
    posOut.copy(basePos);
    lookOut.copy(baseLook);
    return;
  }

  _fwd.subVectors(baseLook, basePos);
  const lookDist = Math.max(1.0, _fwd.length());
  _fwd.multiplyScalar(1 / lookDist);

  _pivot.copy(basePos).addScaledVector(_fwd, PIVOT_PARALLAX_DIST);
  _fromPivot.subVectors(basePos, _pivot);

  _rotQuat.setFromAxisAngle(WORLD_UP, clampedYaw);
  _fwd.applyQuaternion(_rotQuat).normalize();
  _fromPivot.applyQuaternion(_rotQuat);

  _right.crossVectors(_fwd, WORLD_UP);
  if (_right.lengthSq() > 1e-6) {
    _right.normalize();
  } else {
    _right.set(0, 0, 1);
  }

  _pitchQuat.setFromAxisAngle(_right, clampedPitch);
  _fwd.applyQuaternion(_pitchQuat).normalize();
  _fromPivot.applyQuaternion(_pitchQuat);

  posOut.copy(_pivot).add(_fromPivot);
  const minSafeY = Math.max(4.4, groundHeightAt(posOut.x, posOut.z) + 2.2);
  if (posOut.y < minSafeY) {
    posOut.y = minSafeY;
  }

  lookOut.copy(posOut).addScaledVector(_fwd, lookDist);
}

// ============================================================================
// UNION CAMERA FRUSTUM ENVELOPE (FOR ZERO-WASTE WORLD & FLORA PRUNING)
// ============================================================================

const _boxTmp = new THREE.Box3();
const _shadowBoxTmp = new THREE.Box3();

let cachedFrustums: THREE.Frustum[] | null = null;

function buildSceneEnvelopeFrustums(): THREE.Frustum[] {
  if (cachedFrustums) return cachedFrustums;

  const frustums: THREE.Frustum[] = [];
  const cam = new THREE.PerspectiveCamera(46, 1.6, 0.25, 360);
  const projView = new THREE.Matrix4();
  const basePos = new THREE.Vector3();
  const baseLook = new THREE.Vector3();
  const pos = new THREE.Vector3();
  const look = new THREE.Vector3();

  // Order most common/widest views first for fast early-out on visible AABBs
  const aspects = [2.35, 1.78, 1.35, 1.0, 0.72, 0.56, 0.45];
  const angleCorners: Array<[number, number]> = [
    [0, 0],
    [CAM_YAW_MIN, CAM_PITCH_MIN],
    [CAM_YAW_MIN, CAM_PITCH_MAX],
    [CAM_YAW_MAX, CAM_PITCH_MIN],
    [CAM_YAW_MAX, CAM_PITCH_MAX],
  ];

  const poseConfigs: Array<
    | { kind: 'aim'; pullRatio: number; pullY: number; pullZ: number }
    | { kind: 'follow'; bx: number; by: number; bz: number }
  > = [
    { kind: 'aim', pullRatio: 0, pullY: 0, pullZ: 0 },
    { kind: 'aim', pullRatio: 1, pullY: 1.2, pullZ: 1.6 },
    { kind: 'aim', pullRatio: 1, pullY: -2.3, pullZ: -1.6 },
    { kind: 'follow', bx: 15.2, by: 10.5, bz: -5.5 },
    { kind: 'follow', bx: 15.2, by: 10.5, bz: 5.5 },
    { kind: 'follow', bx: 2.0, by: 12.0, bz: 0 },
  ];

  const fc = { x: 15.2, y: 4.3, z: 0 };

  for (const aspect of aspects) {
    cam.aspect = aspect;
    cam.fov = computeCameraFov(aspect);
    cam.updateProjectionMatrix();

    for (const p of poseConfigs) {
      if (p.kind === 'aim') {
        computeAimCameraPose(aspect, p.pullRatio, p.pullY, p.pullZ, basePos, baseLook);
      } else {
        computeSubtleFollowCameraPose(aspect, { x: p.bx, y: p.by, z: p.bz }, fc, basePos, baseLook);
      }

      for (const [yaw, pitch] of angleCorners) {
        applyCameraAngleOffset(basePos, baseLook, yaw, pitch, pos, look);
        cam.position.copy(pos);
        cam.lookAt(look);
        cam.updateMatrixWorld(true);
        projView.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
        const f = new THREE.Frustum();
        f.setFromProjectionMatrix(projView);
        frustums.push(f);
      }
    }
  }

  cachedFrustums = frustums;
  return frustums;
}

function intersectsAnyFrustum(box: THREE.Box3): boolean {
  const frustums = buildSceneEnvelopeFrustums();
  for (let i = 0; i < frustums.length; i++) {
    if (frustums[i].intersectsBox(box)) return true;
  }
  return false;
}

/**
 * Returns true if the world-space AABB overlaps the union of all allowed camera
 * frustums (desktop + portrait + subtle follow + full allowed yaw/pitch tilt + pad).
 */
export function isBoxInSceneEnvelope(
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
  pad = 0,
): boolean {
  _boxTmp.min.set(minX - pad, minY - pad, minZ - pad);
  _boxTmp.max.set(maxX + pad, maxY + pad, maxZ + pad);
  return intersectsAnyFrustum(_boxTmp);
}

/**
 * Returns true if an upright object column at `(x, z)` is visible inside the camera
 * envelope—or (when `includeShadowMargin` is true) casts a shadow into the visible
 * valley under any of the campaign sun presets.
 */
export function isPointInSceneEnvelope(
  x: number,
  z: number,
  radius = 1.0,
  includeShadowMargin = false,
  objectHeight = 10.0,
): boolean {
  const baseY = groundHeightAt(x, z);
  _boxTmp.min.set(x - radius, baseY - 1.5, z - radius);
  _boxTmp.max.set(x + radius, baseY + objectHeight, z + radius);
  if (intersectsAnyFrustum(_boxTmp)) return true;

  if (!includeShadowMargin) return false;

  // Reject anything strictly behind the camera corridor before checking shadow cast
  if (x < -28.5 && z > 10.0) return false;
  if (z > 24.5 && x < 2.0) return false;

  // Sun in LEVEL_ATMOSPHERES sits in +X with Z in [-0.82, +0.73], casting shadows toward -X and +/- Z.
  // Check whether the object's shadow-swept footprint lands inside the visible camera envelope.
  const shadowReachX = Math.min(26, objectHeight * 2.1);
  const shadowReachZ = Math.min(22, objectHeight * 1.8);
  _shadowBoxTmp.min.set(x - radius - shadowReachX, Math.max(-2, baseY - 10), z - radius - shadowReachZ);
  _shadowBoxTmp.max.set(x + radius, baseY + 2.5, z + radius + shadowReachZ);
  return intersectsAnyFrustum(_shadowBoxTmp);
}
