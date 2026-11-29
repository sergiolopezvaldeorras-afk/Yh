import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import {
  applyCameraAngleOffset,
  CAM_PITCH_MAX,
  CAM_PITCH_MIN,
  CAM_YAW_MAX,
  CAM_YAW_MIN,
  clampCameraAngles,
  computeAimCameraPose,
  computeSubtleFollowCameraPose,
  isBoxInSceneEnvelope,
  isPointInSceneEnvelope,
} from './cameraEnvelope';
import { LEVEL_METADATA, SLINGSHOT_ORIGIN } from './levelMetadata';
import { groundHeightAt } from './terrainMath';

test('clampCameraAngles restricts yaw and pitch to safe tight bounds', () => {
  const over = clampCameraAngles(2.5, 1.4);
  assert.equal(over.yaw, CAM_YAW_MAX);
  assert.equal(over.pitch, CAM_PITCH_MAX);

  const under = clampCameraAngles(-2.5, -1.4);
  assert.equal(under.yaw, CAM_YAW_MIN);
  assert.equal(under.pitch, CAM_PITCH_MIN);

  const mid = clampCameraAngles(0.08, -0.03);
  assert.equal(mid.yaw, 0.08);
  assert.equal(mid.pitch, -0.03);
});

test('applyCameraAngleOffset tilts forward direction cleanly and stays safely above terrain', () => {
  const basePos = new THREE.Vector3();
  const baseLook = new THREE.Vector3();
  const tiltedPos = new THREE.Vector3();
  const tiltedLook = new THREE.Vector3();

  for (const aspect of [0.46, 1.0, 1.78]) {
    computeAimCameraPose(aspect, 0, 0, 0, basePos, baseLook);
    const baseFwd = baseLook.clone().sub(basePos).normalize();

    // Positive yaw turns left (more toward -Z)
    applyCameraAngleOffset(basePos, baseLook, CAM_YAW_MAX, 0, tiltedPos, tiltedLook);
    const leftFwd = tiltedLook.clone().sub(tiltedPos).normalize();
    assert.ok(leftFwd.z < baseFwd.z, `Positive yaw should turn look toward -Z (aspect=${aspect})`);
    assert.ok(
      tiltedPos.y >= groundHeightAt(tiltedPos.x, tiltedPos.z) + 2.0,
      'Tilted camera must stay cleanly above terrain',
    );

    // Positive pitch looks up (+Y), negative pitch looks down (-Y)
    applyCameraAngleOffset(basePos, baseLook, 0, CAM_PITCH_MAX, tiltedPos, tiltedLook);
    const upFwd = tiltedLook.clone().sub(tiltedPos).normalize();
    assert.ok(upFwd.y > baseFwd.y, 'Positive pitch should look upward');

    applyCameraAngleOffset(basePos, baseLook, 0, CAM_PITCH_MIN, tiltedPos, tiltedLook);
    const downFwd = tiltedLook.clone().sub(tiltedPos).normalize();
    assert.ok(downFwd.y < baseFwd.y, 'Negative pitch should look downward');
    assert.ok(
      tiltedPos.y >= groundHeightAt(tiltedPos.x, tiltedPos.z) + 2.0,
      'Down-tilted camera must never clip ground',
    );
  }
});

test('computeSubtleFollowCameraPose glides forward gently without swinging behind fortress', () => {
  const aimPos = new THREE.Vector3();
  const aimLook = new THREE.Vector3();
  const followPos = new THREE.Vector3();
  const followLook = new THREE.Vector3();

  computeAimCameraPose(1.78, 0, 0, 0, aimPos, aimLook);
  computeSubtleFollowCameraPose(
    1.78,
    { x: 14, y: 9, z: 2.5 },
    { x: 15, y: 4, z: 0 },
    followPos,
    followLook,
  );

  assert.ok(followPos.x > aimPos.x && followPos.x < -17, `Follow pos.x (${followPos.x}) must advance subtly`);
  assert.ok(followLook.x > aimLook.x && followLook.x < 10, `Follow look.x (${followLook.x}) must track forward subtly`);
  assert.ok(followPos.y >= aimPos.y, 'Follow pos.y should gently rise with high arc');
});

test('SceneEnvelope includes slingshot + all 18 fortresses and strictly excludes behind-camera geometry', () => {
  assert.equal(
    isPointInSceneEnvelope(SLINGSHOT_ORIGIN.x, SLINGSHOT_ORIGIN.z, 1.0, false, 4.0),
    true,
    'Slingshot origin must be inside scene envelope',
  );

  for (const lvl of LEVEL_METADATA) {
    assert.equal(
      isPointInSceneEnvelope(lvl.fortressCenter.x, lvl.fortressCenter.z, 4.0, false, 8.0),
      true,
      `Level ${lvl.id} fortress center must be inside scene envelope`,
    );
  }

  // Visible northern/eastern framing foothills must be included
  assert.equal(isPointInSceneEnvelope(-13.5, -17.6, 2.0, true, 9.0), true, 'North-left vista sakura must be included');
  assert.equal(isPointInSceneEnvelope(9.8, -18.2, 2.0, true, 9.0), true, 'North-right fortress backdrop must be included');

  // Everything strictly behind the camera (+Z / far -X) must be excluded even with shadow margin
  const behindCameraPoints: Array<[number, number, string]> = [
    [-38, 25, 'directly behind desktop camera'],
    [-25, 27.5, 'south behind camera'],
    [-12, 36, 'far south behind camera'],
    [-55, 18, 'west-south rear behind camera'],
    [-65, -20, 'far west rear behind camera'],
  ];
  for (const [bx, bz, label] of behindCameraPoints) {
    assert.equal(
      isPointInSceneEnvelope(bx, bz, 1.5, true, 12.0),
      false,
      `Behind-camera point (${bx}, ${bz}) [${label}] must be excluded`,
    );
    assert.equal(
      isBoxInSceneEnvelope(bx - 2, -2, bz - 2, bx + 2, 12, bz + 2, 0),
      false,
      `Behind-camera box at (${bx}, ${bz}) [${label}] must be excluded`,
    );
  }
});
