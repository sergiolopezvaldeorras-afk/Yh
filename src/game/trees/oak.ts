import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { fbm3D, SeededRNG } from './rng';
import type { TreeTextureSuite } from './oakTextures';
import {
  applyTreeAerialFog,
  createDefaultTreeEnvUniforms,
  TREE_AERIAL_FOG_FRAGMENT_GLSL,
  type TreeEnvUniforms,
} from './shaderUtils';

export interface BranchNode {
  order: 0 | 1 | 2 | 3 | 4;
  curve: THREE.CatmullRomCurve3;
  baseRadius: number;
  tipRadius: number;
  tubularSegments: number;
  radialSegments: number;
  parentAo: number;
  fluteStrength: number;
  fluteLobes: number;
}

export interface FoliageInstanceData {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  scale: THREE.Vector3;
  color: THREE.Color;
  radialNorm: number;
  heightNorm: number;
  phase: number;
  translucency: number;
}

export interface TreeBlueprint {
  trunkGeometry: THREE.BufferGeometry;
  boughsGeometry: THREE.BufferGeometry;
  twigsGeometry: THREE.BufferGeometry;
  mossGeometry: THREE.BufferGeometry;
  fungiGeometry: THREE.BufferGeometry;
  foliageInstances: FoliageInstanceData[];
  bounds: {
    height: number;
    crownRadius: number;
    crownCenterY: number;
  };
}

export interface TreeMaterials {
  barkMaterial: THREE.MeshStandardMaterial;
  twigMaterial: THREE.MeshStandardMaterial;
  foliageMaterial: THREE.MeshStandardMaterial;
  outerFoliageMaterial: THREE.MeshStandardMaterial;
  mossMaterial: THREE.MeshPhysicalMaterial;
  fungiMaterial: THREE.MeshPhysicalMaterial;
  updateTime: (elapsedSeconds: number) => void;
  dispose: () => void;
}

interface SweptOptions {
  curve: THREE.CatmullRomCurve3;
  baseRadius: number;
  tipRadius: number;
  tubularSegments: number;
  radialSegments: number;
  fluteLobes?: number;
  fluteStrength?: number;
  rootFlare?: number;
  collarBoost?: number;
  uvScaleU?: number;
  uvScaleV?: number;
  baseAo?: number;
  tipAo?: number;
  twistRate?: number;
  barkDisplacement?: number;
  mossStrength?: number;
  sculptedTrunk?: boolean;
  capBase?: boolean;
  seed?: number;
}

const _up = new THREE.Vector3(0, 1, 0);
const _tangent = new THREE.Vector3();
const _prevTangent = new THREE.Vector3();
const _normal = new THREE.Vector3();
const _binormal = new THREE.Vector3();
const _rotAxis = new THREE.Vector3();
const _rotQuat = new THREE.Quaternion();
const _pos = new THREE.Vector3();
const _radialDir = new THREE.Vector3();

/**
 * Builds a high-craft organic swept branch/trunk geometry using parallel-transport
 * (Bishop) frames to avoid Frenet twisting artifacts, with buttress fluting,
 * branch-collar flare, 3D bark relief, vertex AO, and moss growth attributes.
 */
export function buildSweptBranchGeometry(opts: SweptOptions): THREE.BufferGeometry {
  const {
    curve,
    baseRadius,
    tipRadius,
    tubularSegments,
    radialSegments,
    fluteLobes = 0,
    fluteStrength = 0,
    rootFlare = 0,
    collarBoost = 0.18,
    uvScaleU = 1.0,
    uvScaleV = 0.85,
    baseAo = 0.72,
    tipAo = 0.96,
    twistRate = 0.35,
    barkDisplacement = 0.035,
    mossStrength = 1.0,
    sculptedTrunk = false,
    capBase = false,
    seed = 77,
  } = opts;

  const arcLen = Math.max(curve.getLength(), 0.05);
  const ringCount = tubularSegments + 1 + (capBase ? 1 : 0);
  const vertsPerRing = radialSegments + 1;
  const vertCount = ringCount * vertsPerRing;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const colors = new Float32Array(vertCount * 3);
  const aMoss = new Float32Array(vertCount);

  curve.getTangentAt(0, _prevTangent).normalize();
  if (Math.abs(_prevTangent.y) < 0.95) {
    _normal.crossVectors(_prevTangent, _up).normalize();
  } else {
    _normal.set(1, 0, 0);
  }
  _binormal.crossVectors(_prevTangent, _normal).normalize();

  for (let ringIdx = 0; ringIdx < ringCount; ringIdx++) {
    const isCapRing = capBase && ringIdx === 0;
    const i = capBase ? Math.max(0, ringIdx - 1) : ringIdx;
    const t = i / tubularSegments;
    curve.getPointAt(t, _pos);
    curve.getTangentAt(t, _tangent).normalize();

    if (i > 0 && (!capBase || ringIdx > 1)) {
      _rotAxis.crossVectors(_prevTangent, _tangent);
      const axisLen = _rotAxis.length();
      if (axisLen > 1e-6) {
        _rotAxis.divideScalar(axisLen);
        const angle = Math.acos(THREE.MathUtils.clamp(_prevTangent.dot(_tangent), -1, 1));
        _rotQuat.setFromAxisAngle(_rotAxis, angle);
        _normal.applyQuaternion(_rotQuat).normalize();
        _binormal.crossVectors(_tangent, _normal).normalize();
      }
      _prevTangent.copy(_tangent);
    }

    const taper = Math.pow(1 - t, 0.78);
    let ringRadius = tipRadius + (baseRadius - tipRadius) * taper;
    if (rootFlare > 0) {
      ringRadius += baseRadius * rootFlare * Math.exp(-t * 5.8);
    }
    if (collarBoost > 0 && t < 0.14) {
      const collarT = 1 - t / 0.14;
      ringRadius *= 1 + collarBoost * collarT * collarT;
    }

    const knotWave = 1 + 0.042 * Math.sin(t * Math.PI * 5.0 + seed * 0.7);
    ringRadius *= knotWave;

    const ringV = isCapRing ? -0.05 : (t * arcLen * uvScaleV) / Math.max(baseRadius * 2.2, 0.35);

    for (let j = 0; j <= radialSegments; j++) {
      const uFrac = j / radialSegments;
      const theta = uFrac * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      _radialDir
        .set(0, 0, 0)
        .addScaledVector(_normal, cosT)
        .addScaledVector(_binormal, sinT)
        .normalize();

      let r = ringRadius;
      let creviceFactor = 0;
      if (fluteLobes > 0 && fluteStrength > 0) {
        const fluteFade = Math.exp(-t * 4.2);
        const twistedAngle = theta + t * twistRate + seed * 0.3;
        const lobePhase =
          Math.cos(fluteLobes * twistedAngle) * 0.65 +
          Math.cos((fluteLobes - 2) * twistedAngle + 1.1) * 0.35;
        const positiveLobe = Math.max(0, lobePhase);
        const ridge = Math.pow(positiveLobe, 1.45);
        const groove = Math.max(0, -lobePhase);
        r *= 1 + fluteStrength * fluteFade * (ridge * 0.85 - groove * 0.28);
        creviceFactor = groove * fluteFade;
      }

      const worldX = _pos.x + _radialDir.x * r;
      const worldY = _pos.y + _radialDir.y * r;
      const worldZ = _pos.z + _radialDir.z * r;
      const relief =
        (fbm3D(worldX * 2.2, worldY * 1.4, worldZ * 2.2, 3, seed) - 0.5) * 2.0;

      if (sculptedTrunk && !isCapRing) {
        const ridgeHarmonic =
          fbm3D(worldX * 6.5, worldY * 1.35, worldZ * 6.5, 3, seed + 51) - 0.48;
        const fineFurrow = Math.abs(Math.sin(theta * 11 + t * 5.0 + ridgeHarmonic * 5.2));
        const barkPlateRelief = (Math.pow(fineFurrow, 0.72) - 0.55) * 0.055;
        const b1 = Math.exp(-Math.pow((t - 0.24) * 14, 2) - Math.pow(Math.sin((theta - 0.9) * 0.5) * 4.2, 2)) * 0.14;
        const b2 = Math.exp(-Math.pow((t - 0.41) * 16, 2) - Math.pow(Math.sin((theta - 3.6) * 0.5) * 4.5, 2)) * 0.11;
        const b3 = Math.exp(-Math.pow((t - 0.15) * 12, 2) - Math.pow(Math.sin((theta - 5.1) * 0.5) * 3.8, 2)) * 0.12;
        r *= 1 + barkDisplacement * relief + barkPlateRelief + b1 + b2 + b3;
        creviceFactor = Math.max(creviceFactor, (1.0 - fineFurrow) * 0.62);
      } else {
        r *= 1 + barkDisplacement * relief;
      }

      if (isCapRing) {
        r = 0.002;
      }

      const vx = _pos.x + _radialDir.x * r;
      const vy = _pos.y + _radialDir.y * r;
      const vz = _pos.z + _radialDir.z * r;

      const idx = ringIdx * vertsPerRing + j;
      positions[idx * 3] = vx;
      positions[idx * 3 + 1] = vy;
      positions[idx * 3 + 2] = vz;

      uvs[idx * 2] = uFrac * uvScaleU * Math.max(1, Math.round(baseRadius * 3.5));
      uvs[idx * 2 + 1] = ringV;

      const upwardBias = THREE.MathUtils.clamp(_radialDir.y * 0.5 + 0.5, 0, 1);
      const lengthAo = THREE.MathUtils.lerp(baseAo, tipAo, Math.pow(t, 0.7));
      const rootGroundAo = vy < 0.75 ? THREE.MathUtils.lerp(0.54, 1.0, THREE.MathUtils.clamp(vy / 0.75, 0, 1)) : 1.0;
      const fluteAo = 1.0 - creviceFactor * 0.42;
      const underBoughAo = THREE.MathUtils.lerp(0.76, 1.04, upwardBias);
      const ao = isCapRing
        ? 0.25
        : THREE.MathUtils.clamp(lengthAo * rootGroundAo * fluteAo * underBoughAo, 0.26, 1.05);

      colors[idx * 3] = ao * (0.94 + upwardBias * 0.06);
      colors[idx * 3 + 1] = ao * (0.95 + upwardBias * 0.04);
      colors[idx * 3 + 2] = ao * (0.92 + (1 - upwardBias) * 0.05);

      const heightWeight =
        vy < 1.1
          ? 0.95
          : vy < 4.5
            ? THREE.MathUtils.lerp(0.75, 0.35, (vy - 1.1) / 3.4)
            : 0.2;
      const mossNoise = fbm3D(vx * 2.3 + 5, vy * 2.3, vz * 2.3 - 3, 3, seed + 303);
      const upWeight = THREE.MathUtils.smoothstep(_radialDir.y, -0.05, 0.65);
      const creviceWeight = creviceFactor * 0.65;
      const rawMoss = (upWeight * 0.68 + creviceWeight + 0.12) * heightWeight * mossStrength;
      aMoss[idx] = THREE.MathUtils.clamp(rawMoss + (mossNoise - 0.5) * 0.68, 0, 1);
    }
  }

  const segRows = ringCount - 1;
  const indexCount = segRows * radialSegments * 6;
  const indices = vertCount > 65535 ? new Uint32Array(indexCount) : new Uint16Array(indexCount);
  let ptr = 0;
  for (let i = 0; i < segRows; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = i * vertsPerRing + j;
      const b = (i + 1) * vertsPerRing + j;
      const c = (i + 1) * vertsPerRing + (j + 1);
      const d = i * vertsPerRing + (j + 1);

      indices[ptr++] = a;
      indices[ptr++] = d;
      indices[ptr++] = b;

      indices[ptr++] = d;
      indices[ptr++] = c;
      indices[ptr++] = b;
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('uv2', new THREE.BufferAttribute(uvs.slice(), 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setAttribute('aMoss', new THREE.BufferAttribute(aMoss, 1));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeVertexNormals();
  geo.computeTangents();
  return geo;
}

/**
 * Normalizes geometries before merge so every geometry shares identical attributes & non-indexed parity.
 */
export function safeMerge(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  if (geos.length === 0) {
    return new THREE.BufferGeometry();
  }
  const normalized = geos.map((g) => {
    const clone = g.clone();
    if (!clone.getAttribute('uv2') && clone.getAttribute('uv')) {
      clone.setAttribute('uv2', clone.getAttribute('uv').clone());
    }
    if (!clone.index) {
      const count = clone.getAttribute('position').count;
      const idx = count > 65535 ? new Uint32Array(count) : new Uint16Array(count);
      for (let i = 0; i < count; i++) idx[i] = i;
      clone.setIndex(new THREE.BufferAttribute(idx, 1));
    }
    return clone;
  });
  const merged = mergeGeometries(normalized, false);
  for (const g of geos) g.dispose();
  for (const g of normalized) g.dispose();
  merged.computeBoundingSphere();
  merged.computeBoundingBox();
  return merged;
}

function buildMossCushions(rng: SeededRNG, rootAnchors: THREE.Vector3[]): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < rootAnchors.length; i++) {
    const anchor = rootAnchors[i];
    const geo = new THREE.IcosahedronGeometry(rng.range(0.08, 0.16), 1);
    const pos = geo.attributes.position;
    const colors = new Float32Array(pos.count * 3);
    const v = new THREE.Vector3();

    for (let k = 0; k < pos.count; k++) {
      v.fromBufferAttribute(pos, k);
      if (v.y < 0) v.y *= 0.2;
      else v.y *= 0.35;
      const n = fbm3D(v.x * 9 + i * 3.1, v.y * 9, v.z * 9 + i * 1.7, 3, 911 + i);
      v.multiplyScalar(0.75 + n * 0.52);
      pos.setXYZ(k, v.x, v.y, v.z);

      const shade = THREE.MathUtils.clamp(0.42 + (v.y + 0.1) * 1.2 + n * 0.25, 0.28, 0.85);
      colors[k * 3] = shade * 0.82;
      colors[k * 3 + 1] = shade;
      colors[k * 3 + 2] = shade * 0.76;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();
    geo.rotateY(rng.range(0, Math.PI * 2));
    geo.scale(rng.range(0.9, 1.3), rng.range(0.5, 0.75), rng.range(0.9, 1.3));
    geo.translate(anchor.x, anchor.y, anchor.z);
    parts.push(geo);
  }
  return safeMerge(parts);
}

function buildBracketFungi(rng: SeededRNG, trunkCurve: THREE.CatmullRomCurve3): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const clusterHeights = [0.2, 0.29, 0.42];
  const clusterAngles = [0.65, 2.55, 4.35];

  for (let c = 0; c < clusterHeights.length; c++) {
    const t = clusterHeights[c];
    const center = trunkCurve.getPointAt(t);
    const angle = clusterAngles[c] + rng.range(-0.2, 0.2);
    const baseR = 0.74 * Math.pow(1 - t, 0.78) + 0.74 * 0.62 * Math.exp(-t * 8.2);
    const shelves = rng.int(3, 5);

    for (let s = 0; s < shelves; s++) {
      const shelfRadius = rng.range(0.055, 0.115);
      const thickness = shelfRadius * rng.range(0.18, 0.24);
      const fan = new THREE.CylinderGeometry(
        shelfRadius,
        shelfRadius * 0.7,
        thickness,
        8,
        1,
        false,
        -Math.PI * 0.42,
        Math.PI * 0.84,
      );

      const pos = fan.attributes.position;
      const colors = new Float32Array(pos.count * 3);
      for (let k = 0; k < pos.count; k++) {
        const px = pos.getX(k);
        let py = pos.getY(k);
        const pz = pos.getZ(k);
        const radial = Math.sqrt(px * px + pz * pz) / Math.max(shelfRadius, 0.001);
        const ripple = Math.sin(Math.atan2(pz, px) * 7 + s) * 0.008 * radial;
        py += ripple - radial * radial * 0.016;
        pos.setY(k, py);

        const cVal = THREE.MathUtils.lerp(0.5, 0.88, radial);
        colors[k * 3] = cVal;
        colors[k * 3 + 1] = cVal * 0.94;
        colors[k * 3 + 2] = cVal * 0.86;
      }
      fan.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      fan.computeVertexNormals();

      const subAngle = angle + rng.range(-0.28, 0.28);
      const dy = rng.range(-0.1, 0.12);
      const rad = baseR * 0.88;
      fan.rotateY(-subAngle + Math.PI * 0.5);
      fan.translate(
        center.x + Math.cos(subAngle) * rad,
        center.y + dy,
        center.z + Math.sin(subAngle) * rad,
      );
      parts.push(fan);
    }
  }
  return safeMerge(parts);
}

/**
 * Generates the complete Old-Growth Forest Broadleaf Oak blueprint.
 * Pure deterministic code — zero external assets.
 */
export function generateTreeBlueprint(seed = 2026): TreeBlueprint {
  const rng = new SeededRNG(seed);

  const trunkPoints = [
    new THREE.Vector3(0, 0.0, 0),
    new THREE.Vector3(0.05, 0.82, -0.03),
    new THREE.Vector3(0.14, 1.95, -0.06),
    new THREE.Vector3(0.04, 3.18, 0.08),
    new THREE.Vector3(-0.08, 4.35, 0.12),
    new THREE.Vector3(-0.02, 5.45, 0.04),
  ];
  const trunkCurve = new THREE.CatmullRomCurve3(trunkPoints);

  const trunkGeometry = buildSweptBranchGeometry({
    curve: trunkCurve,
    baseRadius: 0.76,
    tipRadius: 0.34,
    tubularSegments: 28,
    radialSegments: 14,
    fluteLobes: 8,
    fluteStrength: 0.28,
    rootFlare: 0.34,
    collarBoost: 0,
    uvScaleU: 1.65,
    uvScaleV: 1.4,
    baseAo: 0.56,
    tipAo: 0.88,
    twistRate: 0.62,
    barkDisplacement: 0.068,
    mossStrength: 1.15,
    sculptedTrunk: true,
    capBase: true,
    seed: 101,
  });

  const mossAnchors: THREE.Vector3[] = [];
  const boughGeos: THREE.BufferGeometry[] = [];
  const twigGeos: THREE.BufferGeometry[] = [];
  const leafAnchors: {
    pos: THREE.Vector3;
    dir: THREE.Vector3;
    order: 2 | 3 | 4;
    weight: number;
  }[] = [];

  interface PrimarySpec {
    tStart: number;
    azimuth: number;
    elevation: number;
    length: number;
    baseR: number;
    sag: number;
  }

  const primarySpecs: PrimarySpec[] = [
    { tStart: 0.58, azimuth: 0.2, elevation: 0.26, length: 4.55, baseR: 0.29, sag: 0.45 },
    { tStart: 0.64, azimuth: 2.35, elevation: 0.32, length: 4.4, baseR: 0.28, sag: 0.4 },
    { tStart: 0.68, azimuth: 4.3, elevation: 0.28, length: 4.5, baseR: 0.28, sag: 0.42 },
    { tStart: 0.78, azimuth: 1.25, elevation: 0.56, length: 4.6, baseR: 0.27, sag: 0.28 },
    { tStart: 0.82, azimuth: 3.35, elevation: 0.52, length: 4.5, baseR: 0.26, sag: 0.3 },
    { tStart: 0.86, azimuth: 5.35, elevation: 0.58, length: 4.4, baseR: 0.25, sag: 0.26 },
    { tStart: 0.94, azimuth: 0.75, elevation: 0.95, length: 4.15, baseR: 0.24, sag: 0.12 },
    { tStart: 0.98, azimuth: 3.85, elevation: 1.05, length: 4.1, baseR: 0.23, sag: 0.1 },
  ];

  primarySpecs.forEach((spec, pIdx) => {
    const startPt = trunkCurve.getPointAt(spec.tStart);
    const cosAz = Math.cos(spec.azimuth);
    const sinAz = Math.sin(spec.azimuth);
    const cosEl = Math.cos(spec.elevation);
    const sinEl = Math.sin(spec.elevation);
    const dir = new THREE.Vector3(cosAz * cosEl, sinEl, sinAz * cosEl).normalize();
    const side = new THREE.Vector3(-sinAz, 0, cosAz).normalize();
    const sway1 = rng.range(-0.55, 0.55);
    const sway2 = rng.range(-0.65, 0.65);

    const p0 = startPt.clone().addScaledVector(dir, -0.18);
    const p1 = startPt
      .clone()
      .addScaledVector(dir, spec.length * 0.32)
      .addScaledVector(side, sway1 * 0.5)
      .add(new THREE.Vector3(0, 0.18, 0));
    const p2 = startPt
      .clone()
      .addScaledVector(dir, spec.length * 0.66)
      .addScaledVector(side, sway2)
      .add(new THREE.Vector3(0, -spec.sag, 0));
    const p3 = startPt
      .clone()
      .addScaledVector(dir, spec.length)
      .addScaledVector(side, sway2 * 0.75)
      .add(new THREE.Vector3(0, -spec.sag * 0.3 + 0.42, 0));

    const pCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    mossAnchors.push(p1.clone().add(new THREE.Vector3(0, spec.baseR * 0.68, 0)));

    boughGeos.push(
      buildSweptBranchGeometry({
        curve: pCurve,
        baseRadius: spec.baseR,
        tipRadius: spec.baseR * 0.26,
        tubularSegments: 10,
        radialSegments: 7,
        collarBoost: 0.24,
        baseAo: 0.66,
        tipAo: 0.9,
        barkDisplacement: 0.045,
        mossStrength: 0.85,
        seed: 400 + pIdx * 23,
      }),
    );

    const secCount = 5;
    for (let sIdx = 0; sIdx < secCount; sIdx++) {
      const tJoin = THREE.MathUtils.lerp(0.28, 0.92, sIdx / (secCount - 1));
      const joinPt = pCurve.getPointAt(tJoin);
      const pTan = pCurve.getTangentAt(tJoin).normalize();

      const forkYaw = (sIdx % 2 === 0 ? 1 : -1) * rng.range(0.45, 0.95) + rng.range(-0.18, 0.18);
      const forkPitch = rng.range(0.12, 0.58) + (sIdx === secCount - 1 ? 0.22 : 0);
      const sDir = pTan.clone().applyAxisAngle(_up, forkYaw);
      sDir.y += forkPitch;
      sDir.normalize();

      const sLen = spec.length * rng.range(0.46, 0.68) * (1 - tJoin * 0.28);
      const sBaseR = spec.baseR * (1 - tJoin * 0.55) * 0.66;
      const sSide = new THREE.Vector3(-sDir.z, 0, sDir.x).normalize();
      const sBend = rng.range(-0.35, 0.35);

      const s0 = joinPt.clone().addScaledVector(sDir, -0.08);
      const s1 = joinPt
        .clone()
        .addScaledVector(sDir, sLen * 0.45)
        .addScaledVector(sSide, sBend)
        .add(new THREE.Vector3(0, rng.range(-0.12, 0.25), 0));
      const s2 = joinPt
        .clone()
        .addScaledVector(sDir, sLen)
        .addScaledVector(sSide, sBend * 0.5)
        .add(new THREE.Vector3(0, rng.range(0.15, 0.48), 0));
      const sCurve = new THREE.CatmullRomCurve3([s0, s1, s2]);

      boughGeos.push(
        buildSweptBranchGeometry({
          curve: sCurve,
          baseRadius: sBaseR,
          tipRadius: Math.max(0.026, sBaseR * 0.25),
          tubularSegments: 6,
          radialSegments: 5,
          collarBoost: 0.2,
          baseAo: 0.72,
          tipAo: 0.94,
          barkDisplacement: 0.035,
          mossStrength: 0.45,
          seed: 700 + pIdx * 40 + sIdx * 7,
        }),
      );

      leafAnchors.push({
        pos: sCurve.getPointAt(0.75),
        dir: sCurve.getTangentAt(0.75).normalize(),
        order: 2,
        weight: 0.8,
      });

      const tertCount = 4;
      for (let tIdx = 0; tIdx < tertCount; tIdx++) {
        const tt = THREE.MathUtils.lerp(0.32, 0.96, tIdx / (tertCount - 1));
        const tJoinPt = sCurve.getPointAt(tt);
        const sTan = sCurve.getTangentAt(tt).normalize();
        const tYaw = (tIdx % 2 === 0 ? -1 : 1) * rng.range(0.42, 0.92);
        const tDir = sTan.clone().applyAxisAngle(_up, tYaw);
        tDir.y += rng.range(-0.08, 0.52);
        tDir.normalize();

        const tLen = sLen * rng.range(0.45, 0.72);
        const tBaseR = Math.max(0.022, sBaseR * (1 - tt * 0.55) * 0.58);
        const t0 = tJoinPt.clone().addScaledVector(tDir, -0.04);
        const t1 = tJoinPt
          .clone()
          .addScaledVector(tDir, tLen * 0.5)
          .add(new THREE.Vector3(rng.range(-0.15, 0.15), rng.range(0.04, 0.2), rng.range(-0.15, 0.15)));
        const t2 = tJoinPt
          .clone()
          .addScaledVector(tDir, tLen)
          .add(new THREE.Vector3(0, rng.range(0.06, 0.26), 0));
        const tCurve = new THREE.CatmullRomCurve3([t0, t1, t2]);

        twigGeos.push(
          buildSweptBranchGeometry({
            curve: tCurve,
            baseRadius: tBaseR,
            tipRadius: 0.009,
            tubularSegments: 3,
            radialSegments: 3,
            collarBoost: 0.1,
            baseAo: 0.78,
            tipAo: 0.98,
            barkDisplacement: 0.02,
            mossStrength: 0.15,
            seed: 1200 + pIdx * 100 + sIdx * 19 + tIdx,
          }),
        );

        leafAnchors.push({
          pos: tCurve.getPointAt(0.55),
          dir: tCurve.getTangentAt(0.55).normalize(),
          order: 3,
          weight: 1.0,
        });
        leafAnchors.push({
          pos: tCurve.getPointAt(0.95),
          dir: tCurve.getTangentAt(0.95).normalize(),
          order: 3,
          weight: 1.15,
        });

        for (let q = 0; q < 2; q++) {
          const qt = q === 0 ? 0.52 : 0.82;
          const qStart = tCurve.getPointAt(qt);
          const qTan = tCurve.getTangentAt(qt).normalize();
          const qDir = qTan
            .clone()
            .applyAxisAngle(_up, (q === 0 ? 1 : -1) * rng.range(0.45, 0.95));
          qDir.y += rng.range(0.05, 0.45);
          qDir.normalize();
          const qLen = tLen * rng.range(0.48, 0.72);
          const qCurve = new THREE.CatmullRomCurve3([
            qStart,
            qStart.clone().addScaledVector(qDir, qLen * 0.55),
            qStart.clone().addScaledVector(qDir, qLen).add(new THREE.Vector3(0, 0.08, 0)),
          ]);
          leafAnchors.push({
            pos: qCurve.getPointAt(0.62),
            dir: qCurve.getTangentAt(0.62).normalize(),
            order: 4,
            weight: 1.1,
          });
          leafAnchors.push({
            pos: qCurve.getPointAt(1.0),
            dir: qCurve.getTangentAt(1.0).normalize(),
            order: 4,
            weight: 1.25,
          });
        }
      }
    }
  });

  const apex = trunkCurve.getPointAt(1.0);
  for (let a = 0; a < 5; a++) {
    const az = (a / 5) * Math.PI * 2 + 0.4;
    const cDir = new THREE.Vector3(Math.cos(az) * 0.42, 0.9, Math.sin(az) * 0.42).normalize();
    const cLen = rng.range(2.6, 3.6);
    const cCurve = new THREE.CatmullRomCurve3([
      apex.clone().add(new THREE.Vector3(0, -0.2, 0)),
      apex.clone().addScaledVector(cDir, cLen * 0.5).add(new THREE.Vector3(rng.signed() * 0.25, 0.15, rng.signed() * 0.25)),
      apex.clone().addScaledVector(cDir, cLen),
    ]);
    boughGeos.push(
      buildSweptBranchGeometry({
        curve: cCurve,
        baseRadius: 0.19,
        tipRadius: 0.032,
        tubularSegments: 6,
        radialSegments: 5,
        collarBoost: 0.2,
        baseAo: 0.74,
        tipAo: 0.95,
        mossStrength: 0.3,
        seed: 5500 + a * 11,
      }),
    );
    for (let k = 0; k < 5; k++) {
      const kt = THREE.MathUtils.lerp(0.35, 1.0, k / 4);
      const pt = cCurve.getPointAt(kt);
      const tan = cCurve.getTangentAt(kt).normalize();
      leafAnchors.push({ pos: pt, dir: tan, order: 3, weight: 1.2 });
    }
  }

  const boughsGeometry = safeMerge(boughGeos);
  const twigsGeometry = safeMerge(twigGeos);
  const mossGeometry = buildMossCushions(rng, mossAnchors);
  const fungiGeometry = buildBracketFungi(rng, trunkCurve);

  const crownCenter = new THREE.Vector3(0, 6.2, 0);
  const maxCrownRadius = 5.8;
  const foliageInstances: FoliageInstanceData[] = [];

  const shadeColor = new THREE.Color(0x12340d);
  const midColor = new THREE.Color(0x2b6819);
  const sunlitColor = new THREE.Color(0x559a24);
  const warmAccent = new THREE.Color(0x78af24);

  for (let i = 0; i < leafAnchors.length; i++) {
    const anchor = leafAnchors[i];
    const clusterCount = anchor.order === 4 ? 4 : anchor.order === 3 ? 4 : 3;
    for (let c = 0; c < clusterCount; c++) {
      const jitterR =
        anchor.order === 4 ? rng.range(0.14, 0.82) : anchor.order === 3 ? rng.range(0.2, 0.96) : rng.range(0.25, 0.9);
      const theta = rng.range(0, Math.PI * 2);
      const phi = Math.acos(rng.range(-0.68, 0.95));
      const offset = new THREE.Vector3(
        Math.sin(phi) * Math.cos(theta) * jitterR,
        Math.cos(phi) * jitterR * 0.78 + 0.08,
        Math.sin(phi) * Math.sin(theta) * jitterR,
      );
      const pos = anchor.pos.clone().add(offset);
      if (pos.y < 2.65) pos.y = 2.65 + (2.65 - pos.y) * 0.35;

      const relFromCrown = pos.clone().sub(crownCenter);
      const radialDist = Math.sqrt(relFromCrown.x * relFromCrown.x + relFromCrown.z * relFromCrown.z + relFromCrown.y * relFromCrown.y * 1.15);
      const radialNorm = THREE.MathUtils.clamp(radialDist / maxCrownRadius, 0, 1);
      const heightNorm = THREE.MathUtils.clamp((pos.y - 2.5) / 8.5, 0, 1);

      const outwardDir = relFromCrown.clone().normalize().lerp(anchor.dir, 0.45).normalize();
      const q = new THREE.Quaternion().setFromUnitVectors(_up, outwardDir);
      const spin = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(rng.range(-0.45, 0.45), rng.range(0, Math.PI * 2), rng.range(-0.45, 0.45)),
      );
      q.multiply(spin);

      const baseScale =
        anchor.order === 2
          ? rng.range(1.06, 1.44)
          : anchor.order === 3
            ? rng.range(0.94, 1.28)
            : rng.range(0.82, 1.18);
      const scale = new THREE.Vector3(
        baseScale * rng.range(0.92, 1.12),
        baseScale * rng.range(0.86, 1.08),
        baseScale * rng.range(0.92, 1.12),
      );

      const sunExposure = THREE.MathUtils.clamp(radialNorm * 0.62 + heightNorm * 0.38, 0, 1);
      const col = new THREE.Color();
      if (sunExposure < 0.45) {
        col.copy(shadeColor).lerp(midColor, sunExposure / 0.45);
      } else {
        col.copy(midColor).lerp(sunlitColor, (sunExposure - 0.45) / 0.55);
      }
      if (rng.next() > 0.72) {
        col.lerp(warmAccent, rng.range(0.08, 0.25));
      }
      col.offsetHSL(rng.range(-0.025, 0.025), rng.range(-0.05, 0.05), rng.range(-0.04, 0.04));

      foliageInstances.push({
        position: pos,
        quaternion: q,
        scale,
        color: col,
        radialNorm,
        heightNorm,
        phase: rng.range(0, Math.PI * 2),
        translucency: THREE.MathUtils.clamp(0.45 + sunExposure * 0.55, 0.35, 1.0),
      });
    }
  }

  return {
    trunkGeometry,
    boughsGeometry,
    twigsGeometry,
    mossGeometry,
    fungiGeometry,
    foliageInstances,
    bounds: {
      height: 11.2,
      crownRadius: maxCrownRadius,
      crownCenterY: 5.7,
    },
  };
}

/**
 * Creates the sculpted 3-plane crossed & arched botanical oak sprig cluster geometry
 * with spherically blended normals.
 */
export function createLeafClusterGeometry(): THREE.BufferGeometry {
  const planes: THREE.BufferGeometry[] = [];
  const configs = [
    { rotY: 0, rotX: 0.22, rotZ: 0.05, scale: 1.0, offsetY: 0 },
    { rotY: (Math.PI * 2) / 3, rotX: -0.26, rotZ: 0.14, scale: 0.94, offsetY: 0.06 },
    { rotY: (Math.PI * 4) / 3, rotX: 0.28, rotZ: -0.16, scale: 0.9, offsetY: 0.12 },
  ];

  const center = new THREE.Vector3(0, 0.52, 0);
  const vPos = new THREE.Vector3();
  const vNorm = new THREE.Vector3();
  const vOut = new THREE.Vector3();

  for (const cfg of configs) {
    const p = new THREE.PlaneGeometry(1.16 * cfg.scale, 1.18 * cfg.scale, 1, 2);
    p.translate(0, 0.58 * cfg.scale, 0);
    const pos = p.attributes.position;
    const uv = p.attributes.uv;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      const y = pos.getY(i);
      let uRaw = uv.getX(i);
      const v = uv.getY(i);
      if (v < 0.05) {
        x *= 0.42;
        uRaw = THREE.MathUtils.lerp(0.29, 0.71, uRaw);
        uv.setX(i, uRaw);
      }
      const u = uRaw - 0.5;
      const cup = -(u * u) * 0.28;
      const arch = -Math.pow(v, 1.8) * 0.22;
      pos.setZ(i, cup + arch);
      pos.setX(i, x);
      pos.setY(i, y);
    }
    p.computeVertexNormals();
    p.rotateX(cfg.rotX);
    p.rotateZ(cfg.rotZ);
    p.rotateY(cfg.rotY);
    p.translate(0, cfg.offsetY, 0);

    const pPos = p.attributes.position;
    const pNorm = p.attributes.normal;
    for (let i = 0; i < pPos.count; i++) {
      vPos.fromBufferAttribute(pPos, i);
      vNorm.fromBufferAttribute(pNorm, i);
      vOut.subVectors(vPos, center).normalize();
      vNorm.lerp(vOut, 0.42).normalize();
      pNorm.setXYZ(i, vNorm.x, vNorm.y, vNorm.z);
    }

    planes.push(p);
  }

  const merged = mergeGeometries(planes, false);
  for (const g of planes) g.dispose();
  merged.computeBoundingSphere();
  return merged;
}

/**
 * Lightweight 6-triangle crossed oak sprig cluster for distant outer-valley oak canopies.
 */
export function createOuterLeafClusterGeometry(): THREE.BufferGeometry {
  const planes: THREE.BufferGeometry[] = [];
  const configs = [
    { rotY: 0, rotX: 0.22, rotZ: 0.05, scale: 1.0, offsetY: 0 },
    { rotY: (Math.PI * 2) / 3, rotX: -0.26, rotZ: 0.14, scale: 0.94, offsetY: 0.06 },
    { rotY: (Math.PI * 4) / 3, rotX: 0.28, rotZ: -0.16, scale: 0.9, offsetY: 0.12 },
  ];
  const center = new THREE.Vector3(0, 0.52, 0);
  const vPos = new THREE.Vector3();
  const vNorm = new THREE.Vector3();
  const vOut = new THREE.Vector3();
  for (const cfg of configs) {
    const p = new THREE.PlaneGeometry(1.18 * cfg.scale, 1.2 * cfg.scale, 1, 1);
    p.translate(0, 0.58 * cfg.scale, 0);
    p.rotateX(cfg.rotX);
    p.rotateZ(cfg.rotZ);
    p.rotateY(cfg.rotY);
    p.translate(0, cfg.offsetY, 0);
    const pPos = p.attributes.position;
    const pNorm = p.attributes.normal;
    for (let i = 0; i < pPos.count; i++) {
      vPos.fromBufferAttribute(pPos, i);
      vNorm.fromBufferAttribute(pNorm, i);
      vOut.subVectors(vPos, center).normalize();
      vNorm.lerp(vOut, 0.45).normalize();
      pNorm.setXYZ(i, vNorm.x, vNorm.y, vNorm.z);
    }
    planes.push(p);
  }
  const merged = mergeGeometries(planes, false);
  for (const g of planes) g.dispose();
  merged.computeBoundingSphere();
  return merged;
}

export function createTreeMaterials(
  textures: TreeTextureSuite,
  sunDirection: THREE.Vector3,
  alphaToCoverage = true,
  envUniforms?: TreeEnvUniforms,
): TreeMaterials {
  const shared = envUniforms ?? createDefaultTreeEnvUniforms(sunDirection);

  const barkMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.barkAlbedo,
    normalMap: textures.barkNormal,
    normalScale: new THREE.Vector2(2.8, 2.8),
    roughnessMap: textures.barkRoughness,
    roughness: 1.0,
    metalness: 0.0,
    aoMap: textures.barkAo,
    aoMapIntensity: 1.22,
    vertexColors: true,
    envMapIntensity: 0.62,
    fog: false,
  });

  barkMaterial.onBeforeCompile = (shader) => {
    shader.uniforms.uMossAlbedo = { value: textures.mossAlbedo };
    shader.uniforms.uSunDir = shared.uSunDir;
    shader.uniforms.uSunColor = shared.uSunColor;
    shader.uniforms.uHazeHorizon = shared.uHazeHorizon;
    shader.uniforms.uHazeZenith = shared.uHazeZenith;
    shader.uniforms.uCamPos = shared.uCamPos;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aMoss;
        varying float vMoss;
        varying float vBarkLocalY;
        varying vec3 vBarkWorldPos;
        varying vec3 vEnvWorldPos;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vMoss = aMoss;
        vBarkLocalY = transformed.y;
        vec4 barkWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          barkWp = instanceMatrix * barkWp;
        #endif
        barkWp = modelMatrix * barkWp;
        vBarkWorldPos = barkWp.xyz;
        vEnvWorldPos = barkWp.xyz;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uMossAlbedo;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uHazeHorizon;
        uniform vec3 uHazeZenith;
        uniform vec3 uCamPos;
        varying float vMoss;
        varying float vBarkLocalY;
        varying vec3 vBarkWorldPos;
        varying vec3 vEnvWorldPos;

        float barkHash3(vec3 p) {
          p = fract(p * 0.3183099 + vec3(0.11, 0.17, 0.23));
          p *= 17.0;
          return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
        }

        float barkNoise3(vec3 x) {
          vec3 i = floor(x);
          vec3 f = fract(x);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(barkHash3(i + vec3(0.0,0.0,0.0)), barkHash3(i + vec3(1.0,0.0,0.0)), f.x),
                mix(barkHash3(i + vec3(0.0,1.0,0.0)), barkHash3(i + vec3(1.0,1.0,0.0)), f.x), f.y),
            mix(mix(barkHash3(i + vec3(0.0,0.0,1.0)), barkHash3(i + vec3(1.0,0.0,1.0)), f.x),
                mix(barkHash3(i + vec3(0.0,1.0,1.0)), barkHash3(i + vec3(1.0,1.0,1.0)), f.x), f.y), f.z);
        }`,
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          diffuseColor *= texture2D( map, vMapUv, -0.2 );
        #endif`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#ifdef USE_NORMALMAP_TANGENTSPACE
          vec3 mapN = texture2D( normalMap, vNormalMapUv, -0.2 ).xyz * 2.0 - 1.0;
          mapN.xy *= normalScale;
          normal = normalize( tbn * mapN );
        #endif`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        float _barkDist = length(vBarkWorldPos - uCamPos);
        float _fiberDetail = 0.5;
        float _finePores = 0.5;
        if (_barkDist < 34.0) {
          _fiberDetail = barkNoise3(vBarkWorldPos * vec3(28.0, 9.5, 28.0));
          _finePores = barkNoise3(vBarkWorldPos * vec3(64.0, 24.0, 64.0));
          diffuseColor.rgb *= (0.86 + _fiberDetail * 0.18 + _finePores * 0.1);
        }
        float _mossMask = 0.0;
        if (vMoss > 0.04) {
          float mossBreakup = (_fiberDetail - 0.5) * 0.32 + (_finePores - 0.5) * 0.14;
          _mossMask = smoothstep(0.46, 0.86, vMoss + mossBreakup);
          if (_mossMask > 0.01) {
            vec2 mossUv = vBarkWorldPos.xz * 1.25 + vBarkWorldPos.xy * 0.48;
            vec3 mossCol = texture2D(uMossAlbedo, mossUv).rgb;
            diffuseColor.rgb = mix(diffuseColor.rgb, mossCol * 0.88, _mossMask * 0.82);
          }
        }
        float _dampBase = 1.0 - smoothstep(0.0, 0.72, vBarkLocalY);
        diffuseColor.rgb *= mix(1.0, 0.62, _dampBase * 0.64);`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor + (_fiberDetail - 0.5) * 0.1, 0.35, 1.0);
        roughnessFactor = mix(roughnessFactor, 0.97, _mossMask * 0.88);
        roughnessFactor = mix(roughnessFactor, max(0.44, roughnessFactor * 0.72), _dampBase * (1.0 - _mossMask));`,
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        reflectedLight.indirectDiffuse += mix(uHazeHorizon, uHazeZenith, 0.44) * diffuseColor.rgb * 0.13;`,
      )
      .replace('#include <fog_fragment>', TREE_AERIAL_FOG_FRAGMENT_GLSL);
  };
  barkMaterial.customProgramCacheKey = () => 'aaa-oak-bark-inst-v4';

  const twigMaterial = new THREE.MeshStandardMaterial({
    color: 0x9c8b78,
    map: textures.barkAlbedo,
    normalMap: textures.barkNormal,
    normalScale: new THREE.Vector2(1.15, 1.15),
    roughness: 0.84,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.24,
    fog: false,
  });
  applyTreeAerialFog(twigMaterial, shared, 'aaa-oak-twig-inst-v2', true);

  const buildOakFoliageMat = (distantLod: boolean): THREE.MeshStandardMaterial => {
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.leafAlbedo,
      normalMap: distantLod ? null : textures.leafNormal,
      normalScale: new THREE.Vector2(1.45, 1.45),
      roughness: 0.68,
      metalness: 0.0,
      alphaTest: alphaToCoverage ? 0.24 : 0.42,
      alphaToCoverage,
      side: THREE.DoubleSide,
      envMapIntensity: 0.16,
      fog: false,
    });

    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uTime = shared.uTime;
      shader.uniforms.uSunDir = shared.uSunDir;
      shader.uniforms.uSunColor = shared.uSunColor;
      shader.uniforms.uHazeHorizon = shared.uHazeHorizon;
      shader.uniforms.uHazeZenith = shared.uHazeZenith;
      shader.uniforms.uCamPos = shared.uCamPos;
      if (!distantLod) {
        shader.uniforms.uTranslucencyMap = { value: textures.leafTranslucency };
      }

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute vec4 aLeafData;
          uniform float uTime;
          uniform vec3 uSunDir;
          varying vec4 vLeafData;
          varying vec3 vSunViewDir;
          varying float vCrownAo;
          varying vec3 vEnvWorldPos;`,
        )
        .replace(
          '#include <beginnormal_vertex>',
          `#include <beginnormal_vertex>
          vec3 crownOutDir = normalize(vec3(position.x, max(0.08, position.y - 0.32) + aLeafData.y * 0.45, position.z) + vec3(0.0, 0.55, 0.0));
          objectNormal = normalize(mix(objectNormal, crownOutDir, 0.36));`,
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vLeafData = aLeafData;
          vSunViewDir = normalize((viewMatrix * vec4(uSunDir, 0.0)).xyz);
          float exposure = clamp(aLeafData.x * 0.62 + aLeafData.y * 0.38, 0.0, 1.0);
          vCrownAo = mix(0.08, 0.96, pow(exposure, 1.32));
          float flex = smoothstep(0.05, 1.0, uv.y);
          float phase = aLeafData.z + position.x * 1.4;
          float primaryGust = sin(uTime * 1.35 + phase) * 0.042;
          ${distantLod ? '' : 'float flutter = cos(uTime * 3.4 + phase * 2.3 + uv.x * 4.0) * 0.015;'}
          transformed.x += (${distantLod ? 'primaryGust' : 'primaryGust + flutter'}) * flex * (0.45 + aLeafData.x * 0.7);
          transformed.z += (cos(uTime * 1.1 + phase * 1.3) * 0.032 ${distantLod ? '' : '+ flutter * 0.6'}) * flex * (0.45 + aLeafData.x * 0.7);
          transformed.y += sin(uTime * 2.2 + phase) * 0.014 * flex;
          vec4 leafWp = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            leafWp = instanceMatrix * leafWp;
          #endif
          vEnvWorldPos = (modelMatrix * leafWp).xyz;`,
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          ${distantLod ? '' : 'uniform sampler2D uTranslucencyMap;'}
          uniform vec3 uSunDir;
          uniform vec3 uSunColor;
          uniform vec3 uHazeHorizon;
          uniform vec3 uHazeZenith;
          uniform vec3 uCamPos;
          varying vec4 vLeafData;
          varying vec3 vSunViewDir;
          varying float vCrownAo;
          varying vec3 vEnvWorldPos;`,
        )
        .replace(
          '#include <map_fragment>',
          `#ifdef USE_MAP
            vec4 sampledDiffuseColor = texture2D( map, vMapUv, -0.55 );
            float _leafMipStep = max(length(dFdx(vMapUv)), length(dFdy(vMapUv)));
            float _leafMipGain = 1.0 + clamp(_leafMipStep * 28.0, 0.0, 0.18);
            float _leafRawA = clamp(sampledDiffuseColor.a * _leafMipGain, 0.0, 1.0);
            ${
              alphaToCoverage
                ? `float _leafAfw = max(fwidth(_leafRawA), 0.0001);
            sampledDiffuseColor.a = clamp((_leafRawA - 0.45) / _leafAfw + 0.5, 0.0, 1.0);`
                : `sampledDiffuseColor.a = _leafRawA;`
            }
            diffuseColor *= sampledDiffuseColor;
          #endif`,
        )
        .replace(
          '#include <normal_fragment_maps>',
          distantLod
            ? `normal = normalize(vNormal);`
            : `if (_leafDist < 42.0) {
            #ifdef USE_NORMALMAP_TANGENTSPACE
              vec3 mapN = texture2D( normalMap, vNormalMapUv, -0.5 ).xyz * 2.0 - 1.0;
              mapN.xy *= normalScale;
              normal = normalize( tbn * mapN );
            #endif
            normal = normalize(mix(normal * faceDirection, normalize(vNormal), 0.20));
          } else {
            normal = normalize(vNormal);
          }`,
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          ${distantLod ? '' : 'float _leafDist = length(vEnvWorldPos - uCamPos);'}
          vec3 _leafTintVar = mix(vec3(0.76, 0.92, 0.72), vec3(1.00, 0.97, 0.78), fract(vLeafData.z * 7.13));
          diffuseColor.rgb *= vCrownAo * _leafTintVar;`,
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          ${distantLod ? 'float transMask = 0.52;' : 'float transMask = _leafDist < 38.0 ? texture2D(uTranslucencyMap, vMapUv).r : 0.52;'}
          vec3 leafViewDir = normalize(vViewPosition);
          vec3 sunDirV = normalize(vSunViewDir);
          float backDot = saturate(dot(leafViewDir, -sunDirV + normal * 0.36));
          float backScatter = backDot * backDot * sqrt(backDot + 0.0001);
          float wrapLight = saturate(dot(normal, sunDirV) * 0.5 + 0.5);
          vec3 warmChlorophyll = diffuseColor.rgb * vec3(0.58, 1.14, 0.24) * uSunColor;
          reflectedLight.directDiffuse += warmChlorophyll * transMask * vLeafData.w * (backScatter * 0.34 + wrapLight * 0.13);
          reflectedLight.indirectDiffuse += mix(uHazeHorizon, uHazeZenith, 0.62) * diffuseColor.rgb * 0.065 * (0.18 + 0.82 * vCrownAo);
          ${
            distantLod
              ? ''
              : `if (_leafDist < 42.0) {
            float f1 = 1.0 - saturate(abs(dot(leafViewDir, normal)));
            float f2 = f1 * f1;
            float cuticleFresnel = f2 * f2;
            float sunCuticle = pow(saturate(dot(normal, normalize(leafViewDir + sunDirV))), 20.0);
            reflectedLight.indirectSpecular += vec3(0.30, 0.44, 0.12) * (sunCuticle * 0.10 + cuticleFresnel * 0.05) * vCrownAo;
          }`
          }`,
        )
        .replace('#include <fog_fragment>', TREE_AERIAL_FOG_FRAGMENT_GLSL);
    };
    mat.customProgramCacheKey = () =>
      `aaa-oak-foliage-inst-v10-${distantLod ? 'lod' : 'hero'}-${alphaToCoverage ? 1 : 0}`;
    return mat;
  };

  const foliageMaterial = buildOakFoliageMat(false);
  const outerFoliageMaterial = buildOakFoliageMat(true);

  const mossMaterial = new THREE.MeshPhysicalMaterial({
    color: 0x76925e,
    map: textures.mossAlbedo,
    normalMap: textures.mossNormal,
    normalScale: new THREE.Vector2(1.4, 1.4),
    roughness: 0.96,
    metalness: 0.0,
    sheen: 0.45,
    sheenRoughness: 0.9,
    sheenColor: new THREE.Color(0x3a5e22),
    vertexColors: true,
    envMapIntensity: 0.32,
    fog: false,
  });
  applyTreeAerialFog(mossMaterial, shared, 'aaa-oak-moss-inst-v1');

  const fungiMaterial = new THREE.MeshPhysicalMaterial({
    color: 0xd8cab8,
    map: textures.fungiAlbedo,
    normalMap: textures.fungiNormal,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughness: 0.42,
    metalness: 0.0,
    clearcoat: 0.25,
    clearcoatRoughness: 0.28,
    vertexColors: true,
    side: THREE.DoubleSide,
    envMapIntensity: 0.65,
    fog: false,
  });
  applyTreeAerialFog(fungiMaterial, shared, 'aaa-oak-fungi-inst-v1');

  return {
    barkMaterial,
    twigMaterial,
    foliageMaterial,
    outerFoliageMaterial,
    mossMaterial,
    fungiMaterial,
    updateTime: (elapsedSeconds: number) => {
      shared.uTime.value = elapsedSeconds;
    },
    dispose: () => {
      barkMaterial.dispose();
      twigMaterial.dispose();
      foliageMaterial.dispose();
      outerFoliageMaterial.dispose();
      mossMaterial.dispose();
      fungiMaterial.dispose();
    },
  };
}
