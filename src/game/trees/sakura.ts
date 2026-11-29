import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { buildSweptBranchGeometry, type FoliageInstanceData } from './oak';
import { fbm3D, SeededRNG } from './rng';
import type { SakuraTextureSuite } from './sakuraTextures';
import {
  applyTreeAerialFog,
  createDefaultTreeEnvUniforms,
  TREE_AERIAL_FOG_FRAGMENT_GLSL,
  type TreeEnvUniforms,
} from './shaderUtils';

export interface PetalDriftData {
  origin: THREE.Vector3;
  phase: number;
  speed: number;
  swayAmp: number;
  scale: number;
  color: THREE.Color;
}

export interface SakuraBlueprint {
  trunkGeometry: THREE.BufferGeometry;
  boughsGeometry: THREE.BufferGeometry;
  twigsGeometry: THREE.BufferGeometry;
  peelingBarkGeometry: THREE.BufferGeometry;
  mossGeometry: THREE.BufferGeometry;
  blossomInstances: FoliageInstanceData[];
  heroBlossomInstances: FoliageInstanceData[];
  budInstances: FoliageInstanceData[];
  driftingPetals: PetalDriftData[];
  bounds: {
    height: number;
    crownRadius: number;
  };
}

export interface SakuraMaterials {
  sakuraBarkMaterial: THREE.MeshStandardMaterial;
  sakuraPeelMaterial: THREE.MeshStandardMaterial;
  sakuraTwigMaterial: THREE.MeshStandardMaterial;
  sakuraBlossomMaterial: THREE.MeshStandardMaterial;
  sakuraHeroBlossomMaterial: THREE.MeshStandardMaterial;
  sakuraBudMaterial: THREE.MeshStandardMaterial;
  sakuraMossMaterial: THREE.MeshPhysicalMaterial;
  petalMaterial: THREE.MeshStandardMaterial;
  updateTime: (elapsedSeconds: number) => void;
  dispose: () => void;
}

const _up = new THREE.Vector3(0, 1, 0);

function safeMerge(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  if (geos.length === 0) return new THREE.BufferGeometry();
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

/**
 * Generates physical 3D curling horizontal cherry periderm strips peeling away
 * from the trunk and lower Niwaki primary limbs so silhouettes catch grazing light.
 */
function buildPeelingBarkStrips(
  rng: SeededRNG,
  trunkCurve: THREE.CatmullRomCurve3,
  trunkBaseR: number,
  trunkTipR: number,
  primaryCurves: { curve: THREE.CatmullRomCurve3; baseR: number }[],
): THREE.BufferGeometry {
  const strips: THREE.BufferGeometry[] = [];
  const uSegs = 4;
  const vSegs = 1;

  const createStripOnCurve = (
    curve: THREE.CatmullRomCurve3,
    t: number,
    estRadius: number,
    arcSpan: number,
    stripHeight: number,
    peelOut: number,
    centerAngle: number,
    directionSign: number,
  ) => {
    const center = curve.getPointAt(t);
    const tangent = curve.getTangentAt(t).normalize();
    const ref = Math.abs(tangent.y) < 0.9 ? _up : new THREE.Vector3(1, 0, 0);
    const basisU = new THREE.Vector3().crossVectors(ref, tangent).normalize();
    const basisV = new THREE.Vector3().crossVectors(tangent, basisU).normalize();

    const cols = uSegs + 1;
    const rows = vSegs + 1;
    const positions = new Float32Array(cols * rows * 3);
    const uvs = new Float32Array(cols * rows * 2);
    const colors = new Float32Array(cols * rows * 3);

    for (let r = 0; r < rows; r++) {
      const vFrac = r / vSegs;
      const axialOffset = (vFrac - 0.5) * stripHeight;
      const cornerFlare = Math.abs(vFrac - 0.5) * 2.0;

      for (let c = 0; c < cols; c++) {
        const uFrac = c / uSegs;
        const ang = centerAngle + directionSign * (uFrac - 0.15) * arcSpan;
        const cosA = Math.cos(ang);
        const sinA = Math.sin(ang);

        const curl = Math.pow(uFrac, 1.85) * peelOut * (1 + cornerFlare * 0.28);
        const embed = uFrac < 0.2 ? -0.008 * (1 - uFrac / 0.2) : 0;
        const rad = estRadius + curl + embed;

        const rx = basisU.x * cosA + basisV.x * sinA;
        const ry = basisU.y * cosA + basisV.y * sinA;
        const rz = basisU.z * cosA + basisV.z * sinA;

        const ax = tangent.x * (axialOffset + uFrac * cornerFlare * 0.014);
        const ay = tangent.y * (axialOffset + uFrac * cornerFlare * 0.014);
        const az = tangent.z * (axialOffset + uFrac * cornerFlare * 0.014);

        const idx = r * cols + c;
        positions[idx * 3] = center.x + rx * rad + ax;
        positions[idx * 3 + 1] = Math.max(0.02, center.y + ry * rad + ay);
        positions[idx * 3 + 2] = center.z + rz * rad + az;

        uvs[idx * 2] = uFrac * 0.65;
        uvs[idx * 2 + 1] = vFrac * 0.24 + (t * 1.7) % 0.7;

        const warmTint = THREE.MathUtils.smoothstep(uFrac, 0.35, 1.0);
        const ao = THREE.MathUtils.lerp(0.42, 0.94, uFrac);
        colors[idx * 3] = ao * THREE.MathUtils.lerp(0.85, 1.18, warmTint);
        colors[idx * 3 + 1] = ao * THREE.MathUtils.lerp(0.75, 0.82, warmTint);
        colors[idx * 3 + 2] = ao * THREE.MathUtils.lerp(0.72, 0.68, warmTint);
      }
    }

    const indices: number[] = [];
    for (let r = 0; r < vSegs; r++) {
      for (let c = 0; c < uSegs; c++) {
        const a = r * cols + c;
        const b = (r + 1) * cols + c;
        const d = (r + 1) * cols + (c + 1);
        const e = r * cols + (c + 1);
        indices.push(a, e, b, e, d, b);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setAttribute('uv2', new THREE.BufferAttribute(uvs.slice(), 2));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    strips.push(geo);
  };

  for (let i = 0; i < 20; i++) {
    const t = rng.range(0.12, 0.92);
    const taper = Math.pow(1 - t, 0.78);
    const estR = (trunkTipR + (trunkBaseR - trunkTipR) * taper + trunkBaseR * 0.42 * Math.exp(-t * 5.8)) * 0.98;
    createStripOnCurve(
      trunkCurve,
      t,
      estR,
      rng.range(0.42, 0.82),
      rng.range(0.065, 0.14),
      rng.range(0.022, 0.052),
      rng.range(0, Math.PI * 2),
      rng.next() > 0.5 ? 1 : -1,
    );
  }

  for (let p = 0; p < primaryCurves.length; p++) {
    const pc = primaryCurves[p];
    const t = rng.range(0.14, 0.58);
    const estR = pc.baseR * (0.24 + 0.76 * Math.pow(1 - t, 0.78)) * 0.96;
    createStripOnCurve(
      pc.curve,
      t,
      estR,
      rng.range(0.48, 0.85),
      rng.range(0.04, 0.085),
      rng.range(0.015, 0.036),
      rng.range(0, Math.PI * 2),
      p % 2 === 0 ? 1 : -1,
    );
  }

  return safeMerge(strips);
}

function buildSakuraCollarMoss(
  rng: SeededRNG,
  trunkCurve: THREE.CatmullRomCurve3,
  saddleAnchors: THREE.Vector3[],
): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const anchors = [0.22, 1.08, 2.05, 3.12, 4.18, 5.25];
  const baseCenter = trunkCurve.getPointAt(0.015);

  const addCushion = (cx: number, cy: number, cz: number, radius: number, idxOffset: number) => {
    const geo = new THREE.IcosahedronGeometry(radius, 1);
    const pos = geo.attributes.position;
    const colors = new Float32Array(pos.count * 3);
    const v = new THREE.Vector3();

    for (let k = 0; k < pos.count; k++) {
      v.fromBufferAttribute(pos, k);
      v.y *= v.y < 0 ? 0.18 : 0.34;
      const n = fbm3D(v.x * 9 + idxOffset * 2.7, v.y * 9, v.z * 9 + idxOffset * 1.9, 3, 613 + idxOffset);
      v.multiplyScalar(0.75 + n * 0.5);
      pos.setXYZ(k, v.x, v.y, v.z);

      const shade = THREE.MathUtils.clamp(0.42 + (v.y + 0.1) * 1.2 + n * 0.24, 0.28, 0.85);
      colors[k * 3] = shade * 0.8;
      colors[k * 3 + 1] = shade;
      colors[k * 3 + 2] = shade * 0.74;
    }

    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();
    geo.rotateY(rng.range(0, Math.PI * 2));
    geo.scale(rng.range(0.95, 1.3), rng.range(0.5, 0.75), rng.range(0.95, 1.3));
    geo.translate(cx, cy, cz);
    parts.push(geo);
  };

  for (let i = 0; i < anchors.length; i++) {
    const ang = anchors[i] + rng.range(-0.18, 0.18);
    const rad = 0.61 + rng.range(-0.04, 0.06);
    addCushion(
      baseCenter.x + Math.cos(ang) * rad,
      rng.range(0.03, 0.14),
      baseCenter.z + Math.sin(ang) * rad,
      rng.range(0.085, 0.15),
      i,
    );
  }

  for (let s = 0; s < saddleAnchors.length; s++) {
    const a = saddleAnchors[s];
    addCushion(a.x, a.y, a.z, rng.range(0.055, 0.095), 40 + s);
  }

  return safeMerge(parts);
}

/**
 * Generates the complete hyper-realistic Oriental Flowering Cherry (Sakura Niwaki) blueprint:
 * gnarled S-curved grounded trunk, 3D peeling peridermal bark strips, tiered Niwaki boughs with
 * negative-space gaps ("ma"), flowering spur shoots, branch buds, 100% real 3D floral umbel bouquets,
 * and showcase 3D corollas with zero flat intersecting spray cards.
 */
export function generateSakuraBlueprint(seed = 6029): SakuraBlueprint {
  const rng = new SeededRNG(seed);

  // 1. ANCIENT GNARLED ORIENTAL S-CURVED TRUNK (~4.35m sinuous bole grounded flush at y = 0)
  const trunkPoints = [
    new THREE.Vector3(0, 0.0, 0),
    new THREE.Vector3(-0.02, 0.34, 0.01),
    new THREE.Vector3(-0.28, 1.16, 0.16),
    new THREE.Vector3(-0.68, 2.32, 0.32),
    new THREE.Vector3(-0.46, 3.45, 0.18),
    new THREE.Vector3(-0.16, 4.35, 0.05),
  ];
  const trunkCurve = new THREE.CatmullRomCurve3(trunkPoints);
  const trunkBaseR = 0.58;
  const trunkTipR = 0.25;

  const trunkGeometry = buildSweptBranchGeometry({
    curve: trunkCurve,
    baseRadius: trunkBaseR,
    tipRadius: trunkTipR,
    tubularSegments: 28,
    radialSegments: 14,
    fluteLobes: 8,
    fluteStrength: 0.3,
    rootFlare: 0.42,
    collarBoost: 0,
    uvScaleU: 1.55,
    uvScaleV: 1.45,
    baseAo: 0.5,
    tipAo: 0.9,
    twistRate: 0.62,
    barkDisplacement: 0.056,
    mossStrength: 1.0,
    sculptedTrunk: true,
    capBase: true,
    seed: 317,
  });

  const tPos = trunkGeometry.attributes.position;
  const tCol = trunkGeometry.attributes.color;
  const hollowCenter = trunkCurve.getPointAt(0.32);
  for (let i = 0; i < tPos.count; i++) {
    const x = tPos.getX(i);
    let y = tPos.getY(i);
    const z = tPos.getZ(i);
    if (y < 0) y = 0;
    const dx = x - (hollowCenter.x + 0.34);
    const dy = (y - hollowCenter.y) * 0.48;
    const dz = z - (hollowCenter.z + 0.28);
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < 0.12) {
      const w = Math.exp(-d2 * 26.0);
      const nx = x - hollowCenter.x;
      const nz = z - hollowCenter.z;
      tPos.setXYZ(i, x - nx * 0.24 * w, y, z - nz * 0.24 * w);
      const aoScale = 1 - w * 0.45;
      tCol.setXYZ(i, tCol.getX(i) * aoScale, tCol.getY(i) * aoScale, tCol.getZ(i) * aoScale);
    } else {
      tPos.setY(i, y);
    }
  }
  trunkGeometry.computeVertexNormals();
  trunkGeometry.computeTangents();

  const boughGeos: THREE.BufferGeometry[] = [];
  const twigGeos: THREE.BufferGeometry[] = [];
  const saddleAnchors: THREE.Vector3[] = [];
  const primaryCurves: { curve: THREE.CatmullRomCurve3; baseR: number }[] = [];

  interface BlossomAnchor {
    pos: THREE.Vector3;
    dir: THREE.Vector3;
    padNormal: THREE.Vector3;
    order: 2 | 3 | 4;
    tier: number;
    weight: number;
  }
  const blossomAnchors: BlossomAnchor[] = [];
  const budAnchors: { pos: THREE.Vector3; dir: THREE.Vector3 }[] = [];

  // 2. NIWAKI TERRACED ASYMMETRIC PRIMARY LIMBS (7 gracefully arching horizontal cloud limbs + rounded apex)
  const primarySpecs = [
    { tStart: 0.45, azimuth: 2.94, elevation: 0.1, length: 3.65, baseR: 0.24, sag: 0.28, tier: 0 },
    { tStart: 0.54, azimuth: 0.96, elevation: 0.14, length: 3.45, baseR: 0.21, sag: 0.25, tier: 0 },
    { tStart: 0.64, azimuth: 4.72, elevation: 0.18, length: 3.55, baseR: 0.21, sag: 0.24, tier: 1 },
    { tStart: 0.74, azimuth: 2.18, elevation: 0.28, length: 3.2, baseR: 0.19, sag: 0.2, tier: 1 },
    { tStart: 0.81, azimuth: 5.72, elevation: 0.26, length: 3.1, baseR: 0.19, sag: 0.2, tier: 1 },
    { tStart: 0.89, azimuth: 3.62, elevation: 0.36, length: 2.55, baseR: 0.18, sag: 0.16, tier: 2 },
    { tStart: 0.95, azimuth: 0.48, elevation: 0.4, length: 2.38, baseR: 0.17, sag: 0.14, tier: 2 },
  ];

  primarySpecs.forEach((spec, pIdx) => {
    const startPt = trunkCurve.getPointAt(spec.tStart);
    const cosAz = Math.cos(spec.azimuth);
    const sinAz = Math.sin(spec.azimuth);
    const cosEl = Math.cos(spec.elevation);
    const sinEl = Math.sin(spec.elevation);
    const dir = new THREE.Vector3(cosAz * cosEl, sinEl, sinAz * cosEl).normalize();
    const side = new THREE.Vector3(-sinAz, 0, cosAz).normalize();
    const sway1 = rng.range(-0.68, 0.68);
    const sway2 = rng.range(-0.78, 0.78);

    const p0 = startPt.clone().addScaledVector(dir, -0.14);
    const p1 = startPt
      .clone()
      .addScaledVector(dir, spec.length * 0.34)
      .addScaledVector(side, sway1 * 0.55)
      .add(new THREE.Vector3(0, 0.26, 0));
    const p2 = startPt
      .clone()
      .addScaledVector(dir, spec.length * 0.68)
      .addScaledVector(side, sway2)
      .add(new THREE.Vector3(0, -spec.sag * 0.65, 0));
    const p3 = startPt
      .clone()
      .addScaledVector(dir, spec.length)
      .addScaledVector(side, sway2 * 0.68)
      .add(new THREE.Vector3(0, -spec.sag * 0.42 + 0.08, 0));

    const pCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    primaryCurves.push({ curve: pCurve, baseR: spec.baseR });
    if (pIdx < 4) {
      saddleAnchors.push(p1.clone().add(new THREE.Vector3(0, spec.baseR * 0.62, 0)));
    }

    boughGeos.push(
      buildSweptBranchGeometry({
        curve: pCurve,
        baseRadius: spec.baseR,
        tipRadius: spec.baseR * 0.24,
        tubularSegments: 10,
        radialSegments: 6,
        collarBoost: 0.24,
        baseAo: 0.64,
        tipAo: 0.9,
        barkDisplacement: 0.036,
        mossStrength: 0.75,
        seed: 600 + pIdx * 23,
      }),
    );

    const secCount = 5;
    for (let sIdx = 0; sIdx < secCount; sIdx++) {
      const tJoin = THREE.MathUtils.lerp(0.28, 0.94, sIdx / (secCount - 1));
      const joinPt = pCurve.getPointAt(tJoin);
      const pTan = pCurve.getTangentAt(tJoin).normalize();
      const forkYaw = (sIdx % 2 === 0 ? 1 : -1) * rng.range(0.42, 0.92);
      const sDir = pTan.clone().applyAxisAngle(_up, forkYaw);
      sDir.y = THREE.MathUtils.clamp(sDir.y + rng.range(-0.04, 0.18), -0.14, spec.tier === 2 ? 0.32 : 0.24);
      sDir.normalize();

      const sLen = spec.length * rng.range(0.42, 0.64) * (1 - tJoin * 0.26);
      const sBaseR = spec.baseR * (1 - tJoin * 0.5) * 0.62;
      const sSide = new THREE.Vector3(-sDir.z, 0, sDir.x).normalize();
      const sBend = rng.range(-0.34, 0.34);

      const sCurve = new THREE.CatmullRomCurve3([
        joinPt.clone().addScaledVector(sDir, -0.06),
        joinPt
          .clone()
          .addScaledVector(sDir, sLen * 0.48)
          .addScaledVector(sSide, sBend)
          .add(new THREE.Vector3(0, rng.range(-0.06, 0.16), 0)),
        joinPt
          .clone()
          .addScaledVector(sDir, sLen)
          .addScaledVector(sSide, sBend * 0.5)
          .add(new THREE.Vector3(0, rng.range(0.06, 0.26), 0)),
      ]);

      boughGeos.push(
        buildSweptBranchGeometry({
          curve: sCurve,
          baseRadius: sBaseR,
          tipRadius: Math.max(0.02, sBaseR * 0.25),
          tubularSegments: 6,
          radialSegments: 5,
          collarBoost: 0.18,
          baseAo: 0.7,
          tipAo: 0.94,
          barkDisplacement: 0.026,
          mossStrength: 0.35,
          seed: 950 + pIdx * 40 + sIdx * 7,
        }),
      );

      blossomAnchors.push({
        pos: sCurve.getPointAt(0.76),
        dir: sCurve.getTangentAt(0.76).normalize(),
        padNormal: new THREE.Vector3(sDir.x * 0.3, 0.92, sDir.z * 0.3).normalize(),
        order: 2,
        tier: spec.tier,
        weight: 0.85,
      });

      const tertCount = 4;
      for (let tIdx = 0; tIdx < tertCount; tIdx++) {
        const tt = THREE.MathUtils.lerp(0.32, 0.96, tIdx / (tertCount - 1));
        const tJoinPt = sCurve.getPointAt(tt);
        const sTan = sCurve.getTangentAt(tt).normalize();
        const tYaw = (tIdx % 2 === 0 ? -1 : 1) * rng.range(0.42, 0.9);
        const tDir = sTan.clone().applyAxisAngle(_up, tYaw);
        tDir.y = THREE.MathUtils.clamp(tDir.y + rng.range(-0.08, 0.22), -0.15, spec.tier === 2 ? 0.34 : 0.26);
        tDir.normalize();

        const tLen = sLen * rng.range(0.44, 0.7);
        const tBaseR = Math.max(0.016, sBaseR * (1 - tt * 0.55) * 0.56);
        const tCurve = new THREE.CatmullRomCurve3([
          tJoinPt.clone().addScaledVector(tDir, -0.03),
          tJoinPt
            .clone()
            .addScaledVector(tDir, tLen * 0.5)
            .add(new THREE.Vector3(rng.range(-0.12, 0.12), rng.range(0.02, 0.14), rng.range(-0.12, 0.12))),
          tJoinPt
            .clone()
            .addScaledVector(tDir, tLen)
            .add(new THREE.Vector3(0, rng.range(0.04, 0.18), 0)),
        ]);

        twigGeos.push(
          buildSweptBranchGeometry({
            curve: tCurve,
            baseRadius: tBaseR,
            tipRadius: 0.007,
            tubularSegments: 3,
            radialSegments: 3,
            collarBoost: 0.08,
            baseAo: 0.78,
            tipAo: 0.98,
            barkDisplacement: 0.015,
            mossStrength: 0.05,
            seed: 1500 + pIdx * 100 + sIdx * 19 + tIdx,
          }),
        );

        const spurBase = tCurve.getPointAt(0.44);
        const spurDir = tCurve
          .getTangentAt(0.44)
          .clone()
          .applyAxisAngle(_up, (tIdx % 2 === 0 ? 1 : -1) * 1.15)
          .add(new THREE.Vector3(0, 0.48, 0))
          .normalize();
        const spurLen = rng.range(0.09, 0.17);
        const spurCurve = new THREE.CatmullRomCurve3([
          spurBase,
          spurBase.clone().addScaledVector(spurDir, spurLen * 0.55),
          spurBase.clone().addScaledVector(spurDir, spurLen),
        ]);
        twigGeos.push(
          buildSweptBranchGeometry({
            curve: spurCurve,
            baseRadius: Math.max(0.011, tBaseR * 0.58),
            tipRadius: 0.005,
            tubularSegments: 2,
            radialSegments: 3,
            collarBoost: 0.15,
            baseAo: 0.82,
            tipAo: 1.0,
            barkDisplacement: 0.01,
            mossStrength: 0.0,
            seed: 2600 + pIdx * 100 + sIdx * 13 + tIdx,
          }),
        );
        budAnchors.push({ pos: spurCurve.getPointAt(0.75), dir: spurDir });
        budAnchors.push({ pos: spurCurve.getPointAt(1.0), dir: spurDir });

        blossomAnchors.push({
          pos: tCurve.getPointAt(0.58),
          dir: tCurve.getTangentAt(0.58).normalize(),
          padNormal: new THREE.Vector3(tDir.x * 0.35, 0.9, tDir.z * 0.35).normalize(),
          order: 3,
          tier: spec.tier,
          weight: 1.0,
        });
        blossomAnchors.push({
          pos: tCurve.getPointAt(0.96),
          dir: tCurve.getTangentAt(0.96).normalize(),
          padNormal: new THREE.Vector3(tDir.x * 0.45, 0.86, tDir.z * 0.45).normalize(),
          order: 3,
          tier: spec.tier,
          weight: 1.12,
        });

        for (let q = 0; q < 2; q++) {
          const qt = q === 0 ? 0.52 : 0.84;
          const qStart = tCurve.getPointAt(qt);
          const qTan = tCurve.getTangentAt(qt).normalize();
          const qDir = qTan
            .clone()
            .applyAxisAngle(_up, (q === 0 ? 1 : -1) * rng.range(0.45, 0.95));
          qDir.y = THREE.MathUtils.clamp(qDir.y + rng.range(0.04, 0.32), -0.05, 0.56);
          qDir.normalize();
          const qLen = tLen * rng.range(0.46, 0.7);
          const qCurve = new THREE.CatmullRomCurve3([
            qStart,
            qStart.clone().addScaledVector(qDir, qLen * 0.55),
            qStart.clone().addScaledVector(qDir, qLen).add(new THREE.Vector3(0, 0.05, 0)),
          ]);

          budAnchors.push({ pos: qCurve.getPointAt(0.45), dir: qCurve.getTangentAt(0.45).normalize() });
          budAnchors.push({ pos: qCurve.getPointAt(0.82), dir: qCurve.getTangentAt(0.82).normalize() });

          blossomAnchors.push({
            pos: qCurve.getPointAt(0.64),
            dir: qCurve.getTangentAt(0.64).normalize(),
            padNormal: new THREE.Vector3(qDir.x * 0.45, 0.88, qDir.z * 0.45).normalize(),
            order: 4,
            tier: spec.tier,
            weight: 1.08,
          });
          blossomAnchors.push({
            pos: qCurve.getPointAt(1.0),
            dir: qCurve.getTangentAt(1.0).normalize(),
            padNormal: new THREE.Vector3(qDir.x * 0.5, 0.84, qDir.z * 0.5).normalize(),
            order: 4,
            tier: spec.tier,
            weight: 1.2,
          });
        }
      }
    }
  });

  // Inner crown apex billowing dome (Tier 2 central cloud cap bridging the upper canopy seamlessly)
  const apex = trunkCurve.getPointAt(1.0);
  for (let a = 0; a < 6; a++) {
    const az = (a / 6) * Math.PI * 2 + 0.35;
    const spread = a === 0 ? 0.35 : rng.range(0.55, 0.78);
    const cDir = new THREE.Vector3(Math.cos(az) * spread, rng.range(0.55, 0.85), Math.sin(az) * spread).normalize();
    const cLen = rng.range(1.95, 2.55);
    const cCurve = new THREE.CatmullRomCurve3([
      apex.clone().add(new THREE.Vector3(0, -0.16, 0)),
      apex.clone().addScaledVector(cDir, cLen * 0.52).add(new THREE.Vector3(0, 0.22, 0)),
      apex.clone().addScaledVector(cDir, cLen).add(new THREE.Vector3(0, 0.08, 0)),
    ]);
    boughGeos.push(
      buildSweptBranchGeometry({
        curve: cCurve,
        baseRadius: 0.145,
        tipRadius: 0.02,
        tubularSegments: 6,
        radialSegments: 5,
        collarBoost: 0.18,
        baseAo: 0.72,
        tipAo: 0.94,
        mossStrength: 0.18,
        seed: 5100 + a * 11,
      }),
    );

    for (let s = 0; s < 3; s++) {
      const st = THREE.MathUtils.lerp(0.42, 0.92, s / 2);
      const sPt = cCurve.getPointAt(st);
      const sTan = cCurve.getTangentAt(st).normalize();
      const subDir = sTan
        .clone()
        .applyAxisAngle(_up, (s % 2 === 0 ? 1 : -1) * rng.range(0.45, 0.88))
        .add(new THREE.Vector3(0, 0.12, 0))
        .normalize();
      const subLen = rng.range(0.85, 1.35);
      const subCurve = new THREE.CatmullRomCurve3([
        sPt,
        sPt.clone().addScaledVector(subDir, subLen * 0.55).add(new THREE.Vector3(0, 0.1, 0)),
        sPt.clone().addScaledVector(subDir, subLen),
      ]);
      twigGeos.push(
        buildSweptBranchGeometry({
          curve: subCurve,
          baseRadius: 0.036,
          tipRadius: 0.007,
          tubularSegments: 3,
          radialSegments: 3,
          collarBoost: 0.08,
          baseAo: 0.78,
          tipAo: 0.98,
          mossStrength: 0.02,
          seed: 5400 + a * 19 + s,
        }),
      );
      for (const ft of [0.55, 0.95]) {
        const fTan = subCurve.getTangentAt(ft).normalize();
        blossomAnchors.push({
          pos: subCurve.getPointAt(ft),
          dir: fTan,
          padNormal: new THREE.Vector3(fTan.x * 0.35, 0.92, fTan.z * 0.35).normalize(),
          order: 3,
          tier: 2,
          weight: 1.2,
        });
      }
    }

    for (let k = 0; k < 5; k++) {
      const kt = THREE.MathUtils.lerp(0.32, 1.0, k / 4);
      const cTan = cCurve.getTangentAt(kt).normalize();
      blossomAnchors.push({
        pos: cCurve.getPointAt(kt),
        dir: cTan,
        padNormal: new THREE.Vector3(cTan.x * 0.3, 0.94, cTan.z * 0.3).normalize(),
        order: 3,
        tier: 2,
        weight: 1.2,
      });
    }
  }

  // 3. 100% REAL 3D BOTANICAL CANOPY: 5-FLOWER 3D UMBEL BOUQUETS + SOLO SHOWCASE COROLLAS + BUDS
  const crownCenter = new THREE.Vector3(-0.35, 5.2, 0.15);
  const maxCrownRadius = 4.15;
  const blossomInstances: FoliageInstanceData[] = [];
  const heroBlossomInstances: FoliageInstanceData[] = [];
  const budInstances: FoliageInstanceData[] = [];

  const shadeRose = new THREE.Color(0x82445b);
  const midBlush = new THREE.Color(0xebacc2);
  const sunlitBlossom = new THREE.Color(0xffe3ee);
  const pearlWhiteTip = new THREE.Color(0xfff7fa);

  for (let i = 0; i < blossomAnchors.length; i++) {
    const anchor = blossomAnchors[i];
    const umbelCount = 2;
    for (let c = 0; c < umbelCount; c++) {
      const jitterR =
        anchor.order === 4 ? rng.range(0.08, 0.56) : anchor.order === 3 ? rng.range(0.12, 0.66) : rng.range(0.14, 0.58);
      const theta = rng.range(0, Math.PI * 2);
      const phi = Math.acos(rng.range(-0.55, 0.95));
      const offset = new THREE.Vector3(
        Math.sin(phi) * Math.cos(theta) * jitterR,
        Math.cos(phi) * jitterR * 0.66 + 0.04,
        Math.sin(phi) * Math.sin(theta) * jitterR,
      );
      const pos = anchor.pos.clone().add(offset);
      if (pos.y < 2.65) pos.y = 2.65 + (2.65 - pos.y) * 0.34;

      const relFromCrown = pos.clone().sub(crownCenter);
      const radialDist = Math.sqrt(
        relFromCrown.x * relFromCrown.x + relFromCrown.z * relFromCrown.z + relFromCrown.y * relFromCrown.y * 1.15,
      );
      const radialNorm = THREE.MathUtils.clamp(radialDist / maxCrownRadius, 0, 1);
      const heightNorm = THREE.MathUtils.clamp((pos.y - 2.6) / 6.2, 0, 1);

      const outwardDir = relFromCrown.clone().normalize().lerp(anchor.padNormal, 0.42).normalize();
      const q = new THREE.Quaternion().setFromUnitVectors(_up, outwardDir);
      const spin = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(rng.range(-0.52, 0.52), rng.range(0, Math.PI * 2), rng.range(-0.52, 0.52)),
      );
      q.multiply(spin);

      const baseScale =
        anchor.order === 2 ? rng.range(0.76, 1.02) : anchor.order === 3 ? rng.range(0.68, 0.96) : rng.range(0.60, 0.88);
      const scale = new THREE.Vector3(
        baseScale * rng.range(0.92, 1.12),
        baseScale * rng.range(0.86, 1.08),
        baseScale * rng.range(0.92, 1.12),
      );

      const sunExposure = THREE.MathUtils.clamp(radialNorm * 0.58 + heightNorm * 0.42, 0, 1);
      const col = new THREE.Color();
      if (sunExposure < 0.44) {
        col.copy(shadeRose).lerp(midBlush, sunExposure / 0.44);
      } else {
        col.copy(midBlush).lerp(sunlitBlossom, (sunExposure - 0.44) / 0.56);
      }
      if (rng.next() > 0.65) {
        col.lerp(pearlWhiteTip, rng.range(0.18, 0.42));
      }
      col.offsetHSL(rng.range(-0.015, 0.015), rng.range(-0.04, 0.04), rng.range(-0.03, 0.03));

      blossomInstances.push({
        position: pos,
        quaternion: q,
        scale,
        color: col,
        radialNorm,
        heightNorm,
        phase: rng.range(0, Math.PI * 2),
        translucency: THREE.MathUtils.clamp(0.46 + sunExposure * 0.54, 0.35, 1.0),
      });

      if (anchor.order >= 3 && (radialNorm > 0.56 || (radialNorm > 0.34 && rng.next() > 0.48))) {
        const hTheta = rng.range(0, Math.PI * 2);
        const hJitter = rng.range(0.08, 0.28);
        const hPos = pos
          .clone()
          .add(new THREE.Vector3(Math.cos(hTheta) * hJitter, rng.range(-0.04, 0.16), Math.sin(hTheta) * hJitter));
        if (hPos.y < 2.75) hPos.y = 2.75;
        const flowerDir = hPos
          .clone()
          .sub(crownCenter)
          .normalize()
          .lerp(new THREE.Vector3(rng.signed() * 0.4, rng.range(0.25, 0.85), rng.signed() * 0.4), 0.45)
          .normalize();
        const hq = new THREE.Quaternion().setFromUnitVectors(_up, flowerDir);
        hq.multiply(new THREE.Quaternion().setFromAxisAngle(_up, rng.range(0, Math.PI * 2)));
        const fSize = rng.range(0.085, 0.128);
        heroBlossomInstances.push({
          position: hPos,
          quaternion: hq,
          scale: new THREE.Vector3(fSize, fSize, fSize),
          color: new THREE.Color(0xf6dae4).lerp(pearlWhiteTip, sunExposure * 0.45),
          radialNorm,
          heightNorm,
          phase: rng.range(0, Math.PI * 2),
          translucency: THREE.MathUtils.clamp(0.58 + sunExposure * 0.42, 0.48, 1.0),
        });
      }
    }
  }

  for (let b = 0; b < budAnchors.length; b++) {
    const ba = budAnchors[b];
    const radialVec = ba.pos.clone().sub(crownCenter);
    const radialNorm = THREE.MathUtils.clamp(radialVec.length() / maxCrownRadius, 0, 1);
    const heightNorm = THREE.MathUtils.clamp((ba.pos.y - 2.6) / 6.2, 0, 1);
    const budDir = ba.dir
      .clone()
      .add(new THREE.Vector3(rng.signed() * 0.35, rng.range(0.15, 0.55), rng.signed() * 0.35))
      .normalize();
    const bq = new THREE.Quaternion().setFromUnitVectors(_up, budDir);
    bq.multiply(new THREE.Quaternion().setFromAxisAngle(_up, rng.range(0, Math.PI * 2)));
    const bScale = rng.range(0.055, 0.092);
    const budColor = new THREE.Color(0xd86284).offsetHSL(
      rng.range(-0.02, 0.02),
      rng.range(-0.08, 0.08),
      rng.range(-0.06, 0.08),
    );
    budInstances.push({
      position: ba.pos.clone(),
      quaternion: bq,
      scale: new THREE.Vector3(bScale, bScale, bScale),
      color: budColor,
      radialNorm,
      heightNorm,
      phase: rng.range(0, Math.PI * 2),
      translucency: 0.72,
    });
  }

  const driftingPetals: PetalDriftData[] = [];
  const pBlush = new THREE.Color(0xffc0d8);
  const pIvory = new THREE.Color(0xfff0f6);
  const pRose = new THREE.Color(0xf28ab0);
  for (let p = 0; p < 140; p++) {
    const r = rng.range(0.6, 3.8);
    const a = rng.range(0, Math.PI * 2);
    const pCol = new THREE.Color().copy(pBlush);
    const pick = rng.next();
    if (pick > 0.65) pCol.lerp(pIvory, rng.range(0.35, 0.8));
    else if (pick < 0.25) pCol.lerp(pRose, rng.range(0.25, 0.65));

    driftingPetals.push({
      origin: new THREE.Vector3(Math.cos(a) * r - 0.35, rng.range(0.7, 5.9), Math.sin(a) * r + 0.1),
      phase: rng.range(0, Math.PI * 2),
      speed: rng.range(0.22, 0.46),
      swayAmp: rng.range(0.2, 0.48),
      scale: rng.range(0.036, 0.064),
      color: pCol,
    });
  }

  return {
    trunkGeometry,
    boughsGeometry: safeMerge(boughGeos),
    twigsGeometry: safeMerge(twigGeos),
    peelingBarkGeometry: buildPeelingBarkStrips(rng, trunkCurve, trunkBaseR, trunkTipR, primaryCurves),
    mossGeometry: buildSakuraCollarMoss(rng, trunkCurve, saddleAnchors),
    blossomInstances,
    heroBlossomInstances,
    budInstances,
    driftingPetals,
    bounds: {
      height: 8.8,
      crownRadius: maxCrownRadius,
    },
  };
}

const PETAL_VERTS_UV: readonly [number, number][] = [
  [0.5, 0.52],
  [0.5, 0.02],
  [0.96, 0.36],
  [0.96, 0.76],
  [0.74, 0.98],
  [0.26, 0.98],
  [0.04, 0.76],
  [0.04, 0.36],
];
const PETAL_INDICES = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 6, 0, 6, 7, 0, 7, 1];

// Sleek 3-triangle cupped petal used on dense 5-flower umbels (texture alpha carves the petal notch cleanly)
const UMB_PETAL_VERTS_UV: readonly [number, number][] = [
  [0.5, 0.08],
  [0.95, 0.48],
  [0.76, 0.98],
  [0.24, 0.98],
  [0.05, 0.48],
];
const UMB_PETAL_INDICES = [0, 1, 2, 0, 2, 3, 0, 3, 4];

/**
 * Helper: appends a sculpted 3D 5-petal Japanese cherry blossom (contoured cupped petals +
 * crimson floral calyx + golden-anthered stamens) transformed by (pos, quat, scale) and vertex AO tint.
 */
function append3DFlowerToParts(
  parts: THREE.BufferGeometry[],
  pos: THREE.Vector3,
  quat: THREE.Quaternion,
  scale: number,
  aoShade: number,
  stamenCount = 6,
  detailedStamens = true,
  detailedFlower = true,
) {
  const mat = new THREE.Matrix4().compose(pos, quat, new THREE.Vector3(scale, scale, scale));
  const petalVerts = detailedFlower ? PETAL_VERTS_UV : UMB_PETAL_VERTS_UV;
  const petalIdx = detailedFlower ? PETAL_INDICES : UMB_PETAL_INDICES;

  for (let p = 0; p < 5; p++) {
    const phi = (p / 5) * Math.PI * 2;
    const cosP = Math.cos(phi);
    const sinP = Math.sin(phi);

    const positions = new Float32Array(petalVerts.length * 3);
    const uvs = new Float32Array(petalVerts.length * 2);
    const cols = new Float32Array(petalVerts.length * 3);
    const pAttr = new Float32Array(petalVerts.length);

    for (let i = 0; i < petalVerts.length; i++) {
      const [uNorm, v] = petalVerts[i];
      const u = uNorm - 0.5;
      const x = u * 0.86;
      const y = v * 0.98;
      const cupY = u * u * 0.24 + Math.pow(v, 1.25) * 0.24 - Math.pow(v, 2.3) * 0.08;
      const overlap = (p % 2 === 0 ? 0.032 : -0.018) * v;
      const rOut = y + 0.015;
      positions[i * 3] = cosP * rOut - sinP * x;
      positions[i * 3 + 1] = cupY + overlap + 0.04;
      positions[i * 3 + 2] = sinP * rOut + cosP * x;
      uvs[i * 2] = uNorm;
      uvs[i * 2 + 1] = v;
      const shade = aoShade * THREE.MathUtils.lerp(0.92, 1.02, v);
      cols[i * 3] = shade;
      cols[i * 3 + 1] = shade;
      cols[i * 3 + 2] = shade;
      pAttr[i] = 0.0;
    }

    const petal = new THREE.BufferGeometry();
    petal.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    petal.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    petal.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    petal.setAttribute('aPetalPart', new THREE.BufferAttribute(pAttr, 1));
    petal.setIndex(petalIdx);
    petal.applyMatrix4(mat);
    petal.computeVertexNormals();
    parts.push(petal);
  }

  if (detailedFlower) {
    const calyx = new THREE.CylinderGeometry(0.085, 0.032, 0.16, 4, 1, true);
    calyx.translate(0, -0.05, 0);
    const cPos = calyx.attributes.position;
    const cUv = calyx.attributes.uv;
    const cCols = new Float32Array(cPos.count * 3);
    const cPart = new Float32Array(cPos.count);
    for (let i = 0; i < cPos.count; i++) {
      const frac = THREE.MathUtils.clamp((cPos.getY(i) + 0.13) / 0.16, 0, 1);
      cUv.setXY(i, 0.5, 0.45);
      cCols[i * 3] = THREE.MathUtils.lerp(0.44, 0.72, frac) * aoShade;
      cCols[i * 3 + 1] = THREE.MathUtils.lerp(0.14, 0.22, frac) * aoShade;
      cCols[i * 3 + 2] = THREE.MathUtils.lerp(0.24, 0.36, frac) * aoShade;
      cPart[i] = 1.0;
    }
    calyx.applyMatrix4(mat);
    calyx.setAttribute('color', new THREE.BufferAttribute(cCols, 3));
    calyx.setAttribute('aPetalPart', new THREE.BufferAttribute(cPart, 1));
    calyx.computeVertexNormals();
    parts.push(calyx);

    const throat = new THREE.CylinderGeometry(0.008, 0.064, 0.032, 4, 1, true);
    throat.translate(0, 0.044, 0);
    const tPos = throat.attributes.position;
    const tUv = throat.attributes.uv;
    const tCols = new Float32Array(tPos.count * 3);
    const tPart = new Float32Array(tPos.count);
    for (let i = 0; i < tPos.count; i++) {
      tUv.setXY(i, 0.5, 0.45);
      tCols[i * 3] = 0.78 * aoShade;
      tCols[i * 3 + 1] = 0.26 * aoShade;
      tCols[i * 3 + 2] = 0.42 * aoShade;
      tPart[i] = 1.0;
    }
    throat.applyMatrix4(mat);
    throat.setAttribute('color', new THREE.BufferAttribute(tCols, 3));
    throat.setAttribute('aPetalPart', new THREE.BufferAttribute(tPart, 1));
    throat.computeVertexNormals();
    parts.push(throat);
  } else {
    // Compact crimson floral cup + calyx cone (3 tris instead of 12)
    const cup = new THREE.ConeGeometry(0.088, 0.16, 3, 1, true);
    cup.rotateX(Math.PI);
    cup.translate(0, 0.01, 0);
    const cPos = cup.attributes.position;
    const cUv = cup.attributes.uv;
    const cCols = new Float32Array(cPos.count * 3);
    const cPart = new Float32Array(cPos.count);
    for (let i = 0; i < cPos.count; i++) {
      const frac = THREE.MathUtils.clamp((cPos.getY(i) + 0.07) / 0.16, 0, 1);
      cUv.setXY(i, 0.5, 0.45);
      cCols[i * 3] = THREE.MathUtils.lerp(0.46, 0.78, frac) * aoShade;
      cCols[i * 3 + 1] = THREE.MathUtils.lerp(0.14, 0.26, frac) * aoShade;
      cCols[i * 3 + 2] = THREE.MathUtils.lerp(0.24, 0.42, frac) * aoShade;
      cPart[i] = 1.0;
    }
    cup.applyMatrix4(mat);
    cup.setAttribute('color', new THREE.BufferAttribute(cCols, 3));
    cup.setAttribute('aPetalPart', new THREE.BufferAttribute(cPart, 1));
    cup.computeVertexNormals();
    parts.push(cup);
  }

  const sPos: number[] = [];
  const sCols: number[] = [];
  const sUvs: number[] = [];
  const sPart: number[] = [];
  const count = detailedStamens ? stamenCount : Math.min(2, stamenCount);
  for (let s = 0; s < count; s++) {
    const sa = (s / count) * Math.PI * 2 + 0.18;
    const cosS = Math.cos(sa);
    const sinS = Math.sin(sa);
    const perpX = -sinS;
    const perpZ = cosS;
    const reach = s % 2 === 0 ? 0.29 : 0.21;
    const h = s % 2 === 0 ? 0.34 : 0.28;
    const halfW = detailedStamens ? 0.008 : 0.015;
    sPos.push(
      cosS * 0.02 + perpX * halfW,
      0.06,
      sinS * 0.02 + perpZ * halfW,
      cosS * 0.02 - perpX * halfW,
      0.06,
      sinS * 0.02 - perpZ * halfW,
      cosS * reach,
      h,
      sinS * reach,
    );
    sCols.push(0.95, 0.62, 0.72, 0.95, 0.62, 0.72, 1.0, 0.84, 0.28);
    sUvs.push(0.5, 0.42, 0.5, 0.42, 0.5, detailedStamens ? 0.46 : 0.74);
    sPart.push(2.0, 2.0, 2.0);

    if (detailedStamens) {
      const ax = cosS * reach;
      const ay = h;
      const az = sinS * reach;
      const aw = 0.024;
      const ah = 0.02;
      sPos.push(
        ax - perpX * aw, ay, az - perpZ * aw,
        ax + perpX * aw, ay, az + perpZ * aw,
        ax + cosS * 0.01, ay + ah, az + sinS * 0.01,
      );
      for (let k = 0; k < 3; k++) {
        sCols.push(1.0, 0.84, 0.26);
        sUvs.push(0.5, 0.75);
        sPart.push(2.0);
      }
    }
  }
  const stamenGeo = new THREE.BufferGeometry();
  stamenGeo.setAttribute('position', new THREE.Float32BufferAttribute(sPos, 3));
  stamenGeo.setAttribute('color', new THREE.Float32BufferAttribute(sCols, 3));
  stamenGeo.setAttribute('uv', new THREE.Float32BufferAttribute(sUvs, 2));
  stamenGeo.setAttribute('aPetalPart', new THREE.Float32BufferAttribute(sPart, 1));
  stamenGeo.applyMatrix4(mat);
  stamenGeo.computeVertexNormals();
  parts.push(stamenGeo);
}

/**
 * Builds a volumetric 3-plane crossed & arched botanical Sakura blossom spray cluster
 * with spherically blended normals for realistic 3D self-occlusion and silhouette depth.
 */
export function createSakuraUmbel3DGeometry(): THREE.BufferGeometry {
  const planes: THREE.BufferGeometry[] = [];
  const configs = [
    { rotY: 0, rotX: 0.28, rotZ: 0.08, scale: 1.0, offsetY: 0 },
    { rotY: (Math.PI * 2) / 3, rotX: -0.32, rotZ: 0.16, scale: 0.94, offsetY: 0.05 },
    { rotY: (Math.PI * 4) / 3, rotX: 0.30, rotZ: -0.16, scale: 0.90, offsetY: 0.10 },
  ];

  const center = new THREE.Vector3(0, 0.48, 0);
  const vPos = new THREE.Vector3();
  const vNorm = new THREE.Vector3();
  const vOut = new THREE.Vector3();

  for (const cfg of configs) {
    const p = new THREE.PlaneGeometry(1.06 * cfg.scale, 1.08 * cfg.scale, 1, 2);
    p.translate(0, 0.52 * cfg.scale, 0);
    const pos = p.attributes.position;
    const uv = p.attributes.uv;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      const y = pos.getY(i);
      let uRaw = uv.getX(i);
      const v = uv.getY(i);
      if (v < 0.05) {
        x *= 0.44;
        uRaw = THREE.MathUtils.lerp(0.28, 0.72, uRaw);
        uv.setX(i, uRaw);
      }
      const u = uRaw - 0.5;
      const cup = -(u * u) * 0.24;
      const arch = -Math.pow(v, 1.7) * 0.20;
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
    const cols = new Float32Array(pPos.count * 3);
    const pPart = new Float32Array(pPos.count);
    for (let i = 0; i < pPos.count; i++) {
      vPos.fromBufferAttribute(pPos, i);
      vNorm.fromBufferAttribute(pNorm, i);
      vOut.subVectors(vPos, center).normalize();
      vNorm.lerp(vOut, 0.40).normalize();
      pNorm.setXYZ(i, vNorm.x, vNorm.y, vNorm.z);
      cols[i * 3] = 1.0;
      cols[i * 3 + 1] = 1.0;
      cols[i * 3 + 2] = 1.0;
      pPart[i] = 0.0;
    }
    p.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    p.setAttribute('aPetalPart', new THREE.BufferAttribute(pPart, 1));
    planes.push(p);
  }

  return safeMerge(planes);
}

/**
 * Builds a single high-detail showcase 3D Sakura corolla (curved petals + crimson calyx + golden stamens).
 */
export function createHeroBlossom3DGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  append3DFlowerToParts(parts, new THREE.Vector3(0, 0, 0), new THREE.Quaternion(), 1.0, 1.0, 5, true);
  return safeMerge(parts);
}

/**
 * Builds a plump 3D cherry flower bud cluster with bronze-crimson scales and emerging green leaf tip.
 */
export function createSakuraBudGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];

  const bud = new THREE.ConeGeometry(0.32, 0.88, 4, 1);
  bud.translate(0, 0.44, 0);
  const bPos = bud.attributes.position;
  const bColors = new Float32Array(bPos.count * 3);
  for (let i = 0; i < bPos.count; i++) {
    const y = bPos.getY(i);
    const frac = THREE.MathUtils.clamp(y / 0.88, 0, 1);
    const bulge = 1 + Math.sin(frac * Math.PI) * 0.42;
    bPos.setX(i, bPos.getX(i) * bulge);
    bPos.setZ(i, bPos.getZ(i) * bulge);
    bColors[i * 3] = THREE.MathUtils.lerp(0.45, 0.98, frac);
    bColors[i * 3 + 1] = THREE.MathUtils.lerp(0.16, 0.72, frac);
    bColors[i * 3 + 2] = THREE.MathUtils.lerp(0.24, 0.82, frac);
  }
  bud.setAttribute('color', new THREE.BufferAttribute(bColors, 3));
  bud.computeVertexNormals();
  parts.push(bud);

  const leaf = new THREE.ConeGeometry(0.18, 0.78, 3, 1);
  leaf.scale(1.15, 1.0, 0.25);
  leaf.rotateZ(-0.42);
  leaf.translate(0.24, 0.4, 0.05);
  const lPos = leaf.attributes.position;
  const lColors = new Float32Array(lPos.count * 3);
  for (let i = 0; i < lPos.count; i++) {
    lColors[i * 3] = 0.48;
    lColors[i * 3 + 1] = 0.56;
    lColors[i * 3 + 2] = 0.24;
  }
  leaf.setAttribute('color', new THREE.BufferAttribute(lColors, 3));
  leaf.computeVertexNormals();
  parts.push(leaf);

  return safeMerge(parts);
}

export function createSinglePetalGeometry(): THREE.BufferGeometry {
  const geo = new THREE.PlaneGeometry(0.92, 1.0, 2, 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    pos.setZ(i, -(x * x) * 0.42 - y * y * 0.2);
  }
  geo.computeVertexNormals();
  return geo;
}

export function createSakuraMaterials(
  sakuraTextures: SakuraTextureSuite,
  mossAlbedo: THREE.Texture,
  mossNormal: THREE.Texture,
  sunDirection: THREE.Vector3,
  alphaToCoverage = true,
  envUniforms?: TreeEnvUniforms,
): SakuraMaterials {
  const shared = envUniforms ?? createDefaultTreeEnvUniforms(sunDirection);

  const sakuraBarkMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: sakuraTextures.sakuraBarkAlbedo,
    normalMap: sakuraTextures.sakuraBarkNormal,
    normalScale: new THREE.Vector2(2.65, 2.65),
    roughnessMap: sakuraTextures.sakuraBarkRoughness,
    roughness: 1.0,
    metalness: 0.0,
    aoMap: sakuraTextures.sakuraBarkAo,
    aoMapIntensity: 1.25,
    vertexColors: true,
    envMapIntensity: 0.68,
    fog: false,
  });

  sakuraBarkMaterial.onBeforeCompile = (shader) => {
    shader.uniforms.uMossAlbedo = { value: mossAlbedo };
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
        varying float vSakuraMoss;
        varying float vSakuraLocalY;
        varying vec3 vSakuraWorldPos;
        varying vec3 vEnvWorldPos;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vSakuraMoss = aMoss;
        vSakuraLocalY = transformed.y;
        vec4 sWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          sWp = instanceMatrix * sWp;
        #endif
        sWp = modelMatrix * sWp;
        vSakuraWorldPos = sWp.xyz;
        vEnvWorldPos = sWp.xyz;`,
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
        varying float vSakuraMoss;
        varying float vSakuraLocalY;
        varying vec3 vSakuraWorldPos;
        varying vec3 vEnvWorldPos;

        float sakuraHash3(vec3 p) {
          p = fract(p * 0.3183099 + vec3(0.11, 0.17, 0.23));
          p *= 17.0;
          return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
        }

        float sakuraNoise3(vec3 x) {
          vec3 i = floor(x);
          vec3 f = fract(x);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(sakuraHash3(i + vec3(0.0,0.0,0.0)), sakuraHash3(i + vec3(1.0,0.0,0.0)), f.x),
                mix(sakuraHash3(i + vec3(0.0,1.0,0.0)), sakuraHash3(i + vec3(1.0,1.0,0.0)), f.x), f.y),
            mix(mix(sakuraHash3(i + vec3(0.0,0.0,1.0)), sakuraHash3(i + vec3(1.0,0.0,1.0)), f.x),
                mix(sakuraHash3(i + vec3(0.0,1.0,1.0)), sakuraHash3(i + vec3(1.0,1.0,1.0)), f.x), f.y), f.z);
        }`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        float _sakuraDist = length(vSakuraWorldPos - uCamPos);
        float _barkGrain = 0.5;
        float _lichenMask = 0.0;
        if (_sakuraDist < 34.0) {
          _barkGrain = sakuraNoise3(vSakuraWorldPos * vec3(24.0, 46.0, 24.0));
          diffuseColor.rgb *= (0.85 + _barkGrain * 0.28);
          float _lichenPatch = sakuraNoise3(vSakuraWorldPos * 3.8 + vec3(4.1, 1.7, 8.3));
          float _lichenMicro = sakuraNoise3(vSakuraWorldPos * 19.0);
          _lichenMask = smoothstep(0.66, 0.84, _lichenPatch + (_lichenMicro - 0.5) * 0.28)
                            * smoothstep(0.5, 1.4, vSakuraLocalY);
          vec3 _lichenCol = mix(vec3(0.49, 0.53, 0.45), vec3(0.62, 0.60, 0.42), _lichenMicro);
          diffuseColor.rgb = mix(diffuseColor.rgb, _lichenCol, _lichenMask * 0.55);
        }
        float _mossMask = 0.0;
        if (vSakuraMoss > 0.04) {
          _mossMask = smoothstep(0.46, 0.86, vSakuraMoss + (_barkGrain - 0.5) * 0.3);
          if (_mossMask > 0.01) {
            vec2 mossUv = vSakuraWorldPos.xz * 1.25 + vSakuraWorldPos.xy * 0.45;
            vec3 mossCol = texture2D(uMossAlbedo, mossUv).rgb;
            diffuseColor.rgb = mix(diffuseColor.rgb, mossCol * 0.86, _mossMask * 0.8);
          }
        }
        float _dampBase = 1.0 - smoothstep(0.0, 0.78, vSakuraLocalY);
        diffuseColor.rgb *= mix(1.0, 0.56, _dampBase * 0.68);`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor + (_barkGrain - 0.5) * 0.1, 0.34, 1.0);
        roughnessFactor = mix(roughnessFactor, 0.94, _lichenMask * 0.7);
        roughnessFactor = mix(roughnessFactor, 0.97, _mossMask * 0.88);
        roughnessFactor = mix(roughnessFactor, max(0.38, roughnessFactor * 0.7), _dampBase * (1.0 - _mossMask));`,
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        reflectedLight.indirectDiffuse += mix(uHazeHorizon, uHazeZenith, 0.44) * diffuseColor.rgb * 0.14;`,
      )
      .replace('#include <fog_fragment>', TREE_AERIAL_FOG_FRAGMENT_GLSL);
  };
  sakuraBarkMaterial.customProgramCacheKey = () => 'aaa-sakura-bark-inst-v4';

  const sakuraPeelMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: sakuraTextures.sakuraBarkAlbedo,
    normalMap: sakuraTextures.sakuraBarkNormal,
    normalScale: new THREE.Vector2(1.4, 1.4),
    roughness: 0.68,
    metalness: 0.0,
    vertexColors: true,
    side: THREE.DoubleSide,
    envMapIntensity: 0.48,
    fog: false,
  });
  applyTreeAerialFog(sakuraPeelMaterial, shared, 'aaa-sakura-peel-inst-v1', true);

  const sakuraTwigMaterial = new THREE.MeshStandardMaterial({
    color: 0x6c4c4a,
    map: sakuraTextures.sakuraBarkAlbedo,
    normalMap: sakuraTextures.sakuraBarkNormal,
    normalScale: new THREE.Vector2(1.05, 1.05),
    roughness: 0.78,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.24,
    fog: false,
  });
  applyTreeAerialFog(sakuraTwigMaterial, shared, 'aaa-sakura-twig-inst-v1', true);

  const apply3DBlossomShader = (mat: THREE.MeshStandardMaterial, key: string, useSprayTextures: boolean) => {
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uTime = shared.uTime;
      shader.uniforms.uSunDir = shared.uSunDir;
      shader.uniforms.uSunColor = shared.uSunColor;
      shader.uniforms.uHazeHorizon = shared.uHazeHorizon;
      shader.uniforms.uHazeZenith = shared.uHazeZenith;
      shader.uniforms.uCamPos = shared.uCamPos;
      if (useSprayTextures) {
        shader.uniforms.uTranslucencyMap = { value: sakuraTextures.sakuraBlossomTranslucency };
      }

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute vec4 aLeafData;
          attribute float aPetalPart;
          uniform float uTime;
          uniform vec3 uSunDir;
          varying vec4 vLeafData;
          varying float vPetalPart;
          varying vec2 vPetalUv;
          varying vec3 vPartColor;
          varying vec3 vSunViewDir;
          varying float vCrownAo;
          varying vec3 vEnvWorldPos;`,
        )
        .replace(
          '#include <beginnormal_vertex>',
          `#include <beginnormal_vertex>
          float isPetalN = 1.0 - step(0.5, aPetalPart);
          vec3 petalCrownDir = normalize(vec3(position.x, max(0.08, position.y - 0.25) + aLeafData.y * 0.45, position.z) + vec3(0.0, 0.55, 0.0));
          objectNormal = normalize(mix(objectNormal, petalCrownDir, 0.34 * isPetalN));`,
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vLeafData = aLeafData;
          vPetalPart = aPetalPart;
          vPetalUv = uv;
          vPartColor = color;
          vSunViewDir = normalize((viewMatrix * vec4(uSunDir, 0.0)).xyz);
          float exposure = clamp(aLeafData.x * 0.62 + aLeafData.y * 0.38, 0.0, 1.0);
          vCrownAo = mix(0.11, 1.00, pow(exposure, 1.32));
          float flex = smoothstep(0.05, 1.0, uv.y) * (1.0 - step(0.5, aPetalPart));
          float phase = aLeafData.z + position.x * 1.8;
          float gust = sin(uTime * 1.35 + phase) * 0.036;
          float flutter = cos(uTime * 3.4 + phase * 2.2 + uv.x * 4.0) * 0.012;
          transformed.x += (gust + flutter) * flex * (0.45 + aLeafData.x * 0.65);
          transformed.z += (cos(uTime * 1.1 + phase * 1.3) * 0.026 + flutter * 0.55) * flex * (0.45 + aLeafData.x * 0.65);
          transformed.y += sin(uTime * 2.1 + phase) * 0.012 * flex;
          vec4 bWp = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            bWp = instanceMatrix * bWp;
          #endif
          vEnvWorldPos = (modelMatrix * bWp).xyz;`,
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          ${useSprayTextures ? 'uniform sampler2D uTranslucencyMap;' : ''}
          uniform vec3 uSunDir;
          uniform vec3 uSunColor;
          uniform vec3 uHazeHorizon;
          uniform vec3 uHazeZenith;
          uniform vec3 uCamPos;
          varying vec4 vLeafData;
          varying float vPetalPart;
          varying vec2 vPetalUv;
          varying vec3 vPartColor;
          varying vec3 vSunViewDir;
          varying float vCrownAo;
          varying vec3 vEnvWorldPos;`,
        )
        .replace(
          '#include <map_fragment>',
          `#ifdef USE_MAP
            vec4 sampledDiffuseColor = texture2D( map, vMapUv, -0.55 );
            float _sakuraMipStep = max(length(dFdx(vMapUv)), length(dFdy(vMapUv)));
            float _sakuraMipGain = 1.0 + clamp(_sakuraMipStep * 28.0, 0.0, 0.18);
            float _sakuraRawA = clamp(sampledDiffuseColor.a * _sakuraMipGain, 0.0, 1.0);
            ${
              alphaToCoverage
                ? `float _sakuraAfw = max(fwidth(_sakuraRawA), 0.0001);
            sampledDiffuseColor.a = clamp((_sakuraRawA - 0.45) / _sakuraAfw + 0.5, 0.0, 1.0);`
                : `sampledDiffuseColor.a = _sakuraRawA;`
            }
            if (vPetalPart < 0.5) {
              diffuseColor *= sampledDiffuseColor;
            } else {
              diffuseColor.a *= sampledDiffuseColor.a;
            }
          #endif`,
        )
        .replace(
          '#include <normal_fragment_maps>',
          useSprayTextures
            ? `if (_blossomDist < 42.0) {
            #ifdef USE_NORMALMAP_TANGENTSPACE
              vec3 mapN = texture2D( normalMap, vNormalMapUv, -0.5 ).xyz * 2.0 - 1.0;
              mapN.xy *= normalScale;
              normal = normalize( tbn * mapN );
            #endif
            normal = normalize(mix(normal * faceDirection, normalize(vNormal), 0.18));
          } else {
            normal = normalize(vNormal);
          }`
            : `normal = normalize(vNormal * faceDirection);`,
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          ${useSprayTextures ? 'float _blossomDist = length(vEnvWorldPos - uCamPos);' : ''}
          if (vPetalPart < 0.5) {
            vec3 _sakuraTintVar = mix(vec3(0.95, 0.88, 0.94), vec3(1.06, 0.98, 0.97), fract(vLeafData.z * 6.31));
            diffuseColor.rgb *= vCrownAo * _sakuraTintVar;
          } else if (vPetalPart < 1.5) {
            diffuseColor.rgb = vPartColor * mix(0.68, 1.02, vCrownAo);
          } else if (vPetalPart < 2.5) {
            diffuseColor.rgb = mix(vec3(0.95, 0.62, 0.72), vec3(1.0, 0.86, 0.28), smoothstep(0.52, 0.68, vPetalUv.y));
          } else {
            diffuseColor.rgb = vPartColor * mix(0.70, 1.02, vCrownAo);
          }`,
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          float isPetal = 1.0 - step(0.5, vPetalPart);
          ${
            useSprayTextures
              ? 'float petalThinness = (_blossomDist < 38.0 ? texture2D(uTranslucencyMap, vMapUv).r : 0.48) * isPetal;'
              : 'float petalThinness = smoothstep(0.1, 0.95, vPetalUv.y) * isPetal;'
          }
          vec3 bvDir = normalize(vViewPosition);
          vec3 bsDir = normalize(vSunViewDir);
          float bDot = saturate(dot(bvDir, -bsDir + normal * 0.36));
          float bBack = bDot * bDot * sqrt(bDot + 0.0001);
          float bWrap = saturate(dot(normal, bsDir) * 0.5 + 0.5);
          vec3 bGlow = diffuseColor.rgb * vec3(1.08, 0.76, 0.86) * uSunColor;
          reflectedLight.directDiffuse += bGlow * petalThinness * vLeafData.w * (bBack * 0.34 + bWrap * 0.09);
          reflectedLight.indirectDiffuse += mix(uHazeHorizon, vec3(0.94, 0.76, 0.85), 0.45) * diffuseColor.rgb * 0.052 * (0.16 + 0.84 * vCrownAo) * isPetal;
          ${
            useSprayTextures
              ? `if (_blossomDist < 42.0) {
            float bf1 = 1.0 - saturate(abs(dot(bvDir, normal)));
            float bf2 = bf1 * bf1;
            float petalFresnel = bf2 * bf2;
            float sunPetals = pow(saturate(dot(normal, normalize(bvDir + bsDir))), 18.0);
            reflectedLight.indirectSpecular += vec3(0.46, 0.34, 0.40) * (sunPetals * 0.09 + petalFresnel * 0.045) * vCrownAo * isPetal;
          }`
              : `float rimDot = 1.0 - abs(dot(normal, bvDir));
          float bRim = rimDot * rimDot * sqrt(rimDot + 0.0001) * isPetal;
          reflectedLight.directSpecular += vec3(0.16, 0.11, 0.14) * bRim * vCrownAo;`
          }`,
        )
        .replace('#include <fog_fragment>', TREE_AERIAL_FOG_FRAGMENT_GLSL);
    };
    mat.customProgramCacheKey = () => `${key}-v7`;
  };

  const sakuraBlossomMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: sakuraTextures.sakuraBlossomAlbedo,
    normalMap: sakuraTextures.sakuraBlossomNormal,
    normalScale: new THREE.Vector2(1.55, 1.55),
    alphaTest: alphaToCoverage ? 0.24 : 0.44,
    alphaToCoverage,
    roughness: 0.68,
    metalness: 0.0,
    vertexColors: true,
    side: THREE.DoubleSide,
    envMapIntensity: 0.18,
    fog: false,
  });
  apply3DBlossomShader(sakuraBlossomMaterial, `aaa-sakura-umbel3d-inst-v3-${alphaToCoverage ? 1 : 0}`, true);

  const sakuraHeroBlossomMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: sakuraTextures.sakuraPetalAlbedo,
    alphaTest: alphaToCoverage ? 0.24 : 0.46,
    alphaToCoverage,
    roughness: 0.66,
    metalness: 0.0,
    vertexColors: true,
    side: THREE.DoubleSide,
    envMapIntensity: 0.20,
    fog: false,
  });
  apply3DBlossomShader(sakuraHeroBlossomMaterial, `aaa-sakura-hero3d-inst-v2-${alphaToCoverage ? 1 : 0}`, false);

  const sakuraBudMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.68,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.32,
    fog: false,
  });
  applyTreeAerialFog(sakuraBudMaterial, shared, 'aaa-sakura-bud-inst-v1');

  const sakuraMossMaterial = new THREE.MeshPhysicalMaterial({
    color: 0x729058,
    map: mossAlbedo,
    normalMap: mossNormal,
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
  applyTreeAerialFog(sakuraMossMaterial, shared, 'aaa-sakura-moss-inst-v1');

  const petalMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: sakuraTextures.sakuraPetalAlbedo,
    alphaTest: 0.44,
    roughness: 0.7,
    metalness: 0.0,
    side: THREE.DoubleSide,
    envMapIntensity: 0.24,
    fog: false,
  });

  petalMaterial.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = shared.uTime;
    shader.uniforms.uSunDir = shared.uSunDir;
    shader.uniforms.uSunColor = shared.uSunColor;
    shader.uniforms.uHazeHorizon = shared.uHazeHorizon;
    shader.uniforms.uHazeZenith = shared.uHazeZenith;
    shader.uniforms.uCamPos = shared.uCamPos;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute vec4 aPetalDrift;
        uniform float uTime;
        uniform vec3 uSunDir;
        varying vec3 vPetalSunDir;
        varying vec3 vEnvWorldPos;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vPetalSunDir = normalize((viewMatrix * vec4(uSunDir, 0.0)).xyz);
        float t = uTime * aPetalDrift.y + aPetalDrift.x;
        float cycle = fract(t * 0.14);
        float yDrop = -cycle * 3.4;
        float ang = t * 1.9 + aPetalDrift.x * 2.0;
        float tilt = sin(t * 2.5) * 0.75;
        float cA = cos(ang); float sA = sin(ang);
        float cT = cos(tilt); float sT = sin(tilt);
        vec3 pTilt = vec3(transformed.x, transformed.y * cT - transformed.z * sT, transformed.y * sT + transformed.z * cT);
        vec3 pRot = vec3(
          pTilt.x * cA - pTilt.z * sA,
          pTilt.y,
          pTilt.x * sA + pTilt.z * cA
        );
        transformed = pRot;
        transformed.x += sin(t * 1.4) * aPetalDrift.z;
        transformed.z += cos(t * 1.15) * aPetalDrift.z;
        transformed.y += yDrop;
        vec4 pWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          pWp = instanceMatrix * pWp;
        #endif
        vEnvWorldPos = (modelMatrix * pWp).xyz;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uHazeHorizon;
        uniform vec3 uHazeZenith;
        uniform vec3 uCamPos;
        varying vec3 vPetalSunDir;
        varying vec3 vEnvWorldPos;`,
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          diffuseColor *= texture2D( map, vMapUv, -0.2 );
        #endif`,
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        vec3 pvDir = normalize(vViewPosition);
        float pDot = saturate(dot(pvDir, -normalize(vPetalSunDir) + normal * 0.35));
        float pBack = pDot * pDot;
        reflectedLight.directDiffuse += diffuseColor.rgb * vec3(1.24, 0.85, 0.96) * (0.28 + pBack * 0.72);
        reflectedLight.indirectDiffuse += diffuseColor.rgb * vec3(0.24, 0.18, 0.22);`,
      )
      .replace('#include <fog_fragment>', TREE_AERIAL_FOG_FRAGMENT_GLSL);
  };
  petalMaterial.customProgramCacheKey = () => 'aaa-sakura-drift-inst-v1';

  return {
    sakuraBarkMaterial,
    sakuraPeelMaterial,
    sakuraTwigMaterial,
    sakuraBlossomMaterial,
    sakuraHeroBlossomMaterial,
    sakuraBudMaterial,
    sakuraMossMaterial,
    petalMaterial,
    updateTime: (elapsedSeconds: number) => {
      shared.uTime.value = elapsedSeconds;
    },
    dispose: () => {
      sakuraBarkMaterial.dispose();
      sakuraPeelMaterial.dispose();
      sakuraTwigMaterial.dispose();
      sakuraBlossomMaterial.dispose();
      sakuraHeroBlossomMaterial.dispose();
      sakuraBudMaterial.dispose();
      sakuraMossMaterial.dispose();
      petalMaterial.dispose();
    },
  };
}
