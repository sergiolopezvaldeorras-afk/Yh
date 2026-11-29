import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { buildSweptBranchGeometry, safeMerge, type FoliageInstanceData } from './oak';
import type { PineTextureSuite } from './pineTextures';
import { fbm3D, SeededRNG } from './rng';
import {
  applyTreeAerialFog,
  createDefaultTreeEnvUniforms,
  TREE_AERIAL_FOG_FRAGMENT_GLSL,
  type TreeEnvUniforms,
} from './shaderUtils';

export const PINE_POSITION = new THREE.Vector3(10.8, 0.0, -3.4);

export interface PineBlueprint {
  trunkGeometry: THREE.BufferGeometry;
  boughsGeometry: THREE.BufferGeometry;
  twigsGeometry: THREE.BufferGeometry;
  conesGeometry: THREE.BufferGeometry;
  mossGeometry: THREE.BufferGeometry;
  needleInstances: FoliageInstanceData[];
  bounds: {
    height: number;
    crownRadius: number;
  };
}

export interface PineMaterials {
  pineBarkMaterial: THREE.MeshStandardMaterial;
  pineTwigMaterial: THREE.MeshStandardMaterial;
  pineNeedleMaterial: THREE.MeshStandardMaterial;
  outerNeedleMaterial: THREE.MeshStandardMaterial;
  pineConeMaterial: THREE.MeshStandardMaterial;
  pineMossMaterial: THREE.MeshPhysicalMaterial;
  updateTime: (elapsedSeconds: number) => void;
  dispose: () => void;
}

const _up = new THREE.Vector3(0, 1, 0);

function buildPineCollarMoss(rng: SeededRNG, trunkCurve: THREE.CatmullRomCurve3): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const anchors = [0.25, 1.12, 2.15, 3.35, 4.45, 5.4];
  const baseCenter = trunkCurve.getPointAt(0.015);
  for (let i = 0; i < anchors.length; i++) {
    const ang = anchors[i] + rng.range(-0.18, 0.18);
    const rad = 0.56 + rng.range(-0.04, 0.06);
    const geo = new THREE.IcosahedronGeometry(rng.range(0.09, 0.16), 1);
    const pos = geo.attributes.position;
    const colors = new Float32Array(pos.count * 3);
    const v = new THREE.Vector3();
    for (let k = 0; k < pos.count; k++) {
      v.fromBufferAttribute(pos, k);
      v.y *= v.y < 0 ? 0.18 : 0.34;
      const n = fbm3D(v.x * 9 + i * 2.9, v.y * 9, v.z * 9 + i * 1.9, 3, 733 + i);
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
    geo.scale(rng.range(0.95, 1.35), rng.range(0.5, 0.78), rng.range(0.95, 1.35));
    geo.translate(
      baseCenter.x + Math.cos(ang) * rad,
      rng.range(0.03, 0.16),
      baseCenter.z + Math.sin(ang) * rad,
    );
    parts.push(geo);
  }
  return safeMerge(parts);
}

function createSinglePineConeGeometry(scaleLen: number, maxRad: number, seed: number): THREE.BufferGeometry {
  const rng = new SeededRNG(seed);
  const profile: THREE.Vector2[] = [];
  const rings = 8;
  for (let i = 0; i <= rings; i++) {
    const t = i / rings;
    const baseEnvelope = Math.sin(Math.pow(t, 0.72) * Math.PI) * maxRad;
    const bractStep = i > 0 && i < rings ? (i % 2 === 0 ? 0.18 : -0.06) * maxRad : 0;
    const r = Math.max(0.001, baseEnvelope + bractStep);
    profile.push(new THREE.Vector2(r, -t * scaleLen));
  }
  const geo = new THREE.LatheGeometry(profile, 6);
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    const t = THREE.MathUtils.clamp(-y / Math.max(scaleLen, 0.01), 0, 1);
    const jitter = rng.range(-0.04, 0.04);
    const shade = THREE.MathUtils.clamp(0.45 + t * 0.44 + jitter, 0.3, 0.96);
    colors[i * 3] = shade;
    colors[i * 3 + 1] = shade * 0.85;
    colors[i * 3 + 2] = shade * 0.7;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates the Old-Growth Mountain Pine blueprint.
 */
export function generatePineBlueprint(seed = 4049): PineBlueprint {
  const rng = new SeededRNG(seed);

  const trunkPoints = [
    new THREE.Vector3(0, 0.0, 0),
    new THREE.Vector3(-0.04, 1.75, 0.03),
    new THREE.Vector3(-0.1, 4.15, 0.07),
    new THREE.Vector3(0.03, 6.85, -0.05),
    new THREE.Vector3(0.12, 9.7, -0.09),
    new THREE.Vector3(0.05, 12.05, 0.02),
    new THREE.Vector3(-0.02, 13.8, 0.04),
  ];
  const trunkCurve = new THREE.CatmullRomCurve3(trunkPoints);

  const trunkGeometry = buildSweptBranchGeometry({
    curve: trunkCurve,
    baseRadius: 0.52,
    tipRadius: 0.055,
    tubularSegments: 30,
    radialSegments: 14,
    fluteLobes: 8,
    fluteStrength: 0.28,
    rootFlare: 0.44,
    collarBoost: 0,
    uvScaleU: 1.85,
    uvScaleV: 2.05,
    baseAo: 0.44,
    tipAo: 0.94,
    twistRate: 0.42,
    barkDisplacement: 0.072,
    mossStrength: 1.05,
    sculptedTrunk: true,
    capBase: true,
    seed: 511,
  });

  const boughGeos: THREE.BufferGeometry[] = [];
  const twigGeos: THREE.BufferGeometry[] = [];
  const coneGeos: THREE.BufferGeometry[] = [];
  const needleAnchors: {
    pos: THREE.Vector3;
    dir: THREE.Vector3;
    tierNorm: number;
    radialDist: number;
    weight: number;
  }[] = [];

  for (let s = 0; s < 6; s++) {
    const tStart = THREE.MathUtils.lerp(0.145, 0.285, s / 5);
    const startPt = trunkCurve.getPointAt(tStart);
    const az = s * 1.48 + rng.range(-0.35, 0.35);
    const dir = new THREE.Vector3(Math.cos(az), rng.range(-0.32, 0.05), Math.sin(az)).normalize();
    const len = rng.range(0.42, 0.92);
    const snagCurve = new THREE.CatmullRomCurve3([
      startPt.clone().addScaledVector(dir, -0.09),
      startPt.clone().addScaledVector(dir, len * 0.52).add(new THREE.Vector3(0, -0.06, 0)),
      startPt.clone().addScaledVector(dir, len).add(new THREE.Vector3(0, rng.range(-0.14, 0.08), 0)),
    ]);
    boughGeos.push(
      buildSweptBranchGeometry({
        curve: snagCurve,
        baseRadius: rng.range(0.052, 0.086),
        tipRadius: 0.012,
        tubularSegments: 5,
        radialSegments: 5,
        collarBoost: 0.28,
        baseAo: 0.52,
        tipAo: 0.78,
        barkDisplacement: 0.048,
        mossStrength: 0.3,
        seed: 800 + s * 13,
      }),
    );
  }

  const whorlCount = 15;
  const maxCrownRadius = 2.8;
  for (let w = 0; w < whorlCount; w++) {
    const wNorm = w / (whorlCount - 1);
    const tWhorl = THREE.MathUtils.lerp(0.31, 0.985, wNorm);
    const envelopeR =
      wNorm < 0.22
        ? THREE.MathUtils.lerp(2.15, 2.7, wNorm / 0.22)
        : THREE.MathUtils.lerp(2.7, 0.56, Math.pow((wNorm - 0.22) / 0.78, 1.08));
    const branchesInWhorl = wNorm < 0.75 ? rng.int(4, 5) : 3;
    const baseAzOffset = w * 2.39996 + rng.range(-0.28, 0.28);

    for (let b = 0; b < branchesInWhorl; b++) {
      const az = baseAzOffset + (b / branchesInWhorl) * Math.PI * 2 + rng.range(-0.24, 0.24);
      const tJoin = THREE.MathUtils.clamp(tWhorl + rng.range(-0.012, 0.012), 0.295, 0.99);
      const startPt = trunkCurve.getPointAt(tJoin);
      const elev = THREE.MathUtils.lerp(-0.16, 0.78, Math.pow(wNorm, 1.38)) + rng.range(-0.07, 0.07);
      const cosAz = Math.cos(az);
      const sinAz = Math.sin(az);
      const cosEl = Math.cos(elev);
      const sinEl = Math.sin(elev);
      const dir = new THREE.Vector3(cosAz * cosEl, sinEl, sinAz * cosEl).normalize();
      const side = new THREE.Vector3(-sinAz, 0, cosAz).normalize();

      const bLen = envelopeR * rng.range(0.84, 1.14);
      const bBaseR = THREE.MathUtils.lerp(0.145, 0.038, Math.pow(wNorm, 0.88)) * rng.range(0.88, 1.12);
      const sag = (1 - wNorm) * bLen * rng.range(0.14, 0.24);
      const sway = rng.range(-0.28, 0.28);

      const p0 = startPt.clone().addScaledVector(dir, -0.1);
      const p1 = startPt
        .clone()
        .addScaledVector(dir, bLen * 0.36)
        .addScaledVector(side, sway * 0.5)
        .add(new THREE.Vector3(0, -sag * 0.65, 0));
      const p2 = startPt
        .clone()
        .addScaledVector(dir, bLen * 0.72)
        .addScaledVector(side, sway)
        .add(new THREE.Vector3(0, -sag, 0));
      const p3 = startPt
        .clone()
        .addScaledVector(dir, bLen)
        .addScaledVector(side, sway * 0.75)
        .add(new THREE.Vector3(0, -sag * 0.32 + 0.14, 0));

      const bCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
      boughGeos.push(
        buildSweptBranchGeometry({
          curve: bCurve,
          baseRadius: bBaseR,
          tipRadius: Math.max(0.015, bBaseR * 0.24),
          tubularSegments: wNorm < 0.7 ? 6 : 5,
          radialSegments: wNorm < 0.7 ? 5 : 4,
          collarBoost: 0.26,
          baseAo: 0.62,
          tipAo: 0.92,
          barkDisplacement: 0.042,
          mossStrength: wNorm < 0.35 ? 0.42 : 0.12,
          seed: 1200 + w * 40 + b * 7,
        }),
      );

      if (wNorm > 0.2 && wNorm < 0.88 && rng.next() > 0.36) {
        const ct = rng.range(0.58, 0.86);
        const conePt = bCurve.getPointAt(ct);
        const coneGeo = createSinglePineConeGeometry(
          rng.range(0.15, 0.22),
          rng.range(0.046, 0.064),
          3100 + w * 31 + b,
        );
        coneGeo.rotateZ(rng.range(-0.18, 0.18));
        coneGeo.rotateX(rng.range(-0.18, 0.18));
        coneGeo.translate(conePt.x, conePt.y - 0.025, conePt.z);
        coneGeos.push(coneGeo);
      }

      const secCount = wNorm < 0.72 ? 4 : 3;
      for (let sIdx = 0; sIdx < secCount; sIdx++) {
        const st = THREE.MathUtils.lerp(0.36, 0.95, sIdx / Math.max(secCount - 1, 1));
        const sStart = bCurve.getPointAt(st);
        const bTan = bCurve.getTangentAt(st).normalize();
        const forkYaw = (sIdx % 2 === 0 ? 1 : -1) * rng.range(0.45, 0.92);
        const sDir = bTan.clone().applyAxisAngle(_up, forkYaw);
        sDir.y += rng.range(0.0, 0.2);
        sDir.normalize();

        const sLen = bLen * rng.range(0.35, 0.56) * (1 - st * 0.24);
        const sBaseR = Math.max(0.012, bBaseR * (1 - st * 0.55) * 0.54);
        const sCurve = new THREE.CatmullRomCurve3([
          sStart.clone().addScaledVector(sDir, -0.02),
          sStart.clone().addScaledVector(sDir, sLen * 0.52).add(new THREE.Vector3(0, rng.range(-0.04, 0.05), 0)),
          sStart.clone().addScaledVector(sDir, sLen).add(new THREE.Vector3(0, rng.range(0.02, 0.11), 0)),
        ]);

        twigGeos.push(
          buildSweptBranchGeometry({
            curve: sCurve,
            baseRadius: sBaseR,
            tipRadius: 0.006,
            tubularSegments: 3,
            radialSegments: 3,
            collarBoost: 0.08,
            baseAo: 0.74,
            tipAo: 0.98,
            barkDisplacement: 0.015,
            mossStrength: 0,
            seed: 2200 + w * 90 + b * 17 + sIdx,
          }),
        );

        const rMid = sCurve.getPointAt(0.55);
        needleAnchors.push({
          pos: rMid,
          dir: sCurve.getTangentAt(0.55).normalize(),
          tierNorm: wNorm,
          radialDist: Math.hypot(rMid.x, rMid.z),
          weight: 0.92,
        });
        const rTip = sCurve.getPointAt(1.0);
        needleAnchors.push({
          pos: rTip,
          dir: sCurve.getTangentAt(1.0).normalize(),
          tierNorm: wNorm,
          radialDist: Math.hypot(rTip.x, rTip.z),
          weight: 1.06,
        });

        if (wNorm < 0.74) {
          for (let q = 0; q < 2; q++) {
            const qt = q === 0 ? 0.48 : 0.78;
            const qStart = sCurve.getPointAt(qt);
            const qTan = sCurve.getTangentAt(qt).normalize();
            const qDir = qTan
              .clone()
              .applyAxisAngle(_up, (q === 0 ? -1 : 1) * rng.range(0.45, 0.88));
            qDir.y += rng.range(0.02, 0.18);
            qDir.normalize();
            const qLen = sLen * rng.range(0.42, 0.66);
            const qTip = qStart.clone().addScaledVector(qDir, qLen);

            needleAnchors.push({
              pos: qTip,
              dir: qDir,
              tierNorm: wNorm,
              radialDist: Math.hypot(qTip.x, qTip.z),
              weight: 1.0,
            });
          }
        }
      }

      const bTip = bCurve.getPointAt(1.0);
      needleAnchors.push({
        pos: bTip,
        dir: bCurve.getTangentAt(1.0).normalize(),
        tierNorm: wNorm,
        radialDist: Math.hypot(bTip.x, bTip.z),
        weight: 1.12,
      });
    }
  }

  const apex = trunkCurve.getPointAt(1.0);
  for (let a = 0; a < 5; a++) {
    const az = (a / 5) * Math.PI * 2 + 0.25;
    const spireDir = new THREE.Vector3(Math.cos(az) * 0.22, 0.97, Math.sin(az) * 0.22).normalize();
    const sPt = apex.clone().addScaledVector(spireDir, rng.range(0.22, 0.62));
    needleAnchors.push({
      pos: sPt,
      dir: spireDir,
      tierNorm: 1.0,
      radialDist: Math.hypot(sPt.x, sPt.z),
      weight: 0.88,
    });
  }

  const needleInstances: FoliageInstanceData[] = [];
  const deepPine = new THREE.Color(0x0d2b16);
  const midPine = new THREE.Color(0x205727);
  const sunlitPine = new THREE.Color(0x3b8634);
  const shootTipAccent = new THREE.Color(0x5eb03e);

  for (let i = 0; i < needleAnchors.length; i++) {
    const anchor = needleAnchors[i];
    const clusterCount = anchor.tierNorm > 0.72 ? 2 : 3;
    for (let c = 0; c < clusterCount; c++) {
      const jitterR = rng.range(0.04, 0.3);
      const theta = rng.range(0, Math.PI * 2);
      const phi = Math.acos(rng.range(-0.15, 0.95));
      const offset = new THREE.Vector3(
        Math.sin(phi) * Math.cos(theta) * jitterR,
        Math.cos(phi) * jitterR * 0.34 + 0.02,
        Math.sin(phi) * Math.sin(theta) * jitterR,
      );
      const pos = anchor.pos.clone().add(offset);

      const radialNorm = THREE.MathUtils.clamp(anchor.radialDist / maxCrownRadius, 0, 1);
      const heightNorm = THREE.MathUtils.clamp(anchor.tierNorm, 0, 1);

      const horizontalOut = new THREE.Vector3(anchor.dir.x, anchor.dir.y * 0.45 + 0.32, anchor.dir.z).normalize();
      const q = new THREE.Quaternion().setFromUnitVectors(_up, horizontalOut);
      const spin = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(rng.range(-0.24, 0.24), rng.range(0, Math.PI * 2), rng.range(-0.24, 0.24)),
      );
      q.multiply(spin);

      const baseScale = THREE.MathUtils.lerp(0.84, 0.56, heightNorm * 0.72) * anchor.weight * rng.range(0.84, 1.12);
      const scale = new THREE.Vector3(
        baseScale * rng.range(0.95, 1.15),
        baseScale * rng.range(0.76, 0.96),
        baseScale * rng.range(0.95, 1.15),
      );

      const sunExposure = THREE.MathUtils.clamp(radialNorm * 0.58 + heightNorm * 0.42, 0, 1);
      const col = new THREE.Color();
      if (sunExposure < 0.45) {
        col.copy(deepPine).lerp(midPine, sunExposure / 0.45);
      } else {
        col.copy(midPine).lerp(sunlitPine, (sunExposure - 0.45) / 0.55);
      }
      if (rng.next() > 0.72) {
        col.lerp(shootTipAccent, rng.range(0.08, 0.25));
      }
      col.offsetHSL(rng.range(-0.018, 0.018), rng.range(-0.04, 0.05), rng.range(-0.03, 0.04));

      needleInstances.push({
        position: pos,
        quaternion: q,
        scale,
        color: col,
        radialNorm,
        heightNorm,
        phase: rng.range(0, Math.PI * 2),
        translucency: THREE.MathUtils.clamp(0.42 + sunExposure * 0.55, 0.34, 0.98),
      });
    }
  }

  return {
    trunkGeometry,
    boughsGeometry: safeMerge(boughGeos),
    twigsGeometry: safeMerge(twigGeos),
    conesGeometry: safeMerge(coneGeos),
    mossGeometry: buildPineCollarMoss(rng, trunkCurve),
    needleInstances,
    bounds: {
      height: 14.3,
      crownRadius: maxCrownRadius,
    },
  };
}

export function createPineNeedleClusterGeometry(): THREE.BufferGeometry {
  const planes: THREE.BufferGeometry[] = [];
  const configs = [
    { rotY: 0, rotX: 0.98, rotZ: 0.08, scale: 1.0, offsetY: 0.04 },
    { rotY: (Math.PI * 2) / 3, rotX: 1.06, rotZ: -0.1, scale: 0.96, offsetY: 0.07 },
    { rotY: (Math.PI * 4) / 3, rotX: 0.92, rotZ: 0.12, scale: 0.92, offsetY: 0.1 },
    { rotY: Math.PI * 0.35, rotX: 0.28, rotZ: -0.06, scale: 0.76, offsetY: 0.02 },
  ];

  const center = new THREE.Vector3(0, 0.34, 0);
  const vPos = new THREE.Vector3();
  const vNorm = new THREE.Vector3();
  const vOut = new THREE.Vector3();

  for (const cfg of configs) {
    const p = new THREE.PlaneGeometry(1.02 * cfg.scale, 1.04 * cfg.scale, 1, 2);
    p.translate(0, 0.5 * cfg.scale, 0);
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
      const cup = -(u * u) * 0.24;
      const arch = -Math.pow(v, 1.7) * 0.22;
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
      vNorm.lerp(vOut, 0.5).normalize();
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
 * Lightweight 6-triangle crossed pine needle cluster for distant outer-valley pines.
 */
export function createOuterPineNeedleClusterGeometry(): THREE.BufferGeometry {
  const planes: THREE.BufferGeometry[] = [];
  const configs = [
    { rotY: 0, rotX: 0.98, rotZ: 0.08, scale: 1.0, offsetY: 0.04 },
    { rotY: (Math.PI * 2) / 3, rotX: 1.06, rotZ: -0.1, scale: 0.96, offsetY: 0.07 },
    { rotY: (Math.PI * 4) / 3, rotX: 0.92, rotZ: 0.12, scale: 0.92, offsetY: 0.1 },
  ];
  const center = new THREE.Vector3(0, 0.34, 0);
  const vPos = new THREE.Vector3();
  const vNorm = new THREE.Vector3();
  const vOut = new THREE.Vector3();
  for (const cfg of configs) {
    const p = new THREE.PlaneGeometry(1.06 * cfg.scale, 1.08 * cfg.scale, 1, 1);
    p.translate(0, 0.52 * cfg.scale, 0);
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
      vNorm.lerp(vOut, 0.5).normalize();
      pNorm.setXYZ(i, vNorm.x, vNorm.y, vNorm.z);
    }
    planes.push(p);
  }
  const merged = mergeGeometries(planes, false);
  for (const g of planes) g.dispose();
  merged.computeBoundingSphere();
  return merged;
}

export function createPineMaterials(
  pineTextures: PineTextureSuite,
  mossAlbedo: THREE.Texture,
  mossNormal: THREE.Texture,
  sunDirection: THREE.Vector3,
  alphaToCoverage = true,
  envUniforms?: TreeEnvUniforms,
): PineMaterials {
  const shared = envUniforms ?? createDefaultTreeEnvUniforms(sunDirection);

  const pineBarkMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: pineTextures.pineBarkAlbedo,
    normalMap: pineTextures.pineBarkNormal,
    normalScale: new THREE.Vector2(2.9, 2.9),
    roughnessMap: pineTextures.pineBarkRoughness,
    roughness: 1.0,
    metalness: 0.0,
    aoMap: pineTextures.pineBarkAo,
    aoMapIntensity: 1.28,
    vertexColors: true,
    envMapIntensity: 0.58,
    fog: false,
  });

  pineBarkMaterial.onBeforeCompile = (shader) => {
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
        varying float vPineMoss;
        varying float vPineLocalY;
        varying vec3 vPineWorldPos;
        varying vec3 vEnvWorldPos;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vPineMoss = aMoss;
        vPineLocalY = transformed.y;
        vec4 pineWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          pineWp = instanceMatrix * pineWp;
        #endif
        pineWp = modelMatrix * pineWp;
        vPineWorldPos = pineWp.xyz;
        vEnvWorldPos = pineWp.xyz;`,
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
        varying float vPineMoss;
        varying float vPineLocalY;
        varying vec3 vPineWorldPos;
        varying vec3 vEnvWorldPos;

        float pineHash3(vec3 p) {
          p = fract(p * 0.3183099 + vec3(0.11, 0.17, 0.23));
          p *= 17.0;
          return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
        }

        float pineNoise3(vec3 x) {
          vec3 i = floor(x);
          vec3 f = fract(x);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(pineHash3(i + vec3(0.0,0.0,0.0)), pineHash3(i + vec3(1.0,0.0,0.0)), f.x),
                mix(pineHash3(i + vec3(0.0,1.0,0.0)), pineHash3(i + vec3(1.0,1.0,0.0)), f.x), f.y),
            mix(mix(pineHash3(i + vec3(0.0,0.0,1.0)), pineHash3(i + vec3(1.0,0.0,1.0)), f.x),
                mix(pineHash3(i + vec3(0.0,1.0,1.0)), pineHash3(i + vec3(1.0,1.0,1.0)), f.x), f.y), f.z);
        }`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        float _pineDist = length(vPineWorldPos - uCamPos);
        float _flakeDetail = 0.5;
        float _finePores = 0.5;
        if (_pineDist < 34.0) {
          _flakeDetail = pineNoise3(vPineWorldPos * vec3(26.0, 12.0, 26.0));
          _finePores = pineNoise3(vPineWorldPos * vec3(62.0, 26.0, 62.0));
          diffuseColor.rgb *= (0.78 + _flakeDetail * 0.24 + _finePores * 0.12);
        }
        float _upperBark = smoothstep(6.2, 11.0, vPineLocalY);
        vec3 amberFlake = diffuseColor.rgb * vec3(1.32, 0.88, 0.64);
        diffuseColor.rgb = mix(diffuseColor.rgb, amberFlake, _upperBark * 0.62);
        float _mossMask = 0.0;
        if (vPineMoss > 0.04 && _upperBark < 0.98) {
          _mossMask = smoothstep(0.44, 0.86, vPineMoss + (_flakeDetail - 0.5) * 0.3) * (1.0 - _upperBark * 0.88);
          if (_mossMask > 0.01) {
            vec2 mossUv = vPineWorldPos.xz * 1.3 + vPineWorldPos.xy * 0.48;
            vec3 mossCol = texture2D(uMossAlbedo, mossUv).rgb;
            diffuseColor.rgb = mix(diffuseColor.rgb, mossCol * 0.86, _mossMask * 0.82);
          }
        }
        float _dampBase = 1.0 - smoothstep(0.0, 0.8, vPineLocalY);
        diffuseColor.rgb *= mix(1.0, 0.52, _dampBase * 0.68);`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor + (_flakeDetail - 0.5) * 0.12, 0.34, 1.0);
        roughnessFactor = mix(roughnessFactor, 0.97, _mossMask * 0.88);
        roughnessFactor = mix(roughnessFactor, max(0.42, roughnessFactor * 0.72), _dampBase * (1.0 - _mossMask));`,
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        reflectedLight.indirectDiffuse += mix(uHazeHorizon, uHazeZenith, 0.44) * diffuseColor.rgb * 0.13;`,
      )
      .replace('#include <fog_fragment>', TREE_AERIAL_FOG_FRAGMENT_GLSL);
  };
  pineBarkMaterial.customProgramCacheKey = () => 'aaa-pine-bark-inst-v4';

  const pineTwigMaterial = new THREE.MeshStandardMaterial({
    color: 0x765c48,
    map: pineTextures.pineBarkAlbedo,
    normalMap: pineTextures.pineBarkNormal,
    normalScale: new THREE.Vector2(1.15, 1.15),
    roughness: 0.84,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.24,
    fog: false,
  });
  applyTreeAerialFog(pineTwigMaterial, shared, 'aaa-pine-twig-inst-v1', true);

  const buildPineNeedleMat = (distantLod: boolean): THREE.MeshStandardMaterial => {
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: pineTextures.pineNeedleAlbedo,
      normalMap: distantLod ? null : pineTextures.pineNeedleNormal,
      normalScale: new THREE.Vector2(1.28, 1.28),
      roughness: 0.72,
      metalness: 0.0,
      alphaTest: alphaToCoverage ? 0.24 : 0.40,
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
        shader.uniforms.uTranslucencyMap = { value: pineTextures.pineNeedleTranslucency };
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
          vec3 pineCrownDir = normalize(vec3(position.x * 0.9, max(0.08, position.y - 0.25) + aLeafData.y * 0.5, position.z * 0.9) + vec3(0.0, 0.48, 0.0));
          objectNormal = normalize(mix(objectNormal, pineCrownDir, 0.38));`,
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vLeafData = aLeafData;
          vSunViewDir = normalize((viewMatrix * vec4(uSunDir, 0.0)).xyz);
          float exposure = clamp(aLeafData.x * 0.60 + aLeafData.y * 0.40, 0.0, 1.0);
          vCrownAo = mix(0.08, 0.98, pow(exposure, 1.28));
          float flex = smoothstep(0.05, 1.0, uv.y);
          float phase = aLeafData.z + position.x * 1.3;
          float sway = sin(uTime * 1.45 + phase) * 0.024;
          ${distantLod ? '' : 'float quiver = cos(uTime * 3.8 + phase * 2.1 + uv.x * 3.0) * 0.007;'}
          transformed.x += (${distantLod ? 'sway' : 'sway + quiver'}) * flex * (0.45 + aLeafData.x * 0.65);
          transformed.z += cos(uTime * 1.2 + phase * 1.4) * 0.018 * flex * (0.45 + aLeafData.x * 0.65);
          vec4 needleWp = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            needleWp = instanceMatrix * needleWp;
          #endif
          vEnvWorldPos = (modelMatrix * needleWp).xyz;`,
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
            float _pineMipStep = max(length(dFdx(vMapUv)), length(dFdy(vMapUv)));
            float _pineMipGain = 1.0 + clamp(_pineMipStep * 30.0, 0.0, 0.20);
            float _pineRawA = clamp(sampledDiffuseColor.a * _pineMipGain, 0.0, 1.0);
            ${
              alphaToCoverage
                ? `float _pineAfw = max(fwidth(_pineRawA), 0.0001);
            sampledDiffuseColor.a = clamp((_pineRawA - 0.43) / _pineAfw + 0.5, 0.0, 1.0);`
                : `sampledDiffuseColor.a = _pineRawA;`
            }
            diffuseColor *= sampledDiffuseColor;
          #endif`,
        )
        .replace(
          '#include <normal_fragment_maps>',
          distantLod
            ? `normal = normalize(vNormal);`
            : `if (_needleDist < 42.0) {
            #ifdef USE_NORMALMAP_TANGENTSPACE
              vec3 mapN = texture2D( normalMap, vNormalMapUv, -0.5 ).xyz * 2.0 - 1.0;
              mapN.xy *= normalScale;
              normal = normalize( tbn * mapN );
            #endif
            normal = normalize(mix(normal * faceDirection, normalize(vNormal), 0.22));
          } else {
            normal = normalize(vNormal);
          }`,
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          ${distantLod ? '' : 'float _needleDist = length(vEnvWorldPos - uCamPos);'}
          vec3 _pineTintVar = mix(vec3(0.76, 0.92, 0.80), vec3(1.02, 1.00, 0.84), fract(vLeafData.z * 5.79));
          diffuseColor.rgb *= vCrownAo * _pineTintVar;`,
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          ${distantLod ? 'float transMask = 0.50;' : 'float transMask = _needleDist < 38.0 ? texture2D(uTranslucencyMap, vMapUv).r : 0.50;'}
          vec3 needleViewDir = normalize(vViewPosition);
          vec3 sunDirV = normalize(vSunViewDir);
          float pBackDot = saturate(dot(needleViewDir, -sunDirV + normal * 0.36));
          float backScatter = pBackDot * pBackDot * sqrt(pBackDot + 0.0001);
          float wrapLight = saturate(dot(normal, sunDirV) * 0.5 + 0.5);
          vec3 warmNeedle = diffuseColor.rgb * vec3(0.42, 1.10, 0.28) * uSunColor;
          reflectedLight.directDiffuse += warmNeedle * transMask * vLeafData.w * (backScatter * 0.30 + wrapLight * 0.12);
          reflectedLight.indirectDiffuse += mix(uHazeHorizon, uHazeZenith, 0.62) * diffuseColor.rgb * 0.07 * (0.18 + 0.82 * vCrownAo);
          ${
            distantLod
              ? ''
              : `if (_needleDist < 42.0) {
            float wf1 = 1.0 - saturate(abs(dot(needleViewDir, normal)));
            float wf2 = wf1 * wf1;
            float waxyFresnel = wf2 * wf2;
            float sunNeedles = pow(saturate(dot(normal, normalize(needleViewDir + sunDirV))), 18.0);
            reflectedLight.indirectSpecular += vec3(0.24, 0.44, 0.18) * (sunNeedles * 0.09 + waxyFresnel * 0.055) * vCrownAo;
          }`
          }`,
        )
        .replace('#include <fog_fragment>', TREE_AERIAL_FOG_FRAGMENT_GLSL);
    };
    mat.customProgramCacheKey = () =>
      `aaa-pine-needles-inst-v10-${distantLod ? 'lod' : 'hero'}-${alphaToCoverage ? 1 : 0}`;
    return mat;
  };

  const pineNeedleMaterial = buildPineNeedleMat(false);
  const outerNeedleMaterial = buildPineNeedleMat(true);

  const pineConeMaterial = new THREE.MeshStandardMaterial({
    color: 0x845836,
    roughness: 0.76,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.46,
    fog: false,
  });
  applyTreeAerialFog(pineConeMaterial, shared, 'aaa-pine-cone-inst-v1');

  const pineMossMaterial = new THREE.MeshPhysicalMaterial({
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
  applyTreeAerialFog(pineMossMaterial, shared, 'aaa-pine-moss-inst-v1');

  return {
    pineBarkMaterial,
    pineTwigMaterial,
    pineNeedleMaterial,
    outerNeedleMaterial,
    pineConeMaterial,
    pineMossMaterial,
    updateTime: (elapsedSeconds: number) => {
      shared.uTime.value = elapsedSeconds;
    },
    dispose: () => {
      pineBarkMaterial.dispose();
      pineTwigMaterial.dispose();
      pineNeedleMaterial.dispose();
      outerNeedleMaterial.dispose();
      pineConeMaterial.dispose();
      pineMossMaterial.dispose();
    },
  };
}
