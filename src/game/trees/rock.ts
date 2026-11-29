import * as THREE from 'three';
import { mergeGeometries, mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { fbm3D, SeededRNG, tileableFbm2D, tileableRidged2D } from './rng';
import { configureTexture } from './oakTextures';
import {
  createDefaultTreeEnvUniforms,
  TREE_AERIAL_FOG_FRAGMENT_GLSL,
  type TreeEnvUniforms,
} from './shaderUtils';

export interface RockTextureSuite {
  rockAlbedo: THREE.DataTexture;
  rockNormal: THREE.DataTexture;
  rockRoughness: THREE.DataTexture;
  dispose: () => void;
}

interface CleavePlane {
  normal: THREE.Vector3;
  dist: number;
  sharpness: number;
}

function worleyCrack3D(x: number, y: number, z: number, seed: number): { f1: number; edge: number } {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;

  let min1 = 10.0;
  let min2 = 10.0;

  for (let dz = -1; dz <= 1; dz++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cx = ix + dx;
        const cy = iy + dy;
        const cz = iz + dz;
        let h = Math.imul(cx, 374761393) ^ Math.imul(cy, 668265263) ^ Math.imul(cz, 2147483647) ^ Math.imul(seed, 1274126177);
        h = Math.imul(h ^ (h >>> 13), 1274126177);
        const rx = ((h & 255) / 255) * 0.8 + 0.1;
        const ry = (((h >>> 8) & 255) / 255) * 0.8 + 0.1;
        const rz = (((h >>> 16) & 255) / 255) * 0.8 + 0.1;

        const px = dx + rx - fx;
        const py = dy + ry - fy;
        const pz = dz + rz - fz;
        const d = Math.sqrt(px * px + py * py + pz * pz);
        if (d < min1) {
          min2 = min1;
          min1 = d;
        } else if (d < min2) {
          min2 = d;
        }
      }
    }
  }
  return { f1: min1, edge: min2 - min1 };
}

function sculptStoneGeometry(
  subdivisions: number,
  scaleX: number,
  scaleY: number,
  scaleZ: number,
  seed: number,
  treeDirLocal: THREE.Vector3,
): THREE.BufferGeometry {
  const rng = new SeededRNG(seed);
  const raw = new THREE.IcosahedronGeometry(1.0, subdivisions);
  raw.deleteAttribute('uv');
  raw.deleteAttribute('normal');
  const geo = mergeVertices(raw, 1e-4);
  raw.dispose();

  const planes: CleavePlane[] = [
    { normal: new THREE.Vector3(0.78, 0.56, 0.28).normalize(), dist: 0.67, sharpness: 5.5 },
    { normal: new THREE.Vector3(-0.76, 0.46, 0.45).normalize(), dist: 0.70, sharpness: 6.0 },
    { normal: new THREE.Vector3(0.22, 0.88, -0.42).normalize(), dist: 0.62, sharpness: 4.8 },
    { normal: new THREE.Vector3(-0.36, 0.34, -0.87).normalize(), dist: 0.72, sharpness: 5.4 },
    { normal: new THREE.Vector3(0.58, 0.24, -0.78).normalize(), dist: 0.74, sharpness: 5.2 },
    { normal: new THREE.Vector3(-0.68, 0.16, 0.71).normalize(), dist: 0.71, sharpness: 5.8 },
    { normal: new THREE.Vector3(0.08, 0.96, 0.24).normalize(), dist: 0.68, sharpness: 4.2 },
    { normal: new THREE.Vector3(0.45, 0.68, 0.58).normalize(), dist: 0.66, sharpness: 5.0 },
  ];

  for (const pl of planes) {
    pl.normal.x += rng.signed() * 0.11;
    pl.normal.y += rng.signed() * 0.07;
    pl.normal.z += rng.signed() * 0.11;
    pl.normal.normalize();
    pl.dist += rng.range(-0.04, 0.05);
  }

  const pos = geo.attributes.position;
  const vertCount = pos.count;
  const colors = new Float32Array(vertCount * 3);
  const aRockData = new Float32Array(vertCount * 3);

  const v = new THREE.Vector3();
  const dir = new THREE.Vector3();

  const crackScores = new Float32Array(vertCount);
  const ridgeScores = new Float32Array(vertCount);

  for (let i = 0; i < vertCount; i++) {
    v.fromBufferAttribute(pos, i);
    dir.copy(v).normalize();

    let r = 1.04;
    let maxPlaneStress = 0;
    let secondPlaneStress = 0;
    for (const pl of planes) {
      const proj = dir.dot(pl.normal);
      if (proj > 0.08) {
        const limit = pl.dist / proj;
        const over = Math.max(0, r - limit);
        if (over > 0) {
          const blend = 1.0 - Math.exp(-over * pl.sharpness * 3.2);
          r = THREE.MathUtils.lerp(r, limit, blend * 0.94);
        }
        const stress = THREE.MathUtils.clamp(proj * (1.0 / Math.max(limit, 0.3)), 0, 1);
        if (stress > maxPlaneStress) {
          secondPlaneStress = maxPlaneStress;
          maxPlaneStress = stress;
        } else if (stress > secondPlaneStress) {
          secondPlaneStress = stress;
        }
      }
    }

    const wx = dir.x * 1.45 + (fbm3D(dir.x * 1.8, dir.y * 1.8, dir.z * 1.8, 2, seed + 11) - 0.5) * 0.38;
    const wy = dir.y * 1.45 + (fbm3D(dir.x * 1.8 + 7, dir.y * 1.8, dir.z * 1.8, 2, seed + 23) - 0.5) * 0.38;
    const wz = dir.z * 1.45 + (fbm3D(dir.x * 1.8, dir.y * 1.8 + 9, dir.z * 1.8, 2, seed + 37) - 0.5) * 0.38;
    const worley = worleyCrack3D(wx * 1.35, wy * 1.35, wz * 1.35, seed + 101);
    const fineWorley = worleyCrack3D(wx * 3.1, wy * 3.1, wz * 3.1, seed + 211);

    const majorCrack = 1.0 - THREE.MathUtils.smoothstep(worley.edge, 0.0, 0.11);
    const minorCrack = 1.0 - THREE.MathUtils.smoothstep(fineWorley.edge, 0.0, 0.09);
    const strataWave = Math.sin((dir.y * 1.15 + dir.x * 0.45 + fbm3D(wx, wy, wz, 2, seed + 53) * 0.35) * 10.5);
    const microChip = fbm3D(dir.x * 5.2, dir.y * 5.2, dir.z * 5.2, 3, seed + 71) - 0.5;

    r -= majorCrack * 0.068 + minorCrack * 0.022;
    r += strataWave * 0.016 + microChip * 0.024;

    const px = dir.x * r * scaleX;
    let py = dir.y * r * scaleY + scaleY * 0.44;
    const pz = dir.z * r * scaleZ;

    if (py < 0.06) {
      const underT = THREE.MathUtils.clamp((0.06 - py) / 0.32, 0, 1);
      py = THREE.MathUtils.lerp(py, 0.0, Math.pow(underT, 0.72));
      if (py < 0.0) py = 0.0;
    }

    pos.setXYZ(i, px, py, pz);

    const crackCombined = THREE.MathUtils.clamp(majorCrack * 0.9 + minorCrack * 0.4, 0, 1);
    crackScores[i] = crackCombined;

    const planeRidge = THREE.MathUtils.smoothstep(secondPlaneStress, 0.48, 0.8);
    const heightShoulder = THREE.MathUtils.clamp(py / Math.max(scaleY * 1.05, 0.2), 0, 1);
    ridgeScores[i] = THREE.MathUtils.clamp(planeRidge * 0.82 * heightShoulder, 0, 1);
  }

  geo.computeVertexNormals();
  const norm = geo.attributes.normal;
  const n = new THREE.Vector3();

  for (let i = 0; i < vertCount; i++) {
    v.fromBufferAttribute(pos, i);
    n.fromBufferAttribute(norm, i);

    const crack = crackScores[i];
    const edgeWear = ridgeScores[i];
    const hNorm = THREE.MathUtils.clamp(v.y / Math.max(scaleY * 1.1, 0.2), 0, 1);
    const upBias = THREE.MathUtils.clamp(n.y * 0.5 + 0.5, 0, 1);

    const groundContactAo = v.y < 0.2 ? THREE.MathUtils.lerp(0.16, 1.0, Math.pow(v.y / 0.2, 0.85)) : 1.0;
    const overhangAo = THREE.MathUtils.lerp(0.54, 1.04, upBias);
    const crackAo = 1.0 - crack * 0.62;
    const ao = THREE.MathUtils.clamp(groundContactAo * overhangAo * crackAo, 0.14, 1.06);

    colors[i * 3] = ao * (0.96 + edgeWear * 0.05);
    colors[i * 3 + 1] = ao * (0.96 + edgeWear * 0.04);
    colors[i * 3 + 2] = ao * (0.95 + (1 - upBias) * 0.04);

    const mossNoise = fbm3D(v.x * 2.2 + 4.1, v.y * 2.2, v.z * 2.2 - 2.7, 3, seed + 409);
    const treeProximity = THREE.MathUtils.clamp(n.dot(treeDirLocal) * 0.45 + 0.65, 0.3, 1.0);
    const upwardLedge = THREE.MathUtils.smoothstep(n.y, 0.08, 0.62);
    const mossRaw =
      (upwardLedge * 0.82 + crack * 0.58) *
      treeProximity *
      THREE.MathUtils.lerp(0.7, 1.05, 1.0 - Math.abs(hNorm - 0.55));
    const mossFactor = THREE.MathUtils.clamp(mossRaw + (mossNoise - 0.44) * 0.62, 0, 1);

    const lichenNoise = fbm3D(v.x * 3.9 - 1.5, v.y * 3.9, v.z * 3.9 + 6.2, 3, seed + 617);
    const lichenFactor = THREE.MathUtils.clamp(
      THREE.MathUtils.smoothstep(n.y, 0.05, 0.65) *
        THREE.MathUtils.smoothstep(lichenNoise, 0.54, 0.76) *
        (1.0 - mossFactor * 0.8),
      0,
      1,
    );

    aRockData[i * 3] = mossFactor;
    aRockData[i * 3 + 1] = lichenFactor;
    aRockData[i * 3 + 2] = edgeWear;
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setAttribute('aRockData', new THREE.BufferAttribute(aRockData, 3));
  return geo;
}

export function buildRockTextures(maxAnisotropy: number, isSoftwareGl = false): RockTextureSuite {
  const size = isSoftwareGl ? 256 : 512;
  const height = new Float32Array(size * size);
  const albedo = new Uint8Array(size * size * 4);
  const rough = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const macro = tileableFbm2D(u, v, 6, 6, 4, 131);
      const strata = tileableRidged2D(u, v, 5, 18, 3, 257);
      const cracks = tileableRidged2D(u + 0.2, v + 0.1, 14, 14, 3, 389);
      const crystal = tileableFbm2D(u, v, 56, 56, 3, 521);
      const mica = tileableRidged2D(u, v, 72, 72, 2, 643);
      const finePits = tileableRidged2D(u + 0.4, v + 0.3, 42, 42, 2, 733);

      const crackCut = THREE.MathUtils.smoothstep(cracks, 0.1, 0.44);
      const h = THREE.MathUtils.clamp(
        (macro * 0.38 + strata * 0.26 + crystal * 0.28 + finePits * 0.08) * (0.48 + 0.52 * crackCut),
        0,
        1,
      );
      height[y * size + x] = h;

      const creviceR = 16;
      const creviceG = 16;
      const creviceB = 19;
      const bodyR = 64;
      const bodyG = 62;
      const bodyB = 59;
      const quartzR = 146;
      const quartzG = 140;
      const quartzB = 130;

      let r: number;
      let g: number;
      let b: number;
      if (h < 0.46) {
        const t = h / 0.46;
        r = THREE.MathUtils.lerp(creviceR, bodyR, t);
        g = THREE.MathUtils.lerp(creviceG, bodyG, t);
        b = THREE.MathUtils.lerp(creviceB, bodyB, t);
      } else {
        const t = (h - 0.46) / 0.54;
        r = THREE.MathUtils.lerp(bodyR, quartzR, t);
        g = THREE.MathUtils.lerp(bodyG, quartzG, t);
        b = THREE.MathUtils.lerp(bodyB, quartzB, t);
      }

      if (crystal > 0.65) {
        r *= 1.22;
        g *= 1.2;
        b *= 1.18;
      } else if (mica < 0.35) {
        r *= 0.56;
        g *= 0.58;
        b *= 0.62;
      }

      const rust = tileableFbm2D(u, v, 4, 8, 3, 823);
      if (rust > 0.64) {
        const rustAmt = THREE.MathUtils.smoothstep(rust, 0.64, 0.82) * 0.3;
        r = THREE.MathUtils.lerp(r, 114, rustAmt);
        g = THREE.MathUtils.lerp(g, 88, rustAmt);
        b = THREE.MathUtils.lerp(b, 64, rustAmt);
      }

      const idx = (y * size + x) * 4;
      albedo[idx] = THREE.MathUtils.clamp(Math.round(r), 0, 255);
      albedo[idx + 1] = THREE.MathUtils.clamp(Math.round(g), 0, 255);
      albedo[idx + 2] = THREE.MathUtils.clamp(Math.round(b), 0, 255);
      albedo[idx + 3] = 255;

      const rVal = Math.round(THREE.MathUtils.lerp(0.95, 0.56, h) * 255);
      rough[idx] = rVal;
      rough[idx + 1] = rVal;
      rough[idx + 2] = rVal;
      rough[idx + 3] = 255;
    }
  }

  const normal = new Uint8Array(size * size * 4);
  const sample = (x: number, y: number) => {
    const sx = ((x % size) + size) % size;
    const sy = ((y % size) + size) % size;
    return height[sy * size + sx];
  };
  const strength = 10.8;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const tl = sample(x - 1, y - 1);
      const t = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const l = sample(x - 1, y);
      const r = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const b = sample(x, y + 1);
      const br = sample(x + 1, y + 1);
      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      const dz = 1.0;
      const invLen = 1.0 / Math.sqrt(dx * dx + dy * dy + dz * dz);
      const idx = (y * size + x) * 4;
      normal[idx] = Math.round(((-dx * invLen) * 0.5 + 0.5) * 255);
      normal[idx + 1] = Math.round(((-dy * invLen) * 0.5 + 0.5) * 255);
      normal[idx + 2] = Math.round(((dz * invLen) * 0.5 + 0.5) * 255);
      normal[idx + 3] = 255;
    }
  }

  const rockAlbedo = configureTexture(new THREE.DataTexture(albedo, size, size), maxAnisotropy, true, true);
  const rockNormal = configureTexture(new THREE.DataTexture(normal, size, size), maxAnisotropy, false, true);
  const rockRoughness = configureTexture(new THREE.DataTexture(rough, size, size), maxAnisotropy, false, true);

  return {
    rockAlbedo,
    rockNormal,
    rockRoughness,
    dispose: () => {
      rockAlbedo.dispose();
      rockNormal.dispose();
      rockRoughness.dispose();
    },
  };
}

export function createRockMaterial(
  rockTex: RockTextureSuite,
  mossAlbedo: THREE.Texture,
  sunDirection = new THREE.Vector3(0.62, 0.27, 0.73),
  envUniforms?: TreeEnvUniforms,
): THREE.MeshStandardMaterial {
  const shared = envUniforms ?? createDefaultTreeEnvUniforms(sunDirection);

  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.56,
    fog: false,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uRockAlbedo = { value: rockTex.rockAlbedo };
    shader.uniforms.uRockNormal = { value: rockTex.rockNormal };
    shader.uniforms.uRockRoughness = { value: rockTex.rockRoughness };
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
        attribute vec3 aRockData;
        varying vec3 vRockData;
        varying float vRockLocalY;
        varying vec3 vRockWorldPos;
        varying vec3 vRockWorldNormal;
        varying vec3 vEnvWorldPos;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vRockData = aRockData;
        vRockLocalY = transformed.y;
        vec4 rockWp = vec4(transformed, 1.0);
        vec3 rockWn = objectNormal;
        #ifdef USE_INSTANCING
          rockWp = instanceMatrix * rockWp;
          rockWn = mat3(instanceMatrix) * rockWn;
        #endif
        rockWp = modelMatrix * rockWp;
        vRockWorldPos = rockWp.xyz;
        vEnvWorldPos = rockWp.xyz;
        vRockWorldNormal = normalize(mat3(modelMatrix) * rockWn);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uRockAlbedo;
        uniform sampler2D uRockNormal;
        uniform sampler2D uRockRoughness;
        uniform sampler2D uMossAlbedo;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uHazeHorizon;
        uniform vec3 uHazeZenith;
        uniform vec3 uCamPos;
        varying vec3 vRockData;
        varying float vRockLocalY;
        varying vec3 vRockWorldPos;
        varying vec3 vRockWorldNormal;
        varying vec3 vEnvWorldPos;

        float rockHash3(vec3 p) {
          p = fract(p * 0.3183099 + vec3(0.13, 0.19, 0.29));
          p *= 17.0;
          return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
        }

        float rockNoise3(vec3 x) {
          vec3 i = floor(x);
          vec3 f = fract(x);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(rockHash3(i + vec3(0.0,0.0,0.0)), rockHash3(i + vec3(1.0,0.0,0.0)), f.x),
                mix(rockHash3(i + vec3(0.0,1.0,0.0)), rockHash3(i + vec3(1.0,1.0,0.0)), f.x), f.y),
            mix(mix(rockHash3(i + vec3(0.0,0.0,1.0)), rockHash3(i + vec3(1.0,0.0,1.0)), f.x),
                mix(rockHash3(i + vec3(0.0,1.0,1.0)), rockHash3(i + vec3(1.0,1.0,1.0)), f.x), f.y), f.z);
        }

        vec3 triplanarBlend(vec3 wn) {
          vec3 w = pow(max(abs(wn), vec3(0.0001)), vec3(5.0));
          return w / (w.x + w.y + w.z);
        }`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        vec3 _triW = triplanarBlend(vRockWorldNormal);
        float _s1 = 1.65;
        float _s2 = 4.25;
        float _rDist = length(vRockWorldPos - uCamPos);
        float _nearRock = 1.0 - smoothstep(24.0, 38.0, _rDist);

        vec3 col1 =
          texture2D(uRockAlbedo, vRockWorldPos.zy * _s1, -0.45).rgb * _triW.x +
          texture2D(uRockAlbedo, vRockWorldPos.xz * _s1, -0.45).rgb * _triW.y +
          texture2D(uRockAlbedo, vRockWorldPos.xy * _s1, -0.45).rgb * _triW.z;
        vec3 rockBase = col1;
        float _crystalGrain = 0.5;
        if (_nearRock > 0.02) {
          vec3 col2 =
            texture2D(uRockAlbedo, vRockWorldPos.zy * _s2 + 0.37, -0.45).rgb * _triW.x +
            texture2D(uRockAlbedo, vRockWorldPos.xz * _s2 + 0.37, -0.45).rgb * _triW.y +
            texture2D(uRockAlbedo, vRockWorldPos.xy * _s2 + 0.37, -0.45).rgb * _triW.z;
          rockBase = mix(col1, col2, 0.45 * _nearRock);
          _crystalGrain = rockNoise3(vRockWorldPos * 62.0);
          rockBase *= mix(1.0, 0.82 + _crystalGrain * 0.34, _nearRock);
        }

        float veinWave = abs(sin((vRockWorldPos.x * 2.8 + vRockWorldPos.y * 4.2 + _crystalGrain * 1.1) * 3.4));
        float quartzVein = smoothstep(0.955, 0.995, 1.0 - veinWave);
        rockBase = mix(rockBase, vec3(0.64, 0.61, 0.56), quartzVein * 0.52);

        rockBase = mix(rockBase, vec3(0.56, 0.54, 0.50), vRockData.z * 0.32);

        float lichenMask = smoothstep(0.45, 0.85, vRockData.y + (_crystalGrain - 0.5) * 0.25);
        rockBase = mix(rockBase, vec3(0.38, 0.43, 0.31), lichenMask * 0.30);

        float _mossMask = smoothstep(0.54, 0.86, vRockData.x + (_crystalGrain - 0.5) * 0.32);
        if (_mossMask > 0.01) {
          vec3 mossTri = _rDist < 34.0
            ? (texture2D(uMossAlbedo, vRockWorldPos.zy * 1.6).rgb * _triW.x +
               texture2D(uMossAlbedo, vRockWorldPos.xz * 1.6).rgb * _triW.y +
               texture2D(uMossAlbedo, vRockWorldPos.xy * 1.6).rgb * _triW.z)
            : texture2D(uMossAlbedo, vRockWorldPos.xz * 1.6).rgb;
          rockBase = mix(rockBase, mossTri * vec3(0.88, 1.02, 0.80), _mossMask * 0.90);
        }

        float _dampBase = 1.0 - smoothstep(0.0, 0.2, vRockLocalY);
        rockBase *= mix(1.0, 0.36, _dampBase * 0.78);

        diffuseColor.rgb *= rockBase;`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        float roughTex = 0.78;
        if (_nearRock > 0.02) {
          roughTex =
            texture2D(uRockRoughness, vRockWorldPos.zy * _s1).r * _triW.x +
            texture2D(uRockRoughness, vRockWorldPos.xz * _s1).r * _triW.y +
            texture2D(uRockRoughness, vRockWorldPos.xy * _s1).r * _triW.z;
        }
        float micaGlint = smoothstep(0.75, 0.9, _crystalGrain) * _nearRock;
        roughnessFactor = clamp(roughTex - micaGlint * 0.42, 0.20, 0.98);
        roughnessFactor = mix(roughnessFactor, 0.96, _mossMask * 0.88);
        roughnessFactor = mix(roughnessFactor, max(0.44, roughnessFactor * 0.72), _dampBase * (1.0 - _mossMask));`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        if (_rDist < 48.0) {
          vec3 nW = normalize(vRockWorldNormal);
          float bumpGain = 1.95 * (1.0 - smoothstep(30.0, 48.0, _rDist));
          vec3 tX = texture2D(uRockNormal, vRockWorldPos.zy * _s1, -0.45).xyz * 2.0 - 1.0;
          vec3 tY = texture2D(uRockNormal, vRockWorldPos.xz * _s1, -0.45).xyz * 2.0 - 1.0;
          vec3 tZ = texture2D(uRockNormal, vRockWorldPos.xy * _s1, -0.45).xyz * 2.0 - 1.0;
          if (_nearRock > 0.05) {
            tX = tX * 0.55 + (texture2D(uRockNormal, vRockWorldPos.zy * _s2 + 0.37, -0.45).xyz * 2.0 - 1.0) * 0.45;
            tY = tY * 0.55 + (texture2D(uRockNormal, vRockWorldPos.xz * _s2 + 0.37, -0.45).xyz * 2.0 - 1.0) * 0.45;
            tZ = tZ * 0.55 + (texture2D(uRockNormal, vRockWorldPos.xy * _s2 + 0.37, -0.45).xyz * 2.0 - 1.0) * 0.45;
          }
          tX.xy *= bumpGain;
          tY.xy *= bumpGain;
          tZ.xy *= bumpGain;
          vec3 wnX = vec3(nW.x, tX.y + nW.y, tX.x + nW.z);
          vec3 wnY = vec3(tY.x + nW.x, nW.y, tY.y + nW.z);
          vec3 wnZ = vec3(tZ.x + nW.x, tZ.y + nW.y, nW.z);
          vec3 triWorldNorm = normalize(wnX * _triW.x + wnY * _triW.y + wnZ * _triW.z);
          normal = normalize((viewMatrix * vec4(triWorldNorm, 0.0)).xyz);
        }`,
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        reflectedLight.indirectDiffuse += mix(uHazeHorizon, uHazeZenith, 0.55) * diffuseColor.rgb * 0.10;`,
      )
      .replace('#include <fog_fragment>', TREE_AERIAL_FOG_FRAGMENT_GLSL);
  };
  mat.customProgramCacheKey = () => 'aaa-forest-rock-inst-v5';
  return mat;
}

/**
 * Generates the sculpted hero boulder + fractured companion stone chips.
 */
export function generateForestRockGeometry(seed = 707): THREE.BufferGeometry {
  const treeDir = new THREE.Vector3(-1.85, 0.25, 0.45).normalize();
  const heroBoulder = sculptStoneGeometry(10, 1.06, 0.76, 0.88, seed, treeDir);
  heroBoulder.rotateY(-0.42);

  const chip1 = sculptStoneGeometry(3, 0.28, 0.16, 0.22, seed + 19, treeDir);
  chip1.rotateY(0.85);
  chip1.translate(-0.68, 0.0, 0.62);

  const chip2 = sculptStoneGeometry(3, 0.22, 0.13, 0.18, seed + 47, treeDir);
  chip2.rotateY(-1.15);
  chip2.translate(0.72, 0.0, 0.52);

  const merged = mergeGeometries([heroBoulder, chip1, chip2], false);
  heroBoulder.dispose();
  chip1.dispose();
  chip2.dispose();
  merged.computeBoundingBox();
  merged.computeBoundingSphere();
  return merged;
}
