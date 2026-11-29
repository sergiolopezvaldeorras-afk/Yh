import * as THREE from 'three';
import { isBoxInSceneEnvelope, isPointInSceneEnvelope } from './cameraEnvelope';
import {
  fbm2D,
  forestDensityAt,
  groundHeightAt,
  groundNormalAt,
  pathCenterZ,
  pathRutFactor,
  pathSdfAt,
} from './terrainMath';
import {
  createEnvironmentTextures,
  createEnvironmentTexturesAsync,
  type EnvironmentTextures,
} from './foliageTextures';
import {
  computeValleyDistribution,
  type RockPlacement,
  type TreePlacement,
} from './trees/distribution';
import {
  createTreeTextureSuite,
  createTreeTextureSuiteAsync,
  type TreeTextureSuite,
} from './trees/oakTextures';
import {
  createPineTextureSuite,
  createPineTextureSuiteAsync,
  type PineTextureSuite,
} from './trees/pineTextures';
import {
  createSakuraTextureSuite,
  createSakuraTextureSuiteAsync,
  type SakuraTextureSuite,
} from './trees/sakuraTextures';
import {
  createLeafClusterGeometry,
  createOuterLeafClusterGeometry,
  createTreeMaterials,
  generateTreeBlueprint,
  safeMerge,
  type FoliageInstanceData,
  type TreeBlueprint,
  type TreeMaterials,
} from './trees/oak';
import {
  createOuterPineNeedleClusterGeometry,
  createPineMaterials,
  createPineNeedleClusterGeometry,
  generatePineBlueprint,
  type PineBlueprint,
  type PineMaterials,
} from './trees/pine';
import {
  createHeroBlossom3DGeometry,
  createSakuraBudGeometry,
  createSakuraMaterials,
  createSakuraUmbel3DGeometry,
  createSinglePetalGeometry,
  generateSakuraBlueprint,
  type PetalDriftData,
  type SakuraBlueprint,
  type SakuraMaterials,
} from './trees/sakura';
import {
  buildRockTextures,
  createRockMaterial,
  generateForestRockGeometry,
  type RockTextureSuite,
} from './trees/rock';
import type { OcclusionCuller, TerrainOccluderMesh } from './occlusionCulling';
import {
  TerrainReactionController,
  MAX_TERRAIN_IMPACTS,
  MAX_TERRAIN_WAVES,
  computeSlingshotPadMask,
  type TerrainFloorSample,
  type TerrainImpactTrigger,
} from './terrainReaction';

export interface EnvironmentHandle {
  update: (
    elapsed: number,
    dt: number,
    sunDir: THREE.Vector3,
    sunColor: THREE.Color,
    fogColor: THREE.Color,
    skyHorizonColor: THREE.Color,
    skyZenithColor: THREE.Color,
    cameraPos: THREE.Vector3,
  ) => void;
  triggerTerrainReaction: (ev: TerrainImpactTrigger) => void;
  getTerrainReactionOffsetAt: (x: number, z: number) => number;
  sampleTerrainFloor: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample;
  sampleTerrainFloorHeight: (x: number, z: number) => number;
  stampTerrainRubble: (x: number, z: number, radius: number, thickness: number) => void;
  resetTerrainReactions: () => void;
  setCloudVisible: (visible: boolean) => void;
  setDepthPassMode: (depthOnly: boolean) => void;
  getTerrainOccluderMesh: () => TerrainOccluderMesh;
  updateCulling: (culler: OcclusionCuller) => void;
  dispose: () => void;
}

interface SharedEnvUniforms {
  uTime: { value: number };
  uSunDir: { value: THREE.Vector3 };
  uSunColor: { value: THREE.Color };
  uHazeHorizon: { value: THREE.Color };
  uHazeZenith: { value: THREE.Color };
  uFogColor: { value: THREE.Color };
  uCamPos: { value: THREE.Vector3 };
}

/**
 * Deterministic PRNG for reproducible botanical & rock placement.
 */
function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Merges indexed or non-indexed BufferGeometries sharing identical attribute layouts.
 */
function mergeGeometriesSimple(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  let totalVerts = 0;
  let totalIndices = 0;
  const hasColor = Boolean(geos[0]?.attributes.color);
  const hasUv = Boolean(geos[0]?.attributes.uv);
  const hasWind = Boolean(geos[0]?.attributes.aWind);

  for (const g of geos) {
    totalVerts += g.attributes.position.count;
    totalIndices += g.index ? g.index.count : g.attributes.position.count;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = hasUv ? new Float32Array(totalVerts * 2) : null;
  const colors = hasColor ? new Float32Array(totalVerts * 3) : null;
  const winds = hasWind ? new Float32Array(totalVerts * 3) : null;
  const indices = new Uint32Array(totalIndices);

  let vOff = 0;
  let iOff = 0;
  for (const g of geos) {
    const pos = g.attributes.position;
    const nrm = g.attributes.normal;
    positions.set(pos.array as Float32Array, vOff * 3);
    normals.set(nrm.array as Float32Array, vOff * 3);
    if (uvs && g.attributes.uv) {
      uvs.set(g.attributes.uv.array as Float32Array, vOff * 2);
    }
    if (colors && g.attributes.color) {
      colors.set(g.attributes.color.array as Float32Array, vOff * 3);
    }
    if (winds && g.attributes.aWind) {
      winds.set(g.attributes.aWind.array as Float32Array, vOff * 3);
    }
    if (g.index) {
      const idxArr = g.index.array;
      for (let k = 0; k < g.index.count; k++) {
        indices[iOff++] = idxArr[k] + vOff;
      }
    } else {
      for (let k = 0; k < pos.count; k++) {
        indices[iOff++] = vOff + k;
      }
    }
    vOff += pos.count;
    g.dispose();
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  if (uvs) out.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  if (colors) out.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  if (winds) out.setAttribute('aWind', new THREE.BufferAttribute(winds, 3));
  out.setIndex(new THREE.BufferAttribute(indices, 1));
  return out;
}

/**
 * Shared GLSL Exponential Height Aerial Perspective (Rayleigh + Mie sun in-scattering).
 * Keeps foreground & fortress crisp and high-contrast while receding distant mountains naturally.
 */
const AERIAL_FOG_FRAGMENT_GLSL = /* glsl */ `
{
  vec3 toFrag = vEnvWorldPos - uCamPos;
  float dist2 = dot(toFrag, toFrag);
  // Skip fog math & pow() calls completely inside the 118m foreground/midground arena
  if (dist2 > 13924.0) {
    float dist = sqrt(dist2);
    vec3 viewRay = toFrag / dist;
    float effDist = dist - 118.0;
    float heightAtten = exp(-max(0.0, vEnvWorldPos.y) * 0.032);
    float valleyMist = 1.0 - exp(-effDist * 0.00098 * (0.45 + 0.55 * heightAtten));
    float ridgeHaze = smoothstep(175.0, 385.0, dist) * 0.13;
    float fogAmt = clamp(max(valleyMist, ridgeHaze), 0.0, 0.24);

    // Rayleigh cool sky tint + Mie golden forward scatter toward sun
    float sunAlign = max(dot(viewRay, normalize(uSunDir)), 0.0);
    float mie = pow(sunAlign, 5.5) * 0.22 + pow(sunAlign, 18.0) * 0.13;
    float elevMix = clamp(vEnvWorldPos.y / 52.0, 0.0, 1.0);
    vec3 rayleighCol = mix(uHazeHorizon, uHazeZenith, elevMix * 0.58);
    vec3 scatterCol = mix(rayleighCol, uSunColor * 1.05, clamp(mie, 0.0, 0.52));

    gl_FragColor.rgb = mix(gl_FragColor.rgb, scatterCol, fogAmt);
  }
}
`;

// ============================================================================
// 1. ADAPTIVE GEOMORPHOLOGICAL TERRAIN + HEIGHT-BASED SPLATTING & ANTI-TILING
// ============================================================================

interface TerrainChunk {
  mesh: THREE.Mesh;
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

const TERRAIN_HALF_W = 215;
const TERRAIN_HALF_D = 175;

function warpTerrainCoord(u: number, halfExtent: number): number {
  const s = u < 0 ? -1 : 1;
  const a = Math.abs(u);
  return s * (a * 0.14 + Math.pow(a, 2.85) * 0.86) * halfExtent;
}

function buildTerrainOccluderMesh(): TerrainOccluderMesh {
  const segX = 24;
  const segZ = 20;
  const row = segX + 1;
  const gridX = new Float32Array(row * (segZ + 1));
  const gridY = new Float32Array(row * (segZ + 1));
  const gridZ = new Float32Array(row * (segZ + 1));

  for (let iz = 0; iz <= segZ; iz++) {
    const z = warpTerrainCoord((iz / segZ) * 2 - 1, TERRAIN_HALF_D);
    for (let ix = 0; ix <= segX; ix++) {
      const x = warpTerrainCoord((ix / segX) * 2 - 1, TERRAIN_HALF_W);
      const idx = iz * row + ix;
      gridX[idx] = x;
      // Conservative -0.95m inset prevents any slope silhouette over-occlusion
      gridY[idx] = groundHeightAt(x, z) - 0.95;
      gridZ[idx] = z;
    }
  }

  const verts: number[] = [];
  for (let iz = 0; iz < segZ; iz++) {
    for (let ix = 0; ix < segX; ix++) {
      const a = iz * row + ix;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      const cx = (gridX[a] + gridX[b] + gridX[c] + gridX[d]) * 0.25;
      const cz = (gridZ[a] + gridZ[b] + gridZ[c] + gridZ[d]) * 0.25;
      const avgY = (gridY[a] + gridY[b] + gridY[c] + gridY[d]) * 0.25;
      // Only outer flanking mountains/hills within the visible camera envelope act as terrain occluders
      if ((Math.abs(cx) > 28 || Math.abs(cz) > 15) && avgY > 2.0) {
        const minX = Math.min(gridX[a], gridX[b], gridX[c], gridX[d]);
        const maxX = Math.max(gridX[a], gridX[b], gridX[c], gridX[d]);
        const minY = Math.min(gridY[a], gridY[b], gridY[c], gridY[d]);
        const maxY = Math.max(gridY[a], gridY[b], gridY[c], gridY[d]);
        const minZ = Math.min(gridZ[a], gridZ[b], gridZ[c], gridZ[d]);
        const maxZ = Math.max(gridZ[a], gridZ[b], gridZ[c], gridZ[d]);
        if (!isBoxInSceneEnvelope(minX, minY, minZ, maxX, maxY, maxZ, 8.0)) continue;
        verts.push(
          gridX[a], gridY[a], gridZ[a],
          gridX[c], gridY[c], gridZ[c],
          gridX[b], gridY[b], gridZ[b],
          gridX[b], gridY[b], gridZ[b],
          gridX[c], gridY[c], gridZ[c],
          gridX[d], gridY[d], gridZ[d],
        );
      }
    }
  }

  return {
    vertices: new Float32Array(verts),
    triCount: verts.length / 9,
  };
}

function sampleTerrainGridRow(
  iz: number,
  segX: number,
  segZ: number,
  positions: Float32Array,
  normals: Float32Array,
  uvs: Float32Array,
  terrainData: Float32Array,
): void {
  const vz = (iz / segZ) * 2 - 1;
  const z = warpTerrainCoord(vz, TERRAIN_HALF_D);
  let vIdx = iz * (segX + 1);
  for (let ix = 0; ix <= segX; ix++) {
    const vx = (ix / segX) * 2 - 1;
    const x = warpTerrainCoord(vx, TERRAIN_HALF_W);

    const baseY = groundHeightAt(x, z);
    const sdf = pathSdfAt(x, z);
    const rut = pathRutFactor(x, z);

    // Subtle physical depression in road wheel ruts & gentle road crown (stays flush at y=0 under fortress)
    const rutDip = baseY === 0 ? -rut * 0.026 : 0;
    const y = baseY + rutDip;

    const radial = Math.hypot(x, z);
    const normEps = Math.min(2.2, 0.55 + Math.max(0, radial - 35) * 0.015);
    const n = groundNormalAt(x, z, normEps);
    const duff = forestDensityAt(x, z);

    positions[vIdx * 3] = x;
    positions[vIdx * 3 + 1] = y;
    positions[vIdx * 3 + 2] = z;

    normals[vIdx * 3] = n.x;
    normals[vIdx * 3 + 1] = n.y;
    normals[vIdx * 3 + 2] = n.z;

    uvs[vIdx * 2] = x * 0.14;
    uvs[vIdx * 2 + 1] = z * 0.14;

    terrainData[vIdx * 4] = sdf;
    terrainData[vIdx * 4 + 1] = rut;
    terrainData[vIdx * 4 + 2] = duff;
    terrainData[vIdx * 4 + 3] = baseY;
    vIdx++;
  }
}

function createPhotorealTerrain(
  envTex: EnvironmentTextures,
  shared: SharedEnvUniforms,
  terrainReaction: TerrainReactionController,
  envShadowMap: THREE.DataTexture,
  isSoftwareGl: boolean,
): {
  group: THREE.Group;
  chunks: TerrainChunk[];
  disposables: Array<{ dispose: () => void }>;
} {
  const chunksX = 12;
  const chunksZ = 12;
  const tileQuadsX = isSoftwareGl ? 16 : 24;
  const tileQuadsZ = isSoftwareGl ? 14 : 20;
  const segX = chunksX * tileQuadsX;
  const segZ = chunksZ * tileQuadsZ;

  const vertCount = (segX + 1) * (segZ + 1);
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  // aTerrainData: x = pathSdf, y = rutFactor, z = forestDuffMask, w = worldY
  const terrainData = new Float32Array(vertCount * 4);

  for (let iz = 0; iz <= segZ; iz++) {
    sampleTerrainGridRow(iz, segX, segZ, positions, normals, uvs, terrainData);
  }

  return finalizePhotorealTerrain(
    envTex,
    shared,
    terrainReaction,
    envShadowMap,
    isSoftwareGl,
    chunksX,
    chunksZ,
    tileQuadsX,
    tileQuadsZ,
    segX,
    positions,
    normals,
    uvs,
    terrainData,
  );
}

async function createPhotorealTerrainAsync(
  envTex: EnvironmentTextures,
  shared: SharedEnvUniforms,
  terrainReaction: TerrainReactionController,
  envShadowMap: THREE.DataTexture,
  isSoftwareGl: boolean,
  yieldFn: () => Promise<void>,
): Promise<{
  group: THREE.Group;
  chunks: TerrainChunk[];
  disposables: Array<{ dispose: () => void }>;
}> {
  const chunksX = 12;
  const chunksZ = 12;
  const tileQuadsX = isSoftwareGl ? 16 : 24;
  const tileQuadsZ = isSoftwareGl ? 14 : 20;
  const segX = chunksX * tileQuadsX;
  const segZ = chunksZ * tileQuadsZ;

  const vertCount = (segX + 1) * (segZ + 1);
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const terrainData = new Float32Array(vertCount * 4);

  let sliceStart = performance.now();
  for (let iz = 0; iz <= segZ; iz++) {
    sampleTerrainGridRow(iz, segX, segZ, positions, normals, uvs, terrainData);
    if ((iz & 7) === 7 && performance.now() - sliceStart >= 10) {
      await yieldFn();
      sliceStart = performance.now();
    }
  }
  await yieldFn();

  return finalizePhotorealTerrain(
    envTex,
    shared,
    terrainReaction,
    envShadowMap,
    isSoftwareGl,
    chunksX,
    chunksZ,
    tileQuadsX,
    tileQuadsZ,
    segX,
    positions,
    normals,
    uvs,
    terrainData,
  );
}

function blendGridNormalsForOuterMountains(
  segX: number,
  segZ: number,
  positions: Float32Array,
  normals: Float32Array,
): void {
  const row = segX + 1;
  const gridNormals = new Float32Array(normals.length);
  gridNormals.set(normals);

  for (let iz = 1; iz < segZ; iz++) {
    for (let ix = 1; ix < segX; ix++) {
      const idx = iz * row + ix;
      const x = positions[idx * 3];
      const z = positions[idx * 3 + 2];
      const radial = Math.hypot(x, z);
      if (radial <= 28.0) continue;

      const iL = idx - 1;
      const iR = idx + 1;
      const iU = idx - row;
      const iD = idx + row;

      const txX = positions[iR * 3] - positions[iL * 3];
      const txY = positions[iR * 3 + 1] - positions[iL * 3 + 1];
      const txZ = positions[iR * 3 + 2] - positions[iL * 3 + 2];

      const tzX = positions[iD * 3] - positions[iU * 3];
      const tzY = positions[iD * 3 + 1] - positions[iU * 3 + 1];
      const tzZ = positions[iD * 3 + 2] - positions[iU * 3 + 2];

      // (+Z) x (+X) = +Y upward surface normal matching actual tessellated quads
      let nx = tzY * txZ - tzZ * txY;
      let ny = tzZ * txX - tzX * txZ;
      let nz = tzX * txY - tzY * txX;
      const len = Math.hypot(nx, ny, nz) || 1;
      nx /= len;
      ny /= len;
      nz /= len;

      const t = Math.min(1, Math.max(0, (radial - 28.0) / 18.0));
      const bx = normals[idx * 3] * (1 - t) + nx * t;
      const by = normals[idx * 3 + 1] * (1 - t) + ny * t;
      const bz = normals[idx * 3 + 2] * (1 - t) + nz * t;
      const bLen = Math.hypot(bx, by, bz) || 1;
      gridNormals[idx * 3] = bx / bLen;
      gridNormals[idx * 3 + 1] = by / bLen;
      gridNormals[idx * 3 + 2] = bz / bLen;
    }
  }

  // Preserve crisp alpine ridge creases on outer mountain vertices (minimal 18% micro-tame only on extreme peaks)
  normals.set(gridNormals);
  for (let iz = 1; iz < segZ; iz++) {
    for (let ix = 1; ix < segX; ix++) {
      const idx = iz * row + ix;
      const x = positions[idx * 3];
      const z = positions[idx * 3 + 2];
      const radial = Math.hypot(x, z);
      if (radial <= 56.0) continue;

      const smoothW = Math.min(0.18, ((radial - 56.0) / 48.0) * 0.18);
      const iL = (idx - 1) * 3;
      const iR = (idx + 1) * 3;
      const iU = (idx - row) * 3;
      const iD = (idx + row) * 3;
      const c = idx * 3;

      const avgX = gridNormals[c] * 0.72 + (gridNormals[iL] + gridNormals[iR] + gridNormals[iU] + gridNormals[iD]) * 0.07;
      const avgY = gridNormals[c + 1] * 0.72 + (gridNormals[iL + 1] + gridNormals[iR + 1] + gridNormals[iU + 1] + gridNormals[iD + 1]) * 0.07;
      const avgZ = gridNormals[c + 2] * 0.72 + (gridNormals[iL + 2] + gridNormals[iR + 2] + gridNormals[iU + 2] + gridNormals[iD + 2]) * 0.07;

      const sx = gridNormals[c] * (1 - smoothW) + avgX * smoothW;
      const sy = gridNormals[c + 1] * (1 - smoothW) + avgY * smoothW;
      const sz = gridNormals[c + 2] * (1 - smoothW) + avgZ * smoothW;
      const sLen = Math.hypot(sx, sy, sz) || 1;
      normals[c] = sx / sLen;
      normals[c + 1] = sy / sLen;
      normals[c + 2] = sz / sLen;
    }
  }
}

const ENV_SHADOW_MIN_X = -105;
const ENV_SHADOW_MAX_X = 105;
const ENV_SHADOW_MIN_Z = -85;
const ENV_SHADOW_MAX_Z = 85;

function buildEnvShadowMapTexture(
  trees: TreePlacement[],
  rocks: RockPlacement[],
): THREE.DataTexture {
  const size = 512;
  const shadowBuf = new Float32Array(size * size);
  const aoBuf = new Float32Array(size * size);
  shadowBuf.fill(1.0);
  aoBuf.fill(1.0);

  const spanX = ENV_SHADOW_MAX_X - ENV_SHADOW_MIN_X;
  const spanZ = ENV_SHADOW_MAX_Z - ENV_SHADOW_MIN_Z;
  const sunX = 0.65;
  const sunY = 0.32;
  const sunZ = 0.68;
  const projX = -sunX / sunY;
  const projZ = -sunZ / sunY;
  const sLen = Math.hypot(projX, projZ) || 1;
  const dirX = projX / sLen;
  const dirZ = projZ / sLen;
  const perpX = -dirZ;
  const perpZ = dirX;

  const stampEllipse = (
    buf: Float32Array,
    cx: number,
    cz: number,
    rx: number,
    rz: number,
    darkness: number,
    dappleAmp: number,
    seed: number,
  ) => {
    const maxR = Math.max(rx, rz);
    const x0 = Math.max(0, Math.floor(((cx - maxR - ENV_SHADOW_MIN_X) / spanX) * (size - 1)));
    const x1 = Math.min(size - 1, Math.ceil(((cx + maxR - ENV_SHADOW_MIN_X) / spanX) * (size - 1)));
    const z0 = Math.max(0, Math.floor(((cz - maxR - ENV_SHADOW_MIN_Z) / spanZ) * (size - 1)));
    const z1 = Math.min(size - 1, Math.ceil(((cz + maxR - ENV_SHADOW_MIN_Z) / spanZ) * (size - 1)));
    const invRx = 1 / Math.max(0.15, rx);
    const invRz = 1 / Math.max(0.15, rz);

    for (let gz = z0; gz <= z1; gz++) {
      const wz = ENV_SHADOW_MIN_Z + (gz / (size - 1)) * spanZ;
      const dz = wz - cz;
      for (let gx = x0; gx <= x1; gx++) {
        const wx = ENV_SHADOW_MIN_X + (gx / (size - 1)) * spanX;
        const dx = wx - cx;
        const along = (dx * dirX + dz * dirZ) * invRx;
        const across = (dx * perpX + dz * perpZ) * invRz;
        const d2 = along * along + across * across;
        if (d2 >= 1.0) continue;
        const d = Math.sqrt(d2);
        const edge = 1.0 - d * d * (3.0 - 2.0 * d);
        let dapple = 1.0;
        if (dappleAmp > 0) {
          dapple =
            1.0 -
            dappleAmp *
              (0.5 + 0.5 * Math.sin(wx * 2.1 + seed) * Math.cos(wz * 2.3 - seed * 0.7));
        }
        const val = 1.0 - (1.0 - darkness) * edge * dapple;
        const idx = gz * size + gx;
        if (val < buf[idx]) buf[idx] = val;
      }
    }
  };

  for (let i = 0; i < trees.length; i++) {
    const t = trees[i];
    const aoR = Math.max(1.5, t.trunkBaseRadius * t.scale * 3.5);
    stampEllipse(aoBuf, t.x, t.z, aoR, aoR, 0.18, 0.0, i * 1.7);

    const slopeSlope = t.height * t.scaleY * 0.52;
    const midOff = slopeSlope * 0.36;
    const crownOff = slopeSlope * 0.80;
    const crownR = t.crownRadius * t.scale * (t.species === 'pine' ? 0.90 : 0.84);
    const trunkShadowDark = t.species === 'sakura' ? 0.24 : 0.16;
    const crownShadowDark = t.species === 'sakura' ? 0.16 : 0.12;

    // Trunk anchor shadow connecting base cleanly to main canopy shadow
    stampEllipse(
      shadowBuf,
      t.x + dirX * midOff * 0.72,
      t.z + dirZ * midOff * 0.72,
      Math.max(1.3, midOff * 0.76),
      Math.max(0.85, t.trunkBaseRadius * t.scale * 1.9),
      trunkShadowDark,
      0.06,
      i * 3.1,
    );
    // Main foliage crown directional shadow
    stampEllipse(
      shadowBuf,
      t.x + dirX * crownOff,
      t.z + dirZ * crownOff,
      crownR * 1.38,
      crownR * 0.98,
      crownShadowDark,
      t.species === 'sakura' ? 0.15 : 0.12,
      i * 5.3,
    );
  }

  for (let i = 0; i < rocks.length; i++) {
    const r = rocks[i];
    const aoR = Math.max(0.9, r.boundRadius * 1.42);
    stampEllipse(aoBuf, r.x, r.z, aoR, aoR, 0.18, 0.0, 0);

    const castDist = r.scaleY * 0.68;
    const castR = Math.max(0.75, r.boundRadius * 0.94);
    stampEllipse(
      shadowBuf,
      r.x + dirX * castDist,
      r.z + dirZ * castDist,
      castR * 1.32,
      castR * 0.96,
      0.20,
      0.0,
      0,
    );
  }

  const rgba = new Uint8Array(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const o = i * 4;
    rgba[o] = Math.round(Math.min(1, Math.max(0.14, shadowBuf[i])) * 255);
    rgba[o + 1] = Math.round(Math.min(1, Math.max(0.16, aoBuf[i])) * 255);
    rgba[o + 2] = 255;
    rgba[o + 3] = 255;
  }

  const tex = new THREE.DataTexture(rgba, size, size, THREE.RGBAFormat);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.colorSpace = THREE.NoColorSpace;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function finalizePhotorealTerrain(
  envTex: EnvironmentTextures,
  shared: SharedEnvUniforms,
  terrainReaction: TerrainReactionController,
  envShadowMap: THREE.DataTexture,
  isSoftwareGl: boolean,
  chunksX: number,
  chunksZ: number,
  tileQuadsX: number,
  tileQuadsZ: number,
  segX: number,
  positions: Float32Array,
  normals: Float32Array,
  uvs: Float32Array,
  terrainData: Float32Array,
): {
  group: THREE.Group;
  chunks: TerrainChunk[];
  disposables: Array<{ dispose: () => void }>;
} {
  blendGridNormalsForOuterMountains(segX, chunksZ * tileQuadsZ, positions, normals);

  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: envTex.meadow.map,
    normalMap: envTex.meadow.normalMap,
    normalScale: new THREE.Vector2(1.22, 1.22),
    roughness: 0.94,
    metalness: 0.0,
    envMapIntensity: 0.34,
    fog: false,
  });

  mat.customProgramCacheKey = () => (isSoftwareGl ? 'photoreal-alpine-terrain-v11-sw' : 'photoreal-alpine-terrain-v11-gpu');
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = shared.uTime;
    shader.uniforms.uSunDir = shared.uSunDir;
    shader.uniforms.uSunColor = shared.uSunColor;
    shader.uniforms.uHazeHorizon = shared.uHazeHorizon;
    shader.uniforms.uHazeZenith = shared.uHazeZenith;
    shader.uniforms.uFogColor = shared.uFogColor;
    shader.uniforms.uCamPos = shared.uCamPos;
    shader.uniforms.uTerrainImpacts = terrainReaction.uniforms.uTerrainImpacts;
    shader.uniforms.uTerrainImpactMeta = terrainReaction.uniforms.uTerrainImpactMeta;
    shader.uniforms.uTerrainWaves = terrainReaction.uniforms.uTerrainWaves;
    shader.uniforms.uTerrainWaveMeta = terrainReaction.uniforms.uTerrainWaveMeta;
    shader.uniforms.uTerrainReactionCounts = terrainReaction.uniforms.uTerrainReactionCounts;
    shader.uniforms.uTerrainFieldTex = terrainReaction.uniforms.uTerrainFieldTex;
    shader.uniforms.uTerrainFieldBounds = terrainReaction.uniforms.uTerrainFieldBounds;
    shader.uniforms.uTerrainFieldSize = terrainReaction.uniforms.uTerrainFieldSize;
    shader.uniforms.uTerrainModActiveBounds = terrainReaction.uniforms.uTerrainModActiveBounds;
    shader.uniforms.uEnvShadowMap = { value: envShadowMap };
    shader.uniforms.uEnvShadowBounds = {
      value: new THREE.Vector4(
        ENV_SHADOW_MIN_X,
        ENV_SHADOW_MIN_Z,
        1 / (ENV_SHADOW_MAX_X - ENV_SHADOW_MIN_X),
        1 / (ENV_SHADOW_MAX_Z - ENV_SHADOW_MIN_Z),
      ),
    };

    shader.uniforms.uDirtMap = { value: envTex.dirt.map };
    shader.uniforms.uRockMap = { value: envTex.cliffRock.map };
    shader.uniforms.uDuffMap = { value: envTex.forestDuff.map };
    shader.uniforms.uDirtNrm = { value: envTex.dirt.normalMap };
    shader.uniforms.uRockNrm = { value: envTex.cliffRock.normalMap };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute vec4 aTerrainData;
        uniform vec4 uTerrainImpacts[${MAX_TERRAIN_IMPACTS}];
        uniform vec4 uTerrainImpactMeta[${MAX_TERRAIN_IMPACTS}];
        uniform vec4 uTerrainWaves[${MAX_TERRAIN_WAVES}];
        uniform vec4 uTerrainWaveMeta[${MAX_TERRAIN_WAVES}];
        uniform vec2 uTerrainReactionCounts;
        uniform sampler2D uTerrainFieldTex;
        uniform vec4 uTerrainFieldBounds;
        uniform vec2 uTerrainFieldSize;
        uniform vec4 uTerrainModActiveBounds;
        varying vec3 vEnvWorldPos;
        varying vec3 vTerrainWorldNrm;
        varying vec4 vTerrainData;

        vec4 sampleFieldTexBilinearV(vec2 wp) {
          vec2 uv = (wp - uTerrainFieldBounds.xy) * uTerrainFieldBounds.zw;
          if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return vec4(0.0);
          vec2 maxIdx = uTerrainFieldSize - 1.0;
          vec2 f = clamp(uv * maxIdx, vec2(0.0), maxIdx - vec2(0.001));
          ivec2 i0 = ivec2(floor(f));
          ivec2 i1 = min(i0 + ivec2(1, 1), ivec2(maxIdx));
          vec2 t = fract(f);
          vec4 c00 = texelFetch(uTerrainFieldTex, i0, 0);
          vec4 c10 = texelFetch(uTerrainFieldTex, ivec2(i1.x, i0.y), 0);
          vec4 c01 = texelFetch(uTerrainFieldTex, ivec2(i0.x, i1.y), 0);
          vec4 c11 = texelFetch(uTerrainFieldTex, i1, 0);
          return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
        }

        // Returns vec3(heightDisp, dDisp/dX, dDisp/dZ) using unlimited PersistentTerrainField + live Rayleigh waves
        vec3 evalTerrainReactionDispAndGrad(vec2 wp) {
          vec4 fC = sampleFieldTexBilinearV(wp);
          float dispC = fC.r + fC.g * 0.72;
          float eps = 0.14;
          vec4 fR = sampleFieldTexBilinearV(wp + vec2(eps, 0.0));
          vec4 fU = sampleFieldTexBilinearV(wp + vec2(0.0, eps));
          vec2 fieldGrad = vec2(
            ((fR.r + fR.g * 0.72) - dispC) / eps,
            ((fU.r + fU.g * 0.72) - dispC) / eps
          );

          float waveSum = 0.0;
          vec2 waveGrad = vec2(0.0);
          if (uTerrainReactionCounts.y > 0.5) {
            for (int j = 0; j < ${MAX_TERRAIN_WAVES}; j++) {
              if (float(j) >= uTerrainReactionCounts.y) break;
              vec4 w = uTerrainWaves[j];
              if (w.w <= 0.001) continue;
              vec2 diff = wp - w.xy;
              float dist = length(diff);
              float width = max(0.25, uTerrainWaveMeta[j].x);
              float delta = dist - w.z;
              if (abs(delta) > width * 2.2) continue;
              float tw = delta / width;
              float env = exp(-tw * tw);
              float arg = tw * 2.8274;
              float cP = cos(arg);
              float sP = sin(arg);
              waveSum += w.w * env * cP;
              vec2 radDir = dist > 0.002 ? diff / dist : vec2(0.0);
              float dWaveDr = w.w * env * (cP * (-2.0 * tw / width) - sP * (2.8274 / width));
              waveGrad += radDir * dWaveDr;
            }
          }

          float padMask = smoothstep(1.6, 3.4, length(wp - vec2(-19.5, 0.0)));
          float disp = dispC + clamp(waveSum, -0.32, 0.32) * padMask;
          vec2 grad = fieldGrad + waveGrad * padMask;
          return vec3(disp, grad.x, grad.y);
        }`,
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
        float tDispC = 0.0;
        if (uTerrainModActiveBounds.x <= uTerrainModActiveBounds.z) {
          vec2 tWpV = (modelMatrix * vec4(position, 1.0)).xz;
          if (
            tWpV.x >= uTerrainModActiveBounds.x &&
            tWpV.x <= uTerrainModActiveBounds.z &&
            tWpV.y >= uTerrainModActiveBounds.y &&
            tWpV.y <= uTerrainModActiveBounds.w
          ) {
            vec3 tReact = evalTerrainReactionDispAndGrad(tWpV);
            tDispC = tReact.x;
            objectNormal = normalize(objectNormal + vec3(-tReact.y, 0.0, -tReact.z));
          }
        }`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        transformed.y += tDispC;
        vTerrainData = aTerrainData;
        vEnvWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
        vTerrainWorldNrm = normalize(mat3(modelMatrix) * objectNormal);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uHazeHorizon;
        uniform vec3 uHazeZenith;
        uniform vec3 uFogColor;
        uniform vec3 uCamPos;
        uniform vec4 uTerrainImpacts[${MAX_TERRAIN_IMPACTS}];
        uniform vec4 uTerrainImpactMeta[${MAX_TERRAIN_IMPACTS}];
        uniform vec4 uTerrainWaves[${MAX_TERRAIN_WAVES}];
        uniform vec4 uTerrainWaveMeta[${MAX_TERRAIN_WAVES}];
        uniform vec2 uTerrainReactionCounts;
        uniform sampler2D uTerrainFieldTex;
        uniform vec4 uTerrainFieldBounds;
        uniform vec2 uTerrainFieldSize;
        uniform vec4 uTerrainModActiveBounds;
        uniform sampler2D uDirtMap;
        uniform sampler2D uRockMap;
        uniform sampler2D uDuffMap;
        uniform sampler2D uDirtNrm;
        uniform sampler2D uRockNrm;
        uniform sampler2D uEnvShadowMap;
        uniform vec4 uEnvShadowBounds;
        varying vec3 vEnvWorldPos;
        varying vec3 vTerrainWorldNrm;
        varying vec4 vTerrainData;

        float tHash21(vec2 p) {
          p = fract(p * vec2(123.34, 456.21));
          p += dot(p, p + 45.32);
          return fract(p.x * p.y);
        }

        float tValueNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
          return mix(
            mix(tHash21(i), tHash21(i + vec2(1.0, 0.0)), u.x),
            mix(tHash21(i + vec2(0.0, 1.0)), tHash21(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }

        float tFbm2(vec2 p) {
          float v = 0.0;
          float a = 0.5;
          mat2 m = mat2(0.80, -0.60, 0.60, 0.80);
          for (int k = 0; k < 3; k++) {
            v += a * tValueNoise(p);
            p = m * p * 2.04 + vec2(17.1, 31.7);
            a *= 0.5;
          }
          return v;
        }

        float tRidgedFbm2(vec2 p) {
          float v = 0.0;
          float a = 0.54;
          float weight = 1.0;
          mat2 m = mat2(0.80, -0.60, 0.60, 0.80);
          for (int k = 0; k < 3; k++) {
            float n = 1.0 - abs(tValueNoise(p) * 2.0 - 1.0);
            n = n * n * weight;
            weight = clamp(n * 1.45, 0.16, 1.0);
            v += a * n;
            p = m * p * 2.12 + vec2(11.3, 27.9);
            a *= 0.48;
          }
          return v;
        }

        // Returns vec4(edgeDist = d2 - d1, cellHashX, cellHashY, d1) for 3D-tilted shattered crust slabs & jagged fractures
        vec4 tVoronoiCrack(vec2 p) {
          vec2 n = floor(p);
          vec2 f = fract(p);
          float d1 = 8.0;
          float d2 = 8.0;
          vec2 idHash = vec2(0.5);
          for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
              vec2 g = vec2(float(i), float(j));
              vec2 o = vec2(
                tHash21(n + g + vec2(1.7, 9.2)),
                tHash21(n + g + vec2(8.3, 2.8))
              );
              vec2 r = g + o - f;
              float d = dot(r, r);
              if (d < d1) {
                d2 = d1;
                d1 = d;
                idHash = o;
              } else if (d < d2) {
                d2 = d;
              }
            }
          }
          return vec4(sqrt(d2) - sqrt(d1), idHash.x, idHash.y, sqrt(d1));
        }

        // Dual-scale stochastic anti-tiling sampler with negative mip bias for crisp turf/gravel detail
        vec3 sampleAntiTile(sampler2D tex, vec2 wp, float scale, float antiWeight) {
          vec2 uvA = wp * scale;
          vec3 cA = texture2D(tex, uvA, -0.5).rgb;
          if (antiWeight < 0.02) return cA;
          mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
          vec2 uvB = (rot * wp) * (scale * 0.618) + vec2(17.3, 9.1);
          float blend = smoothstep(0.24, 0.76, tValueNoise(wp * (scale * 0.22))) * antiWeight;
          vec3 cB = texture2D(tex, uvB, -0.5).rgb;
          return mix(cA, cB, blend);
        }

        // Triplanar stratified rock sampler (prevents steep distant mountain cliffs from stretching vertically)
        vec3 sampleTriplanar(sampler2D tex, vec3 wp, vec3 wn, float scale) {
          vec3 w = pow(abs(wn), vec3(4.0));
          w /= max(w.x + w.y + w.z, 0.0001);
          vec3 res = vec3(0.0);
          if (w.x > 0.06) res += texture2D(tex, wp.zy * scale, -0.5).rgb * w.x;
          if (w.y > 0.06) res += texture2D(tex, wp.xz * scale, -0.5).rgb * w.y;
          if (w.z > 0.06) res += texture2D(tex, wp.xy * scale, -0.5).rgb * w.z;
          return res;
        }

        vec3 sampleTriplanarNormalPerturb(sampler2D tex, vec3 wp, vec3 wn, float scale) {
          vec3 w = pow(abs(wn), vec3(4.0));
          w /= max(w.x + w.y + w.z, 0.0001);
          vec3 perturb = vec3(0.0);
          if (w.x > 0.06) {
            vec3 tx = texture2D(tex, wp.zy * scale, -0.5).xyz * 2.0 - 1.0;
            perturb += vec3(0.0, tx.y, tx.x) * w.x;
          }
          if (w.y > 0.06) {
            vec3 ty = texture2D(tex, wp.xz * scale, -0.5).xyz * 2.0 - 1.0;
            perturb += vec3(ty.x, 0.0, ty.y) * w.y;
          }
          if (w.z > 0.06) {
            vec3 tz = texture2D(tex, wp.xy * scale, -0.5).xyz * 2.0 - 1.0;
            perturb += vec3(tz.x, tz.y, 0.0) * w.z;
          }
          return perturb;
        }

        // Manual WebGL2/SwiftShader-safe bilinear field lookup + nearest packed kind/seed
        vec4 sampleTerrainFieldF(vec2 wp, out float outPackedKind) {
          outPackedKind = 0.0;
          vec2 uv = (wp - uTerrainFieldBounds.xy) * uTerrainFieldBounds.zw;
          if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return vec4(0.0);
          vec2 maxIdx = uTerrainFieldSize - 1.0;
          vec2 f = clamp(uv * maxIdx, vec2(0.0), maxIdx - vec2(0.001));
          ivec2 i0 = ivec2(floor(f));
          ivec2 i1 = min(i0 + ivec2(1, 1), ivec2(maxIdx));
          vec2 t = fract(f);
          vec4 c00 = texelFetch(uTerrainFieldTex, i0, 0);
          vec4 c10 = texelFetch(uTerrainFieldTex, ivec2(i1.x, i0.y), 0);
          vec4 c01 = texelFetch(uTerrainFieldTex, ivec2(i0.x, i1.y), 0);
          vec4 c11 = texelFetch(uTerrainFieldTex, i1, 0);
          ivec2 iNear = ivec2(clamp(floor(f + 0.5), vec2(0.0), maxIdx));
          outPackedKind = texelFetch(uTerrainFieldTex, iNear, 0).a;
          return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
        }

        // Crater micro-relief heightfield for Parallax Occlusion Mapping (Voronoi fractured slabs + strata steps)
        float evalCraterPomHeightFast(vec2 p, vec2 warpOff, float pitDepthFactor, float seedVal) {
          vec4 vor = tVoronoiCrack(p * 2.25 + warpOff);
          float crackMask = 1.0 - smoothstep(0.015, 0.11, vor.x);
          float slabTiltH = (vor.y - 0.5) * 0.24 + (vor.z - 0.5) * 0.14;
          float clods = (tValueNoise(p * 9.5 + seedVal) - 0.5) * 0.22;
          return clamp(0.62 + slabTiltH * pitDepthFactor + clods * 0.65 - crackMask * 0.60, 0.0, 1.0);
        }

        float evalCraterPomHeight(vec2 p, vec2 warpOff, float pitDepthFactor, float seedVal, out vec4 outVor, out float outFissure) {
          outVor = tVoronoiCrack(p * 2.25 + warpOff);
          float ridgeA = abs(tFbm2(p * 2.5 + warpOff * 1.2 + seedVal) - 0.5) * 2.0;
          float ridgeB = abs(tFbm2(p * 5.8 - warpOff * 0.85 - seedVal) - 0.5) * 2.0;
          float crackMask = clamp((1.0 - smoothstep(0.015, 0.11, outVor.x)) + (1.0 - smoothstep(0.012, 0.085, ridgeA)) * 0.78 + (1.0 - smoothstep(0.010, 0.065, ridgeB)) * 0.45, 0.0, 1.0);
          outFissure = crackMask;
          float slabTiltH = (outVor.y - 0.5) * 0.24 + (outVor.z - 0.5) * 0.14;
          float clods = (tValueNoise(p * 9.5 + seedVal) - 0.5) * 0.22;
          float strataTerrace = sin(pitDepthFactor * 16.0 + tFbm2(p * 1.6) * 2.4) * 0.14;
          return clamp(0.62 + slabTiltH * pitDepthFactor + clods * 0.65 + strataTerrace * pitDepthFactor - crackMask * 0.60, 0.0, 1.0);
        }`,
      )
      .replace(
        '#include <map_fragment>',
        `
        vec2 wp = vEnvWorldPos.xz;
        vec3 wn = normalize(vTerrainWorldNrm);
        float sdf = vTerrainData.x;
        float rut = vTerrainData.y;
        float duffWeight = vTerrainData.z;
        float worldH = vTerrainData.w;

        float tCamDist = length(vEnvWorldPos - uCamPos);
        float detailFade = 1.0 - smoothstep(26.0, 68.0, tCamDist);
        float farMacroFade = smoothstep(42.0, 110.0, tCamDist);

        // Multi-scale macro landscape variation (high-frequency noise fades out cleanly with distance)
        float macroA = tValueNoise(wp * 0.036);
        float macroB = tValueNoise(wp * 0.115 + vec2(11.4, -7.2));
        float detailNoise = 0.5;
        float edgeBreak = 0.0;
        if (detailFade > 0.01) {
          detailNoise = tValueNoise(wp * 0.52) * detailFade + 0.5 * (1.0 - detailFade);
          edgeBreak = ((tValueNoise(wp * 0.95) - 0.5) * 0.72 + (tValueNoise(wp * 2.4) - 0.5) * 0.28) * detailFade;
        }

        // Compute layer masks first so unused PBR layers skip texture sampling completely
        float duffMask = clamp(duffWeight * (0.64 + 0.42 * macroB) + smoothstep(0.62, 0.88, macroB) * smoothstep(3.5, 16.0, worldH) * 0.22, 0.0, 0.86);
        float slopeRaw = clamp((0.88 - wn.y) * 4.2, 0.0, 1.0);
        float ridgeRock = smoothstep(14.0, 34.0, worldH) * (0.45 + 0.55 * macroA);
        float rockMask = clamp(max(slopeRaw, ridgeRock * 0.82) + (detailNoise - 0.5) * 0.14 * detailFade, 0.0, 1.0);
        float perturbedSdf = sdf + edgeBreak;
        float roadMask = 1.0 - smoothstep(-0.65, 0.65, perturbedSdf);

        // Attenuate dual-tap anti-tiling smoothly into the far mountain ridges (>115m) where sub-pixel
        float tAntiWeight = 1.0 - smoothstep(45.0, 115.0, tCamDist);

        // Base alpine meadow layer (skipped only on solid steep cliff face)
        vec3 grassCol = vec3(0.22, 0.30, 0.11);
        if (rockMask < 0.96) {
          vec3 nearGrass = sampleAntiTile(map, wp, 0.27, tAntiWeight);
          vec3 farGrass = mix(nearGrass, vec3(0.13, 0.24, 0.08), farMacroFade * 0.36);
          float meadowTuft = (tValueNoise(wp * 2.65) - 0.5) * 0.18 * smoothstep(12.0, 42.0, tCamDist);
          grassCol = farGrass * (1.0 + meadowTuft);
          vec3 dryMeadowTint = vec3(1.16, 1.04, 0.78);
          vec3 lushMeadowTint = vec3(0.82, 0.99, 0.76);
          grassCol *= mix(lushMeadowTint, dryMeadowTint, smoothstep(0.28, 0.78, macroA * 0.68 + macroB * 0.32));
          grassCol = mix(grassCol, grassCol * vec3(1.10, 1.05, 0.88), smoothstep(6.0, 26.0, worldH) * 0.35);
        }

        float hGrass = dot(grassCol, vec3(0.3, 0.6, 0.1)) * 1.15;
        vec3 groundCol = grassCol;
        float groundH = hGrass;
        float duffHBlend = 0.0;
        float tMountainSnow = 0.0;

        // 1. Blend Shaded Forest Floor Pine Duff with moss patches, pine-needle litter & dappled forest sunlight
        if (duffMask > 0.02 && rockMask < 0.94) {
          vec3 duffCol = sampleAntiTile(uDuffMap, wp, 0.23, tAntiWeight);
          float mossPatch = smoothstep(0.42, 0.76, tValueNoise(wp * 0.34 + vec2(3.7, -9.1)));
          float needleLitter = smoothstep(0.42, 0.82, tValueNoise(wp * 1.15 - vec2(5.1, 2.3)));
          float dappleSun = smoothstep(0.34, 0.72, tValueNoise(wp * 0.42 + vec2(4.2, -2.7)));
          float gritDuff = (tValueNoise(wp * 3.8) - 0.5) * 0.18 * (1.0 - smoothstep(28.0, 85.0, tCamDist));
          vec3 forestDuffCol = duffCol * (0.94 + gritDuff);
          forestDuffCol = mix(forestDuffCol, vec3(0.10, 0.19, 0.05), mossPatch * 0.52);
          forestDuffCol = mix(forestDuffCol, vec3(0.25, 0.17, 0.08), needleLitter * 0.32 * (1.0 - mossPatch * 0.65));
          forestDuffCol *= mix(0.68, 1.32, dappleSun * (1.0 - duffMask * 0.22));
          float hDuff = dot(forestDuffCol, vec3(0.45, 0.4, 0.15)) * 1.15;
          duffHBlend = smoothstep(-0.15, 0.15, (duffMask + hDuff * 0.24) - ((1.0 - duffMask) + hGrass * 0.24));
          groundCol = mix(groundCol, forestDuffCol, duffHBlend);
          groundH = mix(groundH, hDuff, duffHBlend);
        }

        // 2. Slope & High-Ridge Stratified Alpine Granite Rock (sharp fractured crags & cohesive glacial snowpack)
        if (rockMask > 0.02) {
          float rockMacroW = smoothstep(55.0, 155.0, tCamDist) * 0.48;
          vec3 rockNear = rockMacroW < 0.98 ? sampleTriplanar(uRockMap, vEnvWorldPos, wn, 0.13) : vec3(0.0);
          vec3 rockMacro = rockMacroW > 0.02 ? sampleTriplanar(uRockMap, vEnvWorldPos, wn, 0.055) : rockNear;
          vec3 rockCol = mix(rockNear, rockMacro, rockMacroW);
          float cragWarp = tValueNoise(wp * 0.09 + vec2(3.1, -4.7)) * 2.2;
          float strataRidge = abs(fract(vEnvWorldPos.y * 0.30 + vEnvWorldPos.x * 0.038 + cragWarp * 0.20) - 0.5) * 2.0;
          float areteField = tRidgedFbm2(wp * 0.095 + vec2(4.2, -3.1));
          float faultCrack = 1.0 - smoothstep(0.04, 0.22, abs(tValueNoise(wp * 0.24 + vec2(vEnvWorldPos.y * 0.06, -vEnvWorldPos.y * 0.04)) - 0.5) * 2.0);
          float creviceDark = mix(0.46, 1.34, smoothstep(0.18, 0.82, macroB * 0.60 + areteField * 0.40));
          rockCol *= (0.76 + strataRidge * 0.42) * creviceDark * (1.0 - faultCrack * 0.34);
          rockCol = mix(rockCol, rockCol * vec3(1.14, 1.02, 0.88), smoothstep(0.42, 0.78, macroA) * 0.44);

          // Cohesive alpine snowpack resting in high basins/hollows while steep granite arêtes shed snow cleanly
          float glacialHollow = (0.50 - areteField) * 0.22;
          float snowEdgeNoise = (tFbm2(wp * 0.18) - 0.5) * 0.12;
          float snowLineElev = smoothstep(23.5, 34.0, worldH + areteField * 3.0);
          float snowSlope = smoothstep(0.58, 0.67, wn.y + glacialHollow + snowEdgeNoise);
          float snowPocket = clamp(snowLineElev * snowSlope, 0.0, 1.0);
          float snowSparkle = smoothstep(0.76, 0.95, tValueNoise(wp * 9.5));
          vec3 cleanSnowCol = mix(vec3(0.83, 0.90, 0.99), vec3(0.98, 0.99, 1.0), smoothstep(0.30, 0.85, snowSlope));
          cleanSnowCol += vec3(0.12, 0.15, 0.18) * snowSparkle;
          rockCol = mix(rockCol, cleanSnowCol, snowPocket * 0.92);
          float hRock = dot(rockCol, vec3(0.34, 0.34, 0.32)) * 1.2;
          float rockHBlend = smoothstep(-0.12, 0.12, (rockMask + hRock * 0.24) - ((1.0 - rockMask) + groundH * 0.24));
          tMountainSnow = snowPocket * rockHBlend;
          groundCol = mix(groundCol, rockCol, rockHBlend);
          groundH = mix(groundH, hRock, rockHBlend);
        }

        // 3. Integrated SDF Dirt & Gravel Trail only near the road corridor
        float finalRoad = 0.0;
        if (roadMask > 0.01) {
          vec3 dirtCol = sampleAntiTile(uDirtMap, wp, 0.29, tAntiWeight) * vec3(0.95, 0.90, 0.84);
          float hDirt = dot(dirtCol, vec3(0.45, 0.35, 0.2)) * 1.2;
          float roadHBlend = smoothstep(-0.14, 0.14, (roadMask + hDirt * 0.32) - ((1.0 - roadMask) + groundH * 0.34));
          float centerStrip = exp(-pow((vEnvWorldPos.z - (sin(vEnvWorldPos.x * 0.115 + 0.25) * 0.52 + cos(vEnvWorldPos.x * 0.055) * 0.18)) * 1.45, 2.0));
          float sparseCenterGrass = centerStrip * smoothstep(0.54, 0.82, macroB * 0.6 + detailNoise * 0.4) * (1.0 - smoothstep(15.0, 21.0, abs(vEnvWorldPos.x - 1.2)));
          finalRoad = clamp(roadHBlend * (1.0 - sparseCenterGrass * 0.55), 0.0, 1.0);

          vec3 rutDirt = dirtCol * mix(1.0, 0.48, rut * 0.95);
          float shoulder = smoothstep(-0.2, 0.5, perturbedSdf) * (1.0 - smoothstep(0.5, 1.35, perturbedSdf));
          rutDirt = mix(rutDirt, rutDirt * vec3(1.10, 1.06, 0.96), shoulder * 0.38);
          groundCol = mix(groundCol, rutDirt, finalRoad);
        }

        // Baked hillside tree/boulder root contact AO & sun-cast directional shadow outside the real-time shadow frustum
        float tBakedHillShadow = 1.0;
        float tBakedRootAo = 1.0;
        vec2 envShUv = (wp - uEnvShadowBounds.xy) * uEnvShadowBounds.zw;
        if (envShUv.x >= 0.0 && envShUv.x <= 1.0 && envShUv.y >= 0.0 && envShUv.y <= 1.0) {
          vec2 envSh = texture2D(uEnvShadowMap, envShUv).rg;
          tBakedRootAo = mix(0.20, 1.0, envSh.g);
          float outFrustumX = max(smoothstep(-21.5, -25.5, wp.x), smoothstep(22.5, 26.5, wp.x));
          float outFrustumZ = max(smoothstep(-7.5, -11.5, wp.y), smoothstep(11.5, 15.5, wp.y));
          float bakedShadowBlend = clamp(max(outFrustumX, outFrustumZ), 0.0, 1.0);
          tBakedHillShadow = mix(1.0, envSh.r, bakedShadowBlend);
        }

        // Canopy shadow grounding, crisp foreground micro-contrast & macro ambient occlusion in valleys & road ruts
        float nearMicro = (tFbm2(wp * 5.2) - 0.5) * (0.14 + finalRoad * 0.12) * (1.0 - smoothstep(14.0, 44.0, tCamDist));
        groundCol *= (1.0 + nearMicro);
        float canopyShadow = 1.0 - duffHBlend * 0.28;
        float microAO = canopyShadow * tBakedRootAo * mix(0.66, 1.0, tBakedHillShadow) * mix(1.0, 0.70, rut * finalRoad) * mix(0.80, 1.04, clamp(wn.y * 0.65 + macroA * 0.35, 0.0, 1.0));

        // Dynamic persistent craters (unlimited), POM fractured bedrock strata, rubble piles & active Rayleigh waves
        float tCraterMud = 0.0;
        float tCraterGlass = 0.0;
        float tCraterCrackAO = 1.0;
        float tCraterCrackSpecKill = 0.0;
        vec2 tCraterReliefGrad = vec2(0.0);
        vec3 tReactionEmissive = vec3(0.0);
        if (
          uTerrainModActiveBounds.x <= uTerrainModActiveBounds.z &&
          wp.x >= uTerrainModActiveBounds.x &&
          wp.x <= uTerrainModActiveBounds.z &&
          wp.y >= uTerrainModActiveBounds.y &&
          wp.y <= uTerrainModActiveBounds.w
        ) {
          float packedFieldKind = 0.0;
          vec4 fieldSample = sampleTerrainFieldF(wp, packedFieldKind);
          float fieldDisp = fieldSample.r;
          float fieldRubble = fieldSample.g;
          float fieldScorch = fieldSample.b;

          if (fieldScorch > 0.012 || abs(fieldDisp) > 0.012 || fieldRubble > 0.015 || uTerrainReactionCounts.y > 0.5) {
            float scarPadMask = smoothstep(1.6, 3.3, length(wp - vec2(-19.5, 0.0)));
            vec3 tFreshSoil = sampleAntiTile(uDirtMap, wp, 0.24, tAntiWeight) * vec3(0.62, 0.50, 0.38);
            vec3 tCraterRock = sampleAntiTile(uRockMap, wp, 0.26, tAntiWeight);
            vec3 tScarCol = groundCol;
            float tScarTotal = 0.0;

            // 1. Render persistent crater & scorch geometry from DataTexture (unlimited craters)
            float pitMask = clamp((-fieldDisp) * 2.2, 0.0, 1.0);
            float rimMask = clamp(fieldDisp * 3.8, 0.0, 1.0);
            float persistentMask = clamp(max(fieldScorch, max(pitMask, rimMask)) * scarPadMask, 0.0, 1.0);

            if (persistentMask > 0.012) {
              float kind = packedFieldKind >= 0.05 ? floor(packedFieldKind) : 1.0;
              float seed = fract(packedFieldKind) * 37.7;

              // Crater-localized Parallax Occlusion Mapping (POM) for real recessed Voronoi trenches & bedrock ledges
              vec2 pomWp = wp;
              vec2 pomWarpOff = vec2(tFbm2(wp * 1.45 + seed), tFbm2(wp * 1.45 - seed * 1.3)) * 1.35;
              vec4 vorA = vec4(0.3, 0.5, 0.5, 0.2);
              float pomFissure = 0.0;
              float pomDepthH = 0.6;
              float sunSelfShadow = 1.0;

              if (tCamDist < 42.0) {
                ${
                  isSoftwareGl
                    ? `
                pomDepthH = evalCraterPomHeight(wp, pomWarpOff, max(0.25, pitMask), seed, vorA, pomFissure);
                float shSample = evalCraterPomHeightFast(wp + normalize(uSunDir.xz + vec2(0.0001)) * 0.14, pomWarpOff, max(0.25, pitMask), seed);
                sunSelfShadow = clamp(1.0 - max(0.0, shSample - pomDepthH - 0.06) * 1.45 * persistentMask, 0.36, 1.0);
                vec2 slabTilt = (vec2(vorA.y, vorA.z) - 0.5) * 0.34 * max(0.25, pitMask) * (1.0 - pomFissure * 0.75);
                tCraterReliefGrad += clamp(slabTilt * persistentMask, vec2(-0.78), vec2(0.78));`
                    : `
                vec3 vDirW = normalize(uCamPos - vEnvWorldPos);
                vec2 viewRayXZ = vDirW.xz / max(0.36, vDirW.y);
                float pomAmplitude = (0.16 + pitMask * 0.24) * (1.0 - smoothstep(26.0, 42.0, tCamDist)) * persistentMask;
                vec2 curWp = wp;
                if (pomAmplitude >= 0.015) {
                  int pomSteps = tCamDist < 16.0 ? 4 : (tCamDist < 30.0 ? 2 : 1);
                  float stepH = 1.0 / float(pomSteps);
                  vec2 stepUV = viewRayXZ * pomAmplitude * stepH;

                  float rayH = 1.0;
                  float prevRayH = 1.0;
                  float prevSurfH = 1.0;
                  float curSurfH = 1.0;
                  for (int s = 0; s < 4; s++) {
                    if (s >= pomSteps) break;
                    curSurfH = evalCraterPomHeightFast(curWp, pomWarpOff, max(0.25, pitMask), seed);
                    if (curSurfH >= rayH) {
                      float denom = max(0.001, (prevRayH - prevSurfH) + (curSurfH - rayH));
                      float wInterp = clamp((curSurfH - rayH) / denom, 0.0, 1.0);
                      curWp += stepUV * wInterp;
                      break;
                    }
                    prevRayH = rayH;
                    prevSurfH = curSurfH;
                    curWp -= stepUV;
                    rayH -= stepH;
                  }
                }
                pomWp = curWp;
                pomDepthH = evalCraterPomHeight(pomWp, pomWarpOff, max(0.25, pitMask), seed, vorA, pomFissure);

                // Directional sun self-shadowing across deep fractured ledges & cracks
                vec2 sunRayXZ = normalize(uSunDir.xz + vec2(0.0001)) * 0.16;
                float shMax = 0.0;
                int shadowSteps = tCamDist < 16.0 ? 2 : 1;
                for (int sh = 1; sh <= 2; sh++) {
                  if (sh > shadowSteps) break;
                  float shSample = evalCraterPomHeightFast(pomWp + sunRayXZ * float(sh) * 0.65, pomWarpOff, max(0.25, pitMask), seed);
                  shMax = max(shMax, shSample - pomDepthH - float(sh) * 0.08);
                }
                sunSelfShadow = clamp(1.0 - shMax * 1.45 * persistentMask, 0.34, 1.0);

                // Finite-difference POM normal perturbation (crisp jagged clods & rock ledges)
                float hEps = 0.042;
                float pomCenterFast = evalCraterPomHeightFast(pomWp, pomWarpOff, max(0.25, pitMask), seed);
                float hX = evalCraterPomHeightFast(pomWp + vec2(hEps, 0.0), pomWarpOff, max(0.25, pitMask), seed);
                float hZ = evalCraterPomHeightFast(pomWp + vec2(0.0, hEps), pomWarpOff, max(0.25, pitMask), seed);
                vec2 granGrad = vec2((hX - pomCenterFast) / hEps, (hZ - pomCenterFast) / hEps) * (0.36 + pitMask * 0.28);
                vec2 slabTilt = (vec2(vorA.y, vorA.z) - 0.5) * 0.28 * max(0.2, pitMask) * (1.0 - pomFissure * 0.8);
                float reliefFade = (1.0 - smoothstep(26.0, 42.0, tCamDist)) * persistentMask;
                tCraterReliefGrad += clamp((granGrad + slabTilt) * reliefFade, vec2(-0.88), vec2(0.88));`
                }
              } else {
                pomDepthH = evalCraterPomHeight(wp, pomWarpOff, max(0.25, pitMask), seed, vorA, pomFissure);
              }

              float fissure = clamp(pomFissure * persistentMask, 0.0, 1.0);
              float gravelSpeck = step(0.72, tValueNoise(pomWp * 22.0 + seed * 3.1));
              float rootFibers = smoothstep(0.48, 0.86, tValueNoise(pomWp * 16.0 + seed)) * rimMask;
              vec3 subsoilCol = mix(tFreshSoil * vec3(1.16, 0.82, 0.48), vec3(0.44, 0.41, 0.37), gravelSpeck * 0.52);
              vec3 bedrockCol = tCraterRock * vec3(0.46, 0.44, 0.43);

              vec3 strataCol = mix(tFreshSoil * 0.78, subsoilCol, clamp(rimMask * 0.85 + fieldScorch * 0.45, 0.0, 1.0));
              strataCol = mix(strataCol, vec3(0.42, 0.34, 0.20), rootFibers * 0.65);
              strataCol = mix(strataCol, bedrockCol, smoothstep(0.12, 0.72, pitMask) * 0.90);
              strataCol *= (0.86 + pomDepthH * 0.28) * sunSelfShadow;

              vec3 localCol = strataCol;
              if (kind < 0.5) {
                // 0: Kinetic gouge -> compressed mud furrows, gravel & hairline cracks
                tCraterMud = max(tCraterMud, persistentMask * 0.72);
                tCraterCrackAO = min(tCraterCrackAO, 1.0 - fissure * 0.76);
                tCraterCrackSpecKill = max(tCraterCrackSpecKill, fissure * persistentMask);
                localCol = mix(strataCol, strataCol * 0.56, pitMask * 0.75);
                localCol = mix(localCol, vec3(0.022, 0.017, 0.013), fissure * 0.82);
              } else if (kind < 1.5) {
                // 1: Explosion crater -> upturned clay berm, shattered charcoal-granite pit & deep POM soot cracks
                float sootMask = clamp(pitMask * 0.92 + fieldScorch * 0.45, 0.0, 1.0);
                float ashFlour = rimMask * smoothstep(0.35, 0.8, tFbm2(pomWp * 2.2 + seed));
                localCol = mix(strataCol, vec3(0.055, 0.045, 0.038), sootMask * 0.72);
                localCol = mix(localCol, vec3(0.24, 0.22, 0.20), ashFlour * 0.34);
                localCol = mix(localCol, vec3(0.008, 0.006, 0.006), clamp(fissure * 0.96 + pitMask * 0.28, 0.0, 1.0));
                tCraterMud = max(tCraterMud, (1.0 - sootMask * 0.7) * persistentMask * 0.56);
                tCraterCrackAO = min(tCraterCrackAO, 1.0 - fissure * 0.94);
                tCraterCrackSpecKill = max(tCraterCrackSpecKill, fissure * persistentMask);
              } else if (kind < 2.5) {
                // 2: Zeus lightning strike -> Lichtenberg scorches & vitrified fulgurite glass core
                float sootMask = clamp(pitMask * 0.85 + fieldScorch * 0.6, 0.0, 1.0);
                float glassMask = smoothstep(0.32, 0.88, pitMask);
                localCol = mix(strataCol, vec3(0.020, 0.024, 0.032), sootMask * 0.85);
                localCol = mix(localCol, vec3(0.035, 0.072, 0.115), glassMask * 0.90);
                localCol = mix(localCol, vec3(0.008, 0.011, 0.018), fissure * 0.90);
                tCraterGlass = max(tCraterGlass, glassMask);
                tCraterCrackAO = min(tCraterCrackAO, 1.0 - fissure * 0.92);
                tCraterCrackSpecKill = max(tCraterCrackSpecKill, fissure * persistentMask);
              } else {
                // 3: Specter abyssal rift -> obsidian crust & frost rim
                float voidPit = clamp(pitMask * 0.95 + fieldScorch * 0.55, 0.0, 1.0);
                localCol = mix(strataCol * 0.64, vec3(0.14, 0.13, 0.22), rimMask * 0.68);
                localCol = mix(localCol, vec3(0.012, 0.009, 0.026), max(voidPit * 0.90, fissure * 0.94));
                tCraterGlass = max(tCraterGlass, smoothstep(0.38, 0.88, pitMask) * 0.72);
                tCraterCrackAO = min(tCraterCrackAO, 1.0 - fissure * 0.94);
                tCraterCrackSpecKill = max(tCraterCrackSpecKill, fissure * persistentMask);
              }

              tScarCol = mix(tScarCol, localCol, clamp(persistentMask * 1.18, 0.0, 1.0));
              tScarTotal = max(tScarTotal, clamp(persistentMask * 1.18, 0.0, 1.0));
            }

            // 2. Settled physical rubble bed gravel & crushed mortar tinting
            if (fieldRubble > 0.015) {
              float rMix = clamp(fieldRubble * 3.8, 0.0, 0.88) * scarPadMask;
              float rGrit = tValueNoise(wp * 14.0) * 0.24 + 0.88;
              vec3 rubbleBedCol = tCraterRock * vec3(0.68, 0.65, 0.60) * rGrit;
              tScarCol = mix(tScarCol, rubbleBedCol, rMix);
              tScarTotal = max(tScarTotal, rMix * 0.85);
            }

            // 3. Young crater glowing coals / lightning ionization / void emissive pulse from recent slots
            if (uTerrainReactionCounts.x > 0.5) {
              for (int i = 0; i < ${MAX_TERRAIN_IMPACTS}; i++) {
                if (float(i) >= uTerrainReactionCounts.x) break;
                vec4 imp = uTerrainImpacts[i];
                if (imp.z <= 0.05) continue;
                vec2 rel = wp - imp.xy;
                float d2 = dot(rel, rel);
                float maxR = imp.z * 1.25;
                if (d2 > maxR * maxR) continue;
                float u = sqrt(d2) / imp.z;
                vec4 meta = uTerrainImpactMeta[i];
                float age = meta.x;
                float kind = meta.y;
                float seed = meta.w;
                if (kind > 0.5 && kind < 1.5 && age < 4.5) {
                  float coalPockets = smoothstep(0.56, 0.84, tValueNoise(wp * 8.5 + seed * 1.4));
                  float emberHeat = exp(-age * 1.15) * (0.72 + 0.28 * sin(uTime * 5.0 + wp.x * 5.0 + seed));
                  float emberMask = coalPockets * smoothstep(0.32, 0.02, u);
                  tReactionEmissive += vec3(0.85, 0.16, 0.01) * emberMask * emberHeat * scarPadMask;
                } else if (kind >= 1.5 && kind < 2.5 && age < 6.0) {
                  float zapPulse = exp(-age * 0.50) * (0.8 + 0.2 * sin(uTime * 16.0 + seed));
                  float coreGlow = (1.0 - smoothstep(0.0, 0.36, u)) * 0.78;
                  tReactionEmissive += vec3(0.35, 1.75, 2.95) * coreGlow * zapPulse * scarPadMask;
                } else if (kind >= 2.5 && age < 7.0) {
                  float voidGlow = exp(-age * 0.38) * (0.78 + 0.22 * sin(uTime * 5.2 + wp.y * 4.0));
                  tReactionEmissive += vec3(0.45, 0.24, 1.85) * (1.0 - smoothstep(0.0, 0.35, u)) * 0.55 * voidGlow * scarPadMask;
                }
              }
            }

            // 4. Active seismic wave dust sheen / ionization ripple along moving Rayleigh wavefront
            if (uTerrainReactionCounts.y > 0.5) {
              for (int j = 0; j < ${MAX_TERRAIN_WAVES}; j++) {
                if (float(j) >= uTerrainReactionCounts.y) break;
                vec4 w = uTerrainWaves[j];
                if (w.w <= 0.003) continue;
                float dist = length(wp - w.xy);
                float width = max(0.25, uTerrainWaveMeta[j].x);
                float delta = dist - w.z;
                if (abs(delta) > width * 1.8) continue;
                float crest = exp(-(delta * delta) / (width * width * 0.42));
                float fade = uTerrainWaveMeta[j].w;
                float wKind = uTerrainWaveMeta[j].y;
                float shimmer = 0.35 + 0.65 * tValueNoise(wp * 3.8 + vec2(uTime * 1.8, -uTime * 1.3));
                float waveWeight = crest * fade * 0.34;
                if (wKind > 1.5 && wKind < 2.5) {
                  tReactionEmissive += vec3(0.28, 0.95, 1.65) * crest * fade * shimmer * 0.26;
                } else if (wKind >= 2.5) {
                  tReactionEmissive += vec3(0.22, 1.05, 0.95) * crest * fade * shimmer * 0.24;
                } else {
                  tScarCol = mix(tScarCol, tScarCol * vec3(0.84, 0.80, 0.74), waveWeight);
                  tScarTotal = max(tScarTotal, waveWeight * 0.45);
                }
              }
            }

            groundCol = mix(groundCol, tScarCol, tScarTotal);
          }
        }

        diffuseColor.rgb *= groundCol * microAO * tCraterCrackAO;
        `,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        // Damp wheel ruts, alpine glacial snow glint, exposed soil, rock quartz, deep fissure matte & fulgurite glass contrast
        float tSlopeR = clamp((0.88 - normalize(vTerrainWorldNrm).y) * 4.2, 0.0, 1.0);
        float tRoadR = 1.0 - smoothstep(-0.45, 0.45, vTerrainData.x);
        float wetness = pow(clamp(vTerrainData.y, 0.0, 1.0), 1.65) * tRoadR;
        roughnessFactor = mix(0.92, 0.24, wetness * 0.88);
        roughnessFactor = mix(roughnessFactor, 0.78, tSlopeR * 0.65);
        roughnessFactor = mix(roughnessFactor, 0.26, tMountainSnow * 0.88);
        roughnessFactor = mix(roughnessFactor, 0.70, tCraterMud * 0.75);
        roughnessFactor = mix(roughnessFactor, 0.08, tCraterGlass * 0.94 * (1.0 - tCraterCrackSpecKill * 0.65));
        roughnessFactor = mix(roughnessFactor, 1.0, tCraterCrackSpecKill * 0.96);
        `,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
        totalEmissiveRadiance += tReactionEmissive;`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `
        {
          float nDist = length(vEnvWorldPos - uCamPos);
          float nDistFade = 1.0 - smoothstep(26.0, 76.0, nDist);
          vec3 nWn = normalize(vTerrainWorldNrm);
          float nSlope = clamp((0.88 - nWn.y) * 4.2, 0.0, 1.0);
          float hasCraterRelief = dot(tCraterReliefGrad, tCraterReliefGrad);
          if (nDist < 340.0 || hasCraterRelief > 0.0001) {
            vec2 nWp = vEnvWorldPos.xz;
            float nRoad = 1.0 - smoothstep(-0.55, 0.55, vTerrainData.x);

            vec3 worldPerturb = vec3(0.0);
            if (nDistFade > 0.01) {
              vec3 xzN = texture2D(normalMap, nWp * 0.27, -0.5).xyz * 2.0 - 1.0;
              if (nRoad > 0.02) {
                vec3 nDirt = texture2D(uDirtNrm, nWp * 0.29, -0.5).xyz * 2.0 - 1.0;
                xzN = mix(xzN, nDirt, nRoad);
              }
              worldPerturb = vec3(xzN.x, 0.0, -xzN.y) * ((1.20 + nRoad * 0.38) * nDistFade);
            }
            // Crisp foreground procedural pebble/tuft micro-relief normal perturbation
            if (nDist < 44.0) {
              float nearStr = (1.0 - smoothstep(22.0, 44.0, nDist)) * 0.34;
              float f0 = tValueNoise(nWp * 5.2);
              float fX = tValueNoise((nWp + vec2(0.075, 0.0)) * 5.2);
              float fZ = tValueNoise((nWp + vec2(0.0, 0.075)) * 5.2);
              worldPerturb += vec3(f0 - fX, 0.0, f0 - fZ) * nearStr;
            }
            // Analytical mid/far terrain micro-relief (keeps forest floor & distant ridges sculpted with 0 texture cost)
            if (nDist > 16.0 && nDist < 175.0) {
              float midStr = smoothstep(16.0, 40.0, nDist) * (1.0 - smoothstep(115.0, 175.0, nDist)) * 0.64;
              float nH0 = tValueNoise(nWp * 0.56);
              float nHX = tValueNoise((nWp + vec2(0.45, 0.0)) * 0.56);
              float nHZ = tValueNoise((nWp + vec2(0.0, 0.45)) * 0.56);
              worldPerturb += vec3(nH0 - nHX, 0.0, nH0 - nHZ) * midStr;
            }
            if (nSlope > 0.04 && nDist < 340.0) {
              float triBlend = mix(1.0, 0.58, smoothstep(75.0, 185.0, nDist));
              vec3 rockPerturb = vec3(0.0);
              if (triBlend > 0.01) {
                float rockMacroNW = smoothstep(55.0, 155.0, nDist) * 0.52;
                vec3 rockNearN = rockMacroNW < 0.98 ? sampleTriplanarNormalPerturb(uRockNrm, vEnvWorldPos, nWn, 0.13) : vec3(0.0);
                vec3 rockMacroN = rockMacroNW > 0.02 ? sampleTriplanarNormalPerturb(uRockNrm, vEnvWorldPos, nWn, 0.055) : rockNearN;
                rockPerturb = mix(rockNearN, rockMacroN, rockMacroNW) * mix(1.36, 1.08, rockMacroNW) * triBlend;
              }
              float strataWeight = 1.0 - smoothstep(260.0, 345.0, nDist);
              if (strataWeight > 0.01) {
                float rH0 = tRidgedFbm2(nWp * 0.115) * 1.45 + tRidgedFbm2(nWp * 0.34 + vec2(5.7, -2.3)) * 0.85;
                float rHX = tRidgedFbm2((nWp + vec2(0.55, 0.0)) * 0.115) * 1.45 + tRidgedFbm2((nWp + vec2(0.55, 0.0)) * 0.34 + vec2(5.7, -2.3)) * 0.85;
                float rHZ = tRidgedFbm2((nWp + vec2(0.0, 0.55)) * 0.115) * 1.45 + tRidgedFbm2((nWp + vec2(0.0, 0.55)) * 0.34 + vec2(5.7, -2.3)) * 0.85;
                float strataG = sin(vEnvWorldPos.y * 1.85 + vEnvWorldPos.x * 0.24 - vEnvWorldPos.z * 0.14) * 0.42 + cos(vEnvWorldPos.y * 3.9 - vEnvWorldPos.z * 0.19) * 0.20;
                rockPerturb += vec3(rH0 - rHX, strataG, rH0 - rHZ) * (2.15 * strataWeight);
              }
              float snowSmooth = clamp(tMountainSnow * 0.52, 0.0, 0.52);
              rockPerturb *= (1.0 - snowSmooth);
              worldPerturb = mix(worldPerturb, rockPerturb * nSlope, nSlope);
            }
            worldPerturb += vec3(-tCraterReliefGrad.x, 0.0, -tCraterReliefGrad.y);
            vec3 perturbedWn = normalize(nWn + worldPerturb);
            normal = normalize((viewMatrix * vec4(perturbedWn, 0.0)).xyz);
          }
        }
        `,
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        // Baked hillside tree/boulder directional shadows modulate direct sun light cleanly (preserving blue sky fill!)
        reflectedLight.directDiffuse *= tBakedHillShadow;
        reflectedLight.directSpecular *= tBakedHillShadow;
        // Atmospheric sky-scatter & azure glacial bounce into shadowed mountain hollows and terrain dips
        reflectedLight.indirectDiffuse += mix(uHazeHorizon, uHazeZenith, 0.60) * diffuseColor.rgb * (0.045 + 0.075 * smoothstep(32.0, 108.0, length(vEnvWorldPos - uCamPos)));`,
      )
      .replace('#include <fog_fragment>', AERIAL_FOG_FRAGMENT_GLSL);
  };

  const group = new THREE.Group();
  const chunks: TerrainChunk[] = [];
  const disposables: Array<{ dispose: () => void }> = [mat];
  const row = segX + 1;

  // Shared template index buffer for every 26x22 terrain tile
  const tileRow = tileQuadsX + 1;
  const tileIndices = new Uint16Array(tileQuadsX * tileQuadsZ * 6);
  let tPtr = 0;
  for (let iz = 0; iz < tileQuadsZ; iz++) {
    for (let ix = 0; ix < tileQuadsX; ix++) {
      const a = iz * tileRow + ix;
      const b = a + 1;
      const c = a + tileRow;
      const d = c + 1;
      tileIndices[tPtr++] = a;
      tileIndices[tPtr++] = c;
      tileIndices[tPtr++] = b;
      tileIndices[tPtr++] = b;
      tileIndices[tPtr++] = c;
      tileIndices[tPtr++] = d;
    }
  }
  const sharedTileIndexAttr = new THREE.BufferAttribute(tileIndices, 1);

  for (let cz = 0; cz < chunksZ; cz++) {
    const zStart = cz * tileQuadsZ;
    for (let cx = 0; cx < chunksX; cx++) {
      const xStart = cx * tileQuadsX;

      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      for (let lz = 0; lz <= tileQuadsZ; lz++) {
        const gz = zStart + lz;
        for (let lx = 0; lx <= tileQuadsX; lx++) {
          const gx = xStart + lx;
          const src = gz * row + gx;
          const px = positions[src * 3];
          const py = positions[src * 3 + 1];
          const pz = positions[src * 3 + 2];
          if (px < minX) minX = px;
          if (px > maxX) maxX = px;
          if (py < minY) minY = py;
          if (py > maxY) maxY = py;
          if (pz < minZ) minZ = pz;
          if (pz > maxZ) maxZ = pz;
        }
      }

      // Skip creating/uploading terrain geometry chunks strictly outside the allowed camera envelope
      if (!isBoxInSceneEnvelope(minX, minY - 0.5, minZ, maxX, maxY + 0.5, maxZ, 8.0)) {
        continue;
      }

      const tVerts = (tileQuadsX + 1) * (tileQuadsZ + 1);
      const tPos = new Float32Array(tVerts * 3);
      const tNrm = new Float32Array(tVerts * 3);
      const tUv = new Float32Array(tVerts * 2);
      const tData = new Float32Array(tVerts * 4);
      let dst = 0;

      for (let lz = 0; lz <= tileQuadsZ; lz++) {
        const gz = zStart + lz;
        for (let lx = 0; lx <= tileQuadsX; lx++) {
          const gx = xStart + lx;
          const src = gz * row + gx;

          tPos[dst * 3] = positions[src * 3];
          tPos[dst * 3 + 1] = positions[src * 3 + 1];
          tPos[dst * 3 + 2] = positions[src * 3 + 2];

          tNrm[dst * 3] = normals[src * 3];
          tNrm[dst * 3 + 1] = normals[src * 3 + 1];
          tNrm[dst * 3 + 2] = normals[src * 3 + 2];

          tUv[dst * 2] = uvs[src * 2];
          tUv[dst * 2 + 1] = uvs[src * 2 + 1];

          tData[dst * 4] = terrainData[src * 4];
          tData[dst * 4 + 1] = terrainData[src * 4 + 1];
          tData[dst * 4 + 2] = terrainData[src * 4 + 2];
          tData[dst * 4 + 3] = terrainData[src * 4 + 3];
          dst++;
        }
      }

      const tGeo = new THREE.BufferGeometry();
      tGeo.setAttribute('position', new THREE.BufferAttribute(tPos, 3));
      tGeo.setAttribute('normal', new THREE.BufferAttribute(tNrm, 3));
      tGeo.setAttribute('uv', new THREE.BufferAttribute(tUv, 2));
      tGeo.setAttribute('aTerrainData', new THREE.BufferAttribute(tData, 4));
      tGeo.setIndex(sharedTileIndexAttr);
      tGeo.computeBoundingBox();
      tGeo.computeBoundingSphere();

      const tMesh = new THREE.Mesh(tGeo, mat);
      tMesh.receiveShadow = true;
      group.add(tMesh);
      disposables.push(tGeo);
      chunks.push({ mesh: tMesh, minX, minY: minY - 0.5, minZ, maxX, maxY: maxY + 0.5, maxZ });
    }
  }

  return { group, chunks, disposables };
}

// ============================================================================
// 2. BOTANICAL FOLIAGE HELPERS (FOR ALPINE FERNS & JUNIPER UNDERGROWTH)
// ============================================================================

/**
 * Builds a curved 3D arched needle-bough frond (3x2 grid with downward gravity arch + lateral cup)
 * with Transferred Spherical/Dome Bent Normals & Per-Vertex Radial Canopy Self-Occlusion (AO).
 */
function buildArchedNeedleFrond(
  anchor: THREE.Vector3,
  yaw: number,
  pitch: number,
  roll: number,
  width: number,
  length: number,
  archDroop: number,
  crownCenter: THREE.Vector3,
  canopyRadiusAtY: number,
  trunkHeightNorm: number,
  phase: number,
  tintShift: number,
  lowDetail = false,
  uvRect: readonly [number, number, number, number] = [0, 0, 1, 1],
  flipU = false,
): THREE.BufferGeometry {
  // Hero fronds: 3x2 folded V-cup (6 verts, 4 tris); Distant fronds: 2x2 quad (4 verts, 2 tris)
  const cols = lowDetail ? 2 : 3;
  const rows = 2;
  const positions = new Float32Array(cols * rows * 3);
  const normals = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const colors = new Float32Array(cols * rows * 3);
  const winds = new Float32Array(cols * rows * 3);

  const qYaw = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw);
  const qPitch = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), pitch);
  const qRoll = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), roll);
  const qFinal = qYaw.multiply(qPitch).multiply(qRoll);

  const localPos = new THREE.Vector3();
  const worldPos = new THREE.Vector3();
  const domeNorm = new THREE.Vector3();
  const cardNorm = new THREE.Vector3(0, 1, 0).applyQuaternion(qFinal).normalize();

  let ptr = 0;
  for (let r = 0; r < rows; r++) {
    const tv = r / (rows - 1); // 0 = stem base, 1 = sunlit bough tip
    for (let c = 0; c < cols; c++) {
      const tu = c / (cols - 1); // 0 = left, 0.5 = spine, 1 = right
      const lat = (tu - 0.5) * 2; // -1..1

      // Curved organic frond shape: downward tip droop + V-cup across width
      const x = lat * width * 0.5 * (1.0 - tv * 0.14);
      const z = tv * length;
      const y = -tv * archDroop + (1 - Math.abs(lat)) * width * 0.14 - Math.abs(lat) * 0.04;

      localPos.set(x, y, z).applyQuaternion(qFinal);
      worldPos.copy(anchor).add(localPos);

      positions[ptr * 3] = worldPos.x;
      positions[ptr * 3 + 1] = worldPos.y;
      positions[ptr * 3 + 2] = worldPos.z;

      // Balanced bent-normal: preserves volumetric crown shading while keeping strong sun-vs-shadow side contrast
      domeNorm
        .set(
          worldPos.x - crownCenter.x,
          (worldPos.y - crownCenter.y) * 0.55 + 0.45,
          worldPos.z - crownCenter.z,
        )
        .normalize();
      domeNorm.lerp(cardNorm, 0.46).normalize();

      normals[ptr * 3] = domeNorm.x;
      normals[ptr * 3 + 1] = domeNorm.y;
      normals[ptr * 3 + 2] = domeNorm.z;

      const uSample = flipU
        ? THREE.MathUtils.lerp(uvRect[2], uvRect[0], tu)
        : THREE.MathUtils.lerp(uvRect[0], uvRect[2], tu);
      const vSample = THREE.MathUtils.lerp(uvRect[1], uvRect[3], tv);
      uvs[ptr * 2] = uSample;
      uvs[ptr * 2 + 1] = vSample;

      // Rich Canopy Self-Occlusion: deep shaded inner pockets (~0.34) vs bright sunlit bough tips (~1.08)
      const radialDist = Math.hypot(worldPos.x, worldPos.z);
      const radialNorm = Math.min(1, radialDist / Math.max(0.4, canopyRadiusAtY));
      const verticalAO = 0.56 + 0.44 * trunkHeightNorm;
      const radialAO = 0.44 + 0.56 * Math.pow(radialNorm, 0.78);
      const tipBright = 0.78 + 0.28 * tv;
      const ao = Math.min(1.10, verticalAO * radialAO * tipBright);

      colors[ptr * 3] = ao * (0.95 + tintShift * 0.08);
      colors[ptr * 3 + 1] = ao * (1.01 + tintShift * 0.04);
      colors[ptr * 3 + 2] = ao * (0.91 - tintShift * 0.05);

      winds[ptr * 3] = trunkHeightNorm;
      winds[ptr * 3 + 1] = 0.25 + tv * 0.75;
      winds[ptr * 3 + 2] = phase;
      ptr++;
    }
  }

  const indices = lowDetail
    ? new Uint16Array([0, 2, 1, 1, 2, 3])
    : new Uint16Array([0, 3, 1, 1, 3, 4, 1, 4, 2, 2, 4, 5]);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setAttribute('aWind', new THREE.BufferAttribute(winds, 3));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  return geo;
}

interface BotanicalAtlasInput {
  map: THREE.Texture;
  normalMap: THREE.Texture;
  roughnessMap?: THREE.Texture;
  translucencyMap: THREE.Texture;
}

/**
 * Creates a botanical PBR foliage material for alpine ferns & juniper shrubs.
 */
function createBotanicalFoliageMaterial(
  atlas: BotanicalAtlasInput,
  shared: SharedEnvUniforms,
  cacheKey: string,
  sssTintHex: number,
  windAmp = 1.0,
  useAlphaToCoverage = false,
): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    vertexColors: true,
    map: atlas.map,
    normalMap: atlas.normalMap,
    normalScale: new THREE.Vector2(0.95, 0.95),
    roughnessMap: atlas.roughnessMap ?? null,
    roughness: 0.68,
    metalness: 0.0,
    alphaTest: useAlphaToCoverage ? 0.24 : 0.42,
    alphaToCoverage: useAlphaToCoverage,
    side: THREE.DoubleSide,
    envMapIntensity: 0.30,
    fog: false,
  });

  const sssColor = new THREE.Color(sssTintHex);

  mat.customProgramCacheKey = () => `${cacheKey}-${useAlphaToCoverage ? 'cov4' : 'analytic'}-v5`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = shared.uTime;
    shader.uniforms.uSunDir = shared.uSunDir;
    shader.uniforms.uSunColor = shared.uSunColor;
    shader.uniforms.uHazeHorizon = shared.uHazeHorizon;
    shader.uniforms.uHazeZenith = shared.uHazeZenith;
    shader.uniforms.uFogColor = shared.uFogColor;
    shader.uniforms.uCamPos = shared.uCamPos;
    shader.uniforms.uTransMap = { value: atlas.translucencyMap };
    shader.uniforms.uSssTint = { value: sssColor };
    shader.uniforms.uWindAmp = { value: windAmp };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        uniform float uWindAmp;
        attribute vec3 aWind;
        varying vec3 vEnvWorldPos;
        varying vec2 vFoliageUv;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vFoliageUv = uv;
        vec4 instWorldBase = modelMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        #ifdef USE_INSTANCING
          instWorldBase = modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        #endif
        float wPhase = instWorldBase.x * 0.11 + instWorldBase.z * 0.09 + aWind.z;
        float trunkBend = pow(max(0.0, aWind.x), 1.65) * 0.22 * uWindAmp;
        float gust = sin(uTime * 1.15 + wPhase) * 0.65 + sin(uTime * 2.35 + wPhase * 1.7) * 0.35;
        float flutter = sin(uTime * 4.2 + wPhase * 3.1 + position.x * 2.4) * 0.045 * aWind.y * uWindAmp;
        transformed.x += (trunkBend * gust + flutter);
        transformed.z += (trunkBend * gust * 0.6 + flutter * 0.7);
        transformed.y += flutter * 0.35;

        vec4 envWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          envWp = instanceMatrix * envWp;
        #endif
        vEnvWorldPos = (modelMatrix * envWp).xyz;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uHazeHorizon;
        uniform vec3 uHazeZenith;
        uniform vec3 uFogColor;
        uniform vec3 uCamPos;
        uniform sampler2D uTransMap;
        uniform vec3 uSssTint;
        varying vec3 vEnvWorldPos;
        varying vec2 vFoliageUv;`,
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          vec4 sampledDiffuseColor = texture2D( map, vMapUv, -0.55 );
          float _botMipStep = max(length(dFdx(vMapUv)), length(dFdy(vMapUv)));
          float _botMipGain = 1.0 + clamp(_botMipStep * 36.0, 0.0, 0.24);
          float _botRawA = clamp(sampledDiffuseColor.a * _botMipGain, 0.0, 1.0);
          ${
            useAlphaToCoverage
              ? `float _botAfw = max(fwidth(_botRawA), 0.0001);
          sampledDiffuseColor.a = clamp((_botRawA - 0.42) / _botAfw + 0.5, 0.0, 1.0);`
              : `sampledDiffuseColor.a = _botRawA;`
          }
          diffuseColor *= sampledDiffuseColor;
        #endif`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `
        {
          vec3 baseGeomNormal = normal;
          float fDistFade = 1.0 - smoothstep(26.0, 62.0, length(vEnvWorldPos - uCamPos));
          if (fDistFade > 0.02) {
            #ifdef USE_NORMALMAP_TANGENTSPACE
              vec3 mapN = texture2D( normalMap, vNormalMapUv, -0.5 ).xyz * 2.0 - 1.0;
              mapN.xy *= normalScale;
              normal = normalize( tbn * mapN );
            #endif
            normal = normalize(mix(baseGeomNormal, normal, fDistFade));
          }
        }
        `,
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        // Focused backlit needle translucency + subtle upper-sky fill (preserves deep pine interior contrast)
        {
          vec3 toCamF = uCamPos - vEnvWorldPos;
          float camDistSqF = dot(toCamF, toCamF);
          vec3 viewDirW = toCamF * inversesqrt(max(camDistSqF, 0.0001));
          vec3 sunDirW = normalize(uSunDir);
          float backScatter = pow(clamp(dot(viewDirW, -sunDirW), 0.0, 1.0), 3.2);
          float wrapScatter = pow(clamp(dot(viewDirW, -sunDirW) * 0.5 + 0.5, 0.0, 1.0), 2.4);
          float wrapSun = clamp(dot(sunDirW, vec3(0.0, 1.0, 0.0)) * 0.5 + 0.5, 0.22, 1.0);
          float thickness = camDistSqF < 1764.0 ? texture2D(uTransMap, vFoliageUv).r : 0.55;
          vec3 sssLight = uSssTint * uSunColor * (backScatter * 0.68 + wrapScatter * 0.18) * thickness * wrapSun;
          reflectedLight.directDiffuse += sssLight * diffuseColor.rgb * 0.78;

          vec3 skyFill = mix(uHazeHorizon, uHazeZenith, 0.55) * (0.045 + 0.065 * clamp(normal.y * 0.5 + 0.5, 0.0, 1.0));
          reflectedLight.indirectDiffuse += skyFill * diffuseColor.rgb;
        }`,
      )
      .replace('#include <fog_fragment>', AERIAL_FOG_FRAGMENT_GLSL);
  };

  return mat;
}


// ============================================================================
// 3. FOREST UNDERGROWTH: ALPINE FERNS & JUNIPER SHRUBS
// ============================================================================

function createAlpineFernGeo(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const frondCount = 6;
  const center = new THREE.Vector3(0, 0.35, 0);
  for (let i = 0; i < frondCount; i++) {
    const yaw = (i / frondCount) * Math.PI * 2 + (i % 2) * 0.22;
    const len = 0.72 + (i % 3) * 0.16;
    const wid = len * 0.44;
    const pitch = -0.45 + (i % 2) * 0.18;
    parts.push(
      buildArchedNeedleFrond(
        new THREE.Vector3(0, 0.04, 0),
        yaw,
        pitch,
        0,
        wid,
        len,
        0.28,
        center,
        0.75,
        0.22,
        i * 1.3,
        (i % 2) * 0.15,
      ),
    );
  }
  return mergeGeometriesSimple(parts);
}

function createAlpineShrubGeo(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const center = new THREE.Vector3(0, 0.55, 0);
  const rand = createRng(7711);
  for (let i = 0; i < 8; i++) {
    const yaw = (i / 8) * Math.PI * 2 + (rand() - 0.5) * 0.35;
    const len = 0.92 + rand() * 0.42;
    parts.push(
      buildArchedNeedleFrond(
        new THREE.Vector3(0, 0.12 + rand() * 0.25, 0),
        yaw,
        -0.38 + rand() * 0.45,
        (rand() - 0.5) * 0.6,
        len * 0.78,
        len,
        0.24,
        center,
        1.1,
        0.28,
        rand() * 6.28,
        (rand() - 0.5) * 0.5,
        false,
        [0, 0, 1, 1],
        i % 2 === 1,
      ),
    );
  }
  return mergeGeometriesSimple(parts);
}

// ============================================================================
// 4. DENSE GPU-ANIMATED CURVED MEADOW GRASS & ALPINE WILDFLOWERS
// ============================================================================

/**
 * Builds a realistic 6-blade curved, V-creased tapered grass clump (zero cones!).
 */
function createCurvedGrassClumpGeo(): THREE.BufferGeometry {
  // 6 curved 2-segment blades (3 tris/blade -> 18 tris/clump, lush meadow volume preserved with wider blades)
  const blades = 6;
  const segs = 2; // 2 height segments -> 5 vertices, 3 triangles per blade
  const vertsPerBlade = segs * 2 + 1;
  const trisPerBlade = (segs - 1) * 2 + 1;

  const positions = new Float32Array(blades * vertsPerBlade * 3);
  const normals = new Float32Array(blades * vertsPerBlade * 3);
  const bladeMeta = new Float32Array(blades * vertsPerBlade * 3); // x: heightT, y: phase, z: tintVar
  const indices: number[] = [];

  const rand = createRng(4419);

  for (let b = 0; b < blades; b++) {
    const yaw = (b / blades) * Math.PI * 2 + (rand() - 0.5) * 0.6;
    const radOff = 0.03 + rand() * 0.18;
    const ox = Math.cos(yaw) * radOff;
    const oz = Math.sin(yaw) * radOff;
    const bladeH = 0.2 + rand() * 0.24;
    const baseW = 0.025 + rand() * 0.013;
    const lean = 0.22 + rand() * 0.28;
    const phase = rand() * 6.28;
    const tintVar = rand();

    const dirX = Math.cos(yaw);
    const dirZ = Math.sin(yaw);
    const sideX = -dirZ;
    const sideZ = dirX;
    const vBase = b * vertsPerBlade;

    for (let s = 0; s < segs; s++) {
      const t = s / segs;
      const w = baseW * (1 - t * 0.72);
      const y = t * bladeH;
      const bend = t * t * lean * bladeH;

      const nx = dirX * 0.28;
      const ny = 0.92;
      const nz = dirZ * 0.28;

      const li = vBase + s * 2;
      const ri = li + 1;

      positions[li * 3] = ox + dirX * bend - sideX * w;
      positions[li * 3 + 1] = y;
      positions[li * 3 + 2] = oz + dirZ * bend - sideZ * w;
      normals[li * 3] = nx;
      normals[li * 3 + 1] = ny;
      normals[li * 3 + 2] = nz;
      bladeMeta[li * 3] = t;
      bladeMeta[li * 3 + 1] = phase;
      bladeMeta[li * 3 + 2] = tintVar;

      positions[ri * 3] = ox + dirX * bend + sideX * w;
      positions[ri * 3 + 1] = y;
      positions[ri * 3 + 2] = oz + dirZ * bend + sideZ * w;
      normals[ri * 3] = nx;
      normals[ri * 3 + 1] = ny;
      normals[ri * 3 + 2] = nz;
      bladeMeta[ri * 3] = t;
      bladeMeta[ri * 3 + 1] = phase;
      bladeMeta[ri * 3 + 2] = tintVar;
    }

    const tipIdx = vBase + segs * 2;
    const tipBend = lean * bladeH * 1.15;
    positions[tipIdx * 3] = ox + dirX * tipBend;
    positions[tipIdx * 3 + 1] = bladeH;
    positions[tipIdx * 3 + 2] = oz + dirZ * tipBend;
    normals[tipIdx * 3] = dirX * 0.2;
    normals[tipIdx * 3 + 1] = 0.96;
    normals[tipIdx * 3 + 2] = dirZ * 0.2;
    bladeMeta[tipIdx * 3] = 1.0;
    bladeMeta[tipIdx * 3 + 1] = phase;
    bladeMeta[tipIdx * 3 + 2] = tintVar;

    for (let s = 0; s < segs - 1; s++) {
      const a = vBase + s * 2;
      const c = a + 2;
      indices.push(a, a + 1, c, a + 1, c + 1, c);
    }
    const topL = vBase + (segs - 1) * 2;
    indices.push(topL, topL + 1, tipIdx);
    void trisPerBlade;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('aBladeMeta', new THREE.BufferAttribute(bladeMeta, 3));
  geo.setIndex(indices);
  return geo;
}

function createMeadowGrassMaterial(
  shared: SharedEnvUniforms,
  terrainReaction: TerrainReactionController,
): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.78,
    metalness: 0.0,
    side: THREE.DoubleSide,
    envMapIntensity: 0.24,
    fog: false,
  });

  mat.customProgramCacheKey = () => 'photoreal-meadow-grass-v10';
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = shared.uTime;
    shader.uniforms.uSunDir = shared.uSunDir;
    shader.uniforms.uSunColor = shared.uSunColor;
    shader.uniforms.uHazeHorizon = shared.uHazeHorizon;
    shader.uniforms.uHazeZenith = shared.uHazeZenith;
    shader.uniforms.uFogColor = shared.uFogColor;
    shader.uniforms.uCamPos = shared.uCamPos;
    shader.uniforms.uTerrainImpacts = terrainReaction.uniforms.uTerrainImpacts;
    shader.uniforms.uTerrainImpactMeta = terrainReaction.uniforms.uTerrainImpactMeta;
    shader.uniforms.uTerrainWaves = terrainReaction.uniforms.uTerrainWaves;
    shader.uniforms.uTerrainWaveMeta = terrainReaction.uniforms.uTerrainWaveMeta;
    shader.uniforms.uTerrainReactionCounts = terrainReaction.uniforms.uTerrainReactionCounts;
    shader.uniforms.uTerrainFieldTex = terrainReaction.uniforms.uTerrainFieldTex;
    shader.uniforms.uTerrainFieldBounds = terrainReaction.uniforms.uTerrainFieldBounds;
    shader.uniforms.uTerrainFieldSize = terrainReaction.uniforms.uTerrainFieldSize;
    shader.uniforms.uTerrainModActiveBounds = terrainReaction.uniforms.uTerrainModActiveBounds;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        uniform vec3 uCamPos;
        uniform vec4 uTerrainImpacts[${MAX_TERRAIN_IMPACTS}];
        uniform vec4 uTerrainImpactMeta[${MAX_TERRAIN_IMPACTS}];
        uniform vec4 uTerrainWaves[${MAX_TERRAIN_WAVES}];
        uniform vec4 uTerrainWaveMeta[${MAX_TERRAIN_WAVES}];
        uniform vec2 uTerrainReactionCounts;
        uniform sampler2D uTerrainFieldTex;
        uniform vec4 uTerrainFieldBounds;
        uniform vec2 uTerrainFieldSize;
        uniform vec4 uTerrainModActiveBounds;
        attribute vec3 aBladeMeta;
        varying vec3 vEnvWorldPos;
        varying vec3 vBladeMeta;
        varying float vGrassChar;

        vec4 sampleGrassFieldTex(vec2 wp) {
          vec2 uv = (wp - uTerrainFieldBounds.xy) * uTerrainFieldBounds.zw;
          if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return vec4(0.0);
          vec2 maxIdx = uTerrainFieldSize - 1.0;
          vec2 f = clamp(uv * maxIdx, vec2(0.0), maxIdx - vec2(0.001));
          ivec2 i0 = ivec2(floor(f));
          ivec2 i1 = min(i0 + ivec2(1, 1), ivec2(maxIdx));
          vec2 t = fract(f);
          vec4 c00 = texelFetch(uTerrainFieldTex, i0, 0);
          vec4 c10 = texelFetch(uTerrainFieldTex, ivec2(i1.x, i0.y), 0);
          vec4 c01 = texelFetch(uTerrainFieldTex, ivec2(i0.x, i1.y), 0);
          vec4 c11 = texelFetch(uTerrainFieldTex, i1, 0);
          return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
        }`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vBladeMeta = aBladeMeta;
        vec4 instBase = modelMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        #ifdef USE_INSTANCING
          instBase = modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        #endif
        // Smooth GPU distance fade into meadow turf around fortress perimeter
        float camDist = length(instBase.xyz - uCamPos);
        float distScale = 1.0 - smoothstep(26.0, 50.0, camDist);

        float gFieldY = 0.0;
        float gBurnOut = 0.0;
        float gChar = 0.0;
        vec2 gBendDir = vec2(0.0);
        vec2 gPos = instBase.xz;

        bool gInsideMod =
          distScale > 0.01 &&
          uTerrainModActiveBounds.x <= uTerrainModActiveBounds.z &&
          gPos.x >= uTerrainModActiveBounds.x &&
          gPos.x <= uTerrainModActiveBounds.z &&
          gPos.y >= uTerrainModActiveBounds.y &&
          gPos.y <= uTerrainModActiveBounds.w;

        if (gInsideMod) {
          vec4 gField = sampleGrassFieldTex(gPos);
          gFieldY = gField.r + gField.g * 0.72;
          float fScorch = gField.b;
          if (fScorch > 0.01) {
            gBurnOut = smoothstep(0.24, 0.62, fScorch);
            gChar = smoothstep(0.06, 0.45, fScorch);
            float gR = sampleGrassFieldTex(gPos + vec2(0.3, 0.0)).r;
            float gU = sampleGrassFieldTex(gPos + vec2(0.0, 0.3)).r;
            gBendDir += vec2(gField.r - gR, gField.r - gU) * 2.8;
          }
        }

        float gWaveY = 0.0;
        if (gInsideMod && uTerrainReactionCounts.y > 0.5) {
          for (int j = 0; j < ${MAX_TERRAIN_WAVES}; j++) {
            if (float(j) >= uTerrainReactionCounts.y) break;
            vec4 w = uTerrainWaves[j];
            if (w.w <= 0.001) continue;
            vec2 rel = gPos - w.xy;
            float dist = length(rel);
            float width = max(0.25, uTerrainWaveMeta[j].x);
            float delta = dist - w.z;
            if (abs(delta) > width * 2.2) continue;
            float env = exp(-(delta * delta) / (width * width));
            float phase = cos((delta / width) * 2.8274);
            gWaveY += w.w * env * phase;
            gBendDir += (rel / max(0.05, dist)) * env * min(1.0, w.w * 4.5) * 0.55;
          }
        }

        float gPadMask = smoothstep(1.6, 3.4, length(gPos - vec2(-19.5, 0.0)));
        float gGroundDispY = gFieldY + clamp(gWaveY, -0.32, 0.32) * gPadMask;
        float surviveScale = distScale * (1.0 - gBurnOut);
        vGrassChar = gChar;

        transformed *= surviveScale;
        if (surviveScale > 0.005) {
          float h = aBladeMeta.x;
          float bendW = h * h;
          float waveA = sin(instBase.x * 0.16 + instBase.z * 0.11 - uTime * 2.05);
          float waveB = sin(instBase.x * 0.42 - instBase.z * 0.28 - uTime * 3.4 + aBladeMeta.y);
          float gust = (waveA * 0.65 + waveB * 0.35 + 0.25) * 0.14 * bendW * surviveScale;
          transformed.x += gust;
          transformed.z += gust * 0.55;
          transformed.y -= abs(gust) * 0.24;

          vec3 worldBendVec = vec3(gBendDir.x, 0.0, gBendDir.y) * (bendW * surviveScale);
          #ifdef USE_INSTANCING
            vec3 iAxis0 = instanceMatrix[0].xyz;
            vec3 iAxis1 = instanceMatrix[1].xyz;
            vec3 iAxis2 = instanceMatrix[2].xyz;
            transformed.x += dot(worldBendVec, iAxis0) / max(0.04, dot(iAxis0, iAxis0));
            transformed.z += dot(worldBendVec, iAxis2) / max(0.04, dot(iAxis2, iAxis2));
            transformed.y += gGroundDispY / max(0.2, length(iAxis1));
          #else
            transformed.xz += worldBendVec.xz;
            transformed.y += gGroundDispY / max(0.2, length(modelMatrix[1].xyz));
          #endif
        }

        vec4 envWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          envWp = instanceMatrix * envWp;
        #endif
        vEnvWorldPos = (modelMatrix * envWp).xyz;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uHazeHorizon;
        uniform vec3 uHazeZenith;
        uniform vec3 uFogColor;
        uniform vec3 uCamPos;
        varying vec3 vEnvWorldPos;
        varying vec3 vBladeMeta;
        varying float vGrassChar;`,
      )
      .replace(
        '#include <normal_fragment_begin>',
        `#include <normal_fragment_begin>
        normal = normalize(vNormal);`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        // Linear-space Color Grounding: dark root-soil shadow -> vibrant emerald mid -> sunlit golden blade tips
        float h = vBladeMeta.x;
        float dryMix = smoothstep(0.68, 0.98, vBladeMeta.z);
        vec3 rootCol = vec3(0.020, 0.050, 0.010);
        vec3 midCol = mix(vec3(0.068, 0.156, 0.026), vec3(0.122, 0.126, 0.028), dryMix);
        vec3 tipCol = mix(vec3(0.164, 0.268, 0.050), vec3(0.245, 0.198, 0.054), dryMix);
        vec3 bladeGrad = mix(rootCol, midCol, smoothstep(0.0, 0.44, h));
        bladeGrad = mix(bladeGrad, tipCol, smoothstep(0.44, 1.0, h));
        bladeGrad = mix(bladeGrad, vec3(0.04, 0.032, 0.02), clamp(vGrassChar * 0.82, 0.0, 0.82));
        diffuseColor.rgb *= bladeGrad;`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = mix(0.92, 0.40, vBladeMeta.x);`,
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        // Sunlit translucency + sky hemisphere ambient fill so shaded turf blades stay grounded
        {
          vec3 vDir = normalize(uCamPos - vEnvWorldPos);
          float sss = pow(clamp(dot(vDir, -normalize(uSunDir)), 0.0, 1.0), 3.4);
          reflectedLight.directDiffuse += uSunColor * vec3(0.36, 0.56, 0.10) * (sss * 0.64 + 0.09) * vBladeMeta.x * (1.0 - vGrassChar * 0.8);
          reflectedLight.indirectDiffuse += mix(uHazeHorizon, uHazeZenith, 0.54) * diffuseColor.rgb * (0.10 + 0.14 * vBladeMeta.x);
        }`,
      )
      .replace('#include <fog_fragment>', AERIAL_FOG_FRAGMENT_GLSL);
  };

  return mat;
}


// ============================================================================
// 6. VOLUMETRIC PROCEDURAL SKY-DOME CLOUDS (ZERO SPHERE PUFFS!)
// ============================================================================

function createVolumetricCloudDome(shared: SharedEnvUniforms): {
  mesh: THREE.Mesh;
  disposables: Array<{ dispose: () => void }>;
} {
  // Cover only forward/flank sky arc visible within camera envelope + tilt margin
  const geo = new THREE.SphereGeometry(310, 24, 16, Math.PI * 0.62, Math.PI * 1.32, 0, Math.PI * 0.52);

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.BackSide,
    uniforms: {
      uTime: shared.uTime,
      uSunDir: shared.uSunDir,
      uSunColor: shared.uSunColor,
      uHazeHorizon: shared.uHazeHorizon,
      uHazeZenith: shared.uHazeZenith,
    },
    vertexShader: /* glsl */ `
      varying vec3 vRayDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vRayDir = normalize(position);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uHazeHorizon;
      uniform vec3 uHazeZenith;
      varying vec3 vRayDir;

      float cHash(vec2 p) {
        p = fract(p * vec2(127.1, 311.7));
        p += dot(p, p + 34.53);
        return fract(p.x * p.y);
      }

      float cNoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(cHash(i), cHash(i + vec2(1.0, 0.0)), u.x),
          mix(cHash(i + vec2(0.0, 1.0)), cHash(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      // Fast 3-octave billowing cloud FBM (cuts sky fragment ALU by ~65% with identical golden-hour clouds!)
      float cloudFbm3(vec2 p) {
        float n = 0.0;
        float amp = 0.54;
        mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
        for (int i = 0; i < 3; i++) {
          float v = cNoise(p);
          v = mix(v, 1.0 - abs(v * 2.0 - 1.0), 0.25);
          n += v * amp;
          p = rot * p * 2.05 + vec2(13.1, 7.7);
          amp *= 0.48;
        }
        return n;
      }

      void main() {
        vec3 dir = normalize(vRayDir);
        if (dir.y < 0.025) discard;

        // Curved atmospheric projection onto alpine stratocumulus shell
        float projScale = 1.0 / (dir.y + 0.18);
        vec2 wind = vec2(uTime * 0.011, uTime * 0.004);
        vec2 uv = dir.xz * projScale * 1.15 + wind;

        float baseFbm = cloudFbm3(uv);
        // Early out on clear sky pixels before running detail/cirrus/self-shadowing!
        float cirrus = smoothstep(0.62, 0.90, cNoise(uv * 1.65 * vec2(2.2, 0.7) + wind * 0.55)) * 0.28;
        if (baseFbm < 0.35 && cirrus < 0.02) discard;

        float detailFbm = cNoise(uv * 2.4 - wind * 1.6);
        float edgeOctave = cNoise(uv * 5.2 + wind * 2.1);
        float coverage = smoothstep(0.48, 0.82, baseFbm * 0.76 + detailFbm * 0.22 + edgeOctave * 0.10);
        float density = clamp(coverage + cirrus * (1.0 - coverage * 0.7), 0.0, 1.0);
        if (density < 0.008) discard;

        // Fast directional self-shadowing toward sun (evaluated ONLY on visible cloud pixels!)
        vec3 sunD = normalize(uSunDir);
        vec2 sunStep = sunD.xz * 0.14;
        float d1 = cNoise(uv + sunStep) * 0.65 + cNoise(uv + sunStep * 2.3) * 0.35;
        float shadowDepth = clamp((d1 - 0.42) * 2.1, 0.0, 1.0);
        float lightTrans = exp(-shadowDepth * 1.85);

        // Henyey-Greenstein forward scattering ("silver lining" around sun)
        float cosTheta = max(dot(dir, sunD), 0.0);
        float g = 0.68;
        float hg = (1.0 - g * g) / pow(max(0.12, 1.0 + g * g - 2.0 * g * cosTheta), 1.5);
        float silverLining = clamp(hg * 0.22, 0.0, 1.1) * (1.0 - coverage * 0.55);

        vec3 shadowBase = mix(uHazeZenith * 0.58, uHazeHorizon * 0.76, 0.46);
        vec3 litTop = mix(vec3(1.0, 0.97, 0.92), uSunColor * 1.24, 0.62);
        vec3 cloudCol = mix(shadowBase, litTop, clamp(lightTrans * 0.90 + 0.14, 0.0, 1.0));
        cloudCol += uSunColor * silverLining * 0.80;

        // Atmospheric horizon fade-out so clouds dissolve naturally behind distant mountains
        float horizonFade = smoothstep(0.03, 0.24, dir.y);
        cloudCol = mix(uHazeHorizon, cloudCol, 0.35 + 0.65 * horizonFade);

        gl_FragColor = vec4(cloudCol, density * horizonFade * 0.88);
      }
    `,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = -1;

  return { mesh, disposables: [geo, mat] };
}

// ============================================================================
// SPATIAL SECTOR COMPACTION FOR INSTANCED FLORA & BOULDERS
// ============================================================================

export interface InstancedPlacement {
  matrix: Float32Array;
  colorR: number;
  colorG: number;
  colorB: number;
  extraVec4?: [number, number, number, number];
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

interface CompactedSector {
  start: number;
  count: number;
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

export class SectorCompactedInstanced {
  public readonly mesh: THREE.InstancedMesh;
  public readonly ownedGeometry: THREE.BufferGeometry | null;
  private readonly fullCount: number;
  private readonly hasColor: boolean;
  private readonly minScreenPx: number;
  private readonly castShadow: boolean;
  private readonly packedMatrices: Float32Array;
  private readonly packedColors: Float32Array | null;
  private readonly packedExtraVec4: Float32Array | null;
  private readonly compactedMatrices: Float32Array;
  private readonly compactedColors: Float32Array | null;
  private readonly compactedMatrixAttr: THREE.InstancedBufferAttribute;
  private readonly extraVec4Attr: THREE.InstancedBufferAttribute | null;
  private readonly sectors: CompactedSector[] = [];
  private visibleCount: number;
  private lastMask = -1;

  constructor(
    geometry: THREE.BufferGeometry,
    material: THREE.Material,
    placements: InstancedPlacement[],
    options: {
      hasColor: boolean;
      castShadow: boolean;
      receiveShadow: boolean;
      customDepthMaterial?: THREE.Material;
      extraVec4AttrName?: string;
      minScreenPx?: number;
      cols?: number;
      rows?: number;
    },
  ) {
    this.fullCount = placements.length;
    this.visibleCount = placements.length;
    this.hasColor = options.hasColor;
    this.minScreenPx = options.minScreenPx ?? 4;
    this.castShadow = options.castShadow;

    const cols = Math.max(1, options.cols ?? 6);
    const rows = Math.max(1, Math.min(options.rows ?? 4, Math.floor(30 / cols)));

    // 1. Compute global XZ bounds to partition into spatial sectors
    let gMinX = Infinity, gMaxX = -Infinity, gMinZ = Infinity, gMaxZ = -Infinity;
    for (let i = 0; i < placements.length; i++) {
      const p = placements[i];
      const cx = (p.minX + p.maxX) * 0.5;
      const cz = (p.minZ + p.maxZ) * 0.5;
      if (cx < gMinX) gMinX = cx;
      if (cx > gMaxX) gMaxX = cx;
      if (cz < gMinZ) gMinZ = cz;
      if (cz > gMaxZ) gMaxZ = cz;
    }
    const spanX = Math.max(1, gMaxX - gMinX + 0.01);
    const spanZ = Math.max(1, gMaxZ - gMinZ + 0.01);

    const buckets: InstancedPlacement[][] = Array.from({ length: cols * rows }, () => []);
    for (let i = 0; i < placements.length; i++) {
      const p = placements[i];
      const cx = (p.minX + p.maxX) * 0.5;
      const cz = (p.minZ + p.maxZ) * 0.5;
      const col = Math.min(cols - 1, Math.max(0, Math.floor(((cx - gMinX) / spanX) * cols)));
      const row = Math.min(rows - 1, Math.max(0, Math.floor(((cz - gMinZ) / spanZ) * rows)));
      buckets[row * cols + col].push(p);
    }

    // 2. Pack matrices, colors, and optional vec4 attributes contiguously by non-empty spatial sector
    const hasExtraVec4 = Boolean(options.extraVec4AttrName);
    this.packedMatrices = new Float32Array(this.fullCount * 16);
    this.compactedMatrices = new Float32Array(this.fullCount * 16);
    this.packedColors = this.hasColor ? new Float32Array(this.fullCount * 3) : null;
    this.compactedColors = this.hasColor ? new Float32Array(this.fullCount * 3) : null;
    this.packedExtraVec4 = hasExtraVec4 ? new Float32Array(this.fullCount * 4) : null;

    let cursor = 0;
    for (let b = 0; b < buckets.length; b++) {
      const list = buckets[b];
      if (list.length === 0) continue;
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      const start = cursor;
      for (let i = 0; i < list.length; i++) {
        const p = list[i];
        this.packedMatrices.set(p.matrix, cursor * 16);
        if (this.packedColors) {
          this.packedColors[cursor * 3] = p.colorR;
          this.packedColors[cursor * 3 + 1] = p.colorG;
          this.packedColors[cursor * 3 + 2] = p.colorB;
        }
        if (this.packedExtraVec4 && p.extraVec4) {
          this.packedExtraVec4[cursor * 4] = p.extraVec4[0];
          this.packedExtraVec4[cursor * 4 + 1] = p.extraVec4[1];
          this.packedExtraVec4[cursor * 4 + 2] = p.extraVec4[2];
          this.packedExtraVec4[cursor * 4 + 3] = p.extraVec4[3];
        }
        if (p.minX < minX) minX = p.minX;
        if (p.minY < minY) minY = p.minY;
        if (p.minZ < minZ) minZ = p.minZ;
        if (p.maxX > maxX) maxX = p.maxX;
        if (p.maxY > maxY) maxY = p.maxY;
        if (p.maxZ > maxZ) maxZ = p.maxZ;
        cursor++;
      }
      this.sectors.push({
        start,
        count: list.length,
        minX,
        minY,
        minZ,
        maxX,
        maxY,
        maxZ,
      });
    }

    this.compactedMatrices.set(this.packedMatrices);
    if (this.compactedColors && this.packedColors) {
      this.compactedColors.set(this.packedColors);
    }

    // Clone geometry when attaching an InstancedBufferAttribute so sibling pools never overwrite each other
    const meshGeo = hasExtraVec4 ? geometry.clone() : geometry;
    this.ownedGeometry = hasExtraVec4 ? meshGeo : null;

    if (hasExtraVec4 && this.packedExtraVec4 && options.extraVec4AttrName) {
      const vec4Arr = new Float32Array(this.fullCount * 4);
      vec4Arr.set(this.packedExtraVec4);
      this.extraVec4Attr = new THREE.InstancedBufferAttribute(vec4Arr, 4);
      this.extraVec4Attr.setUsage(THREE.DynamicDrawUsage);
      this.extraVec4Attr.needsUpdate = true;
      meshGeo.setAttribute(options.extraVec4AttrName, this.extraVec4Attr);
    } else {
      this.extraVec4Attr = null;
    }

    const im = new THREE.InstancedMesh(meshGeo, material, Math.max(1, this.fullCount));
    im.count = this.fullCount;
    im.castShadow = options.castShadow;
    im.receiveShadow = options.receiveShadow;
    im.frustumCulled = false; // Spatial sectors already cull strictly via OcclusionCuller
    if (options.customDepthMaterial) {
      im.customDepthMaterial = options.customDepthMaterial;
    }

    this.compactedMatrixAttr = im.instanceMatrix;
    (this.compactedMatrixAttr.array as Float32Array).set(this.packedMatrices);
    this.compactedMatrixAttr.setUsage(THREE.DynamicDrawUsage);
    this.compactedMatrixAttr.needsUpdate = true;

    if (this.hasColor && this.packedColors) {
      const colArr = new Float32Array(this.fullCount * 3);
      colArr.set(this.packedColors);
      im.instanceColor = new THREE.InstancedBufferAttribute(colArr, 3);
      im.instanceColor.setUsage(THREE.DynamicDrawUsage);
      im.instanceColor.needsUpdate = true;
    }
    im.computeBoundingSphere();

    this.mesh = im;
  }

  public update(culler: OcclusionCuller): void {
    let mask = 0;
    for (let i = 0; i < this.sectors.length; i++) {
      const s = this.sectors[i];
      // Shadow casters use a shadow-swept bounding box so off-screen casters whose shadow enters the view never pop
      const visible = this.castShadow
        ? culler.isBoxVisible(
            s.minX - 12,
            s.minY - 3,
            s.minZ - 10,
            s.maxX + 4,
            s.maxY + 2,
            s.maxZ + 10,
            0,
          )
        : culler.isBoxVisible(s.minX, s.minY, s.minZ, s.maxX, s.maxY, s.maxZ, this.minScreenPx);
      if (visible) {
        mask |= 1 << i;
      }
    }
    if (mask === this.lastMask) return;
    this.lastMask = mask;

    let outCount = 0;
    const matDst = this.compactedMatrixAttr.array as Float32Array;
    const colDst = this.mesh.instanceColor ? (this.mesh.instanceColor.array as Float32Array) : null;
    const vec4Dst = this.extraVec4Attr ? (this.extraVec4Attr.array as Float32Array) : null;

    for (let i = 0; i < this.sectors.length; i++) {
      if ((mask & (1 << i)) === 0) continue;
      const s = this.sectors[i];
      const matSlice = this.packedMatrices.subarray(s.start * 16, (s.start + s.count) * 16);
      this.compactedMatrices.set(matSlice, outCount * 16);
      matDst.set(matSlice, outCount * 16);
      if (this.packedColors && this.compactedColors && colDst) {
        const colSlice = this.packedColors.subarray(s.start * 3, (s.start + s.count) * 3);
        this.compactedColors.set(colSlice, outCount * 3);
        colDst.set(colSlice, outCount * 3);
      }
      if (this.packedExtraVec4 && vec4Dst) {
        const v4Slice = this.packedExtraVec4.subarray(s.start * 4, (s.start + s.count) * 4);
        vec4Dst.set(v4Slice, outCount * 4);
      }
      outCount += s.count;
    }

    this.visibleCount = outCount;
    this.mesh.instanceMatrix = this.compactedMatrixAttr;
    this.mesh.count = outCount;
    this.mesh.visible = outCount > 0;
    if (outCount > 0) {
      this.compactedMatrixAttr.needsUpdate = true;
      if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
      if (this.extraVec4Attr) this.extraVec4Attr.needsUpdate = true;
    }
  }
}

// ============================================================================
// MAIN ENVIRONMENT BUILDER
// ============================================================================

function createEnvironmentStages(
  scene: THREE.Scene,
  maxAnisotropy: number,
  isSoftwareGl: boolean,
  isMobileGpu: boolean,
  msaaSamples: number,
  envTex: EnvironmentTextures,
) {
  const disposables: Array<{ dispose: () => void }> = [envTex];
  const depthPassExcluded: THREE.Object3D[] = [];
  const sectorPools: SectorCompactedInstanced[] = [];
  const terrainOccluderMesh = buildTerrainOccluderMesh();

  const shared: SharedEnvUniforms = {
    uTime: { value: 0 },
    uSunDir: { value: new THREE.Vector3(0.62, 0.27, 0.73).normalize() },
    uSunColor: { value: new THREE.Color(0xffca86) },
    uHazeHorizon: { value: new THREE.Color(0xdcc0a0) },
    uHazeZenith: { value: new THREE.Color(0x6c9bd2) },
    uFogColor: { value: new THREE.Color(0xd9ad7f) },
    uCamPos: { value: new THREE.Vector3(-21, 4, -4) },
  };

  const distribution = computeValleyDistribution(88421);
  const envShadowMap = buildEnvShadowMapTexture(distribution.trees, distribution.rocks);
  disposables.push(envShadowMap);
  const allTreeSpots: Array<{ x: number; z: number; sc: number }> = [];
  const boulderAnchors: Array<{ x: number; z: number; r: number }> = [];
  for (const t of distribution.trees) {
    allTreeSpots.push({ x: t.x, z: t.z, sc: Math.max(t.scale, t.trunkBaseRadius * 1.35) });
  }
  for (const r of distribution.rocks) {
    boulderAnchors.push({ x: r.x, z: r.z, r: r.boundRadius });
  }

  const terrainReaction = new TerrainReactionController();
  let terrainRes: {
    group: THREE.Group;
    chunks: TerrainChunk[];
    disposables: Array<{ dispose: () => void }>;
  };
  let cloudRes: { mesh: THREE.Mesh; disposables: Array<{ dispose: () => void }> };

  const dummy = new THREE.Object3D();
  const tint = new THREE.Color();
  const rand = createRng(88421);
  let shrubFoliageMat!: THREE.MeshStandardMaterial;
  let fernFoliageMat!: THREE.MeshStandardMaterial;
  let overhangMesh!: THREE.InstancedMesh;
  let overhangCursor = 0;
  let overhangCount = 0;
  const MAX_OVERHANG_SEGMENTS = 180;

  const initTerrainSync = () => {
    terrainRes = createPhotorealTerrain(envTex, shared, terrainReaction, envShadowMap, isSoftwareGl);
    scene.add(terrainRes.group);
    disposables.push(...terrainRes.disposables);
  };

  const initTerrainAsync = async (yieldFn: () => Promise<void>) => {
    terrainRes = await createPhotorealTerrainAsync(envTex, shared, terrainReaction, envShadowMap, isSoftwareGl, yieldFn);
    scene.add(terrainRes.group);
    disposables.push(...terrainRes.disposables);
  };

  const initClouds = () => {
    cloudRes = createVolumetricCloudDome(shared);
    scene.add(cloudRes.mesh);
    depthPassExcluded.push(cloudRes.mesh);
    disposables.push(...cloudRes.disposables);
  };

  interface TreeAssetsBundle {
    oakTextures: TreeTextureSuite;
    pineTextures: PineTextureSuite;
    sakuraTextures: SakuraTextureSuite;
    rockTextures: RockTextureSuite;
    oakMaterials: TreeMaterials;
    pineMaterials: PineMaterials;
    sakuraMaterials: SakuraMaterials;
    rockMaterial: THREE.MeshStandardMaterial;
    oakDepthMat: THREE.MeshDepthMaterial;
    pineDepthMat: THREE.MeshDepthMaterial;
    sakuraDepthMat: THREE.MeshDepthMaterial;
    oakBlueprints: Array<{ woodGeo: THREE.BufferGeometry; bp: TreeBlueprint }>;
    pineBlueprints: Array<{ woodGeo: THREE.BufferGeometry; bp: PineBlueprint }>;
    sakuraBlueprints: Array<{ woodGeo: THREE.BufferGeometry; bp: SakuraBlueprint }>;
    leafGeo: THREE.BufferGeometry;
    outerLeafGeo: THREE.BufferGeometry;
    needleGeo: THREE.BufferGeometry;
    outerNeedleGeo: THREE.BufferGeometry;
    umbelGeo: THREE.BufferGeometry;
    heroBlossomGeo: THREE.BufferGeometry;
    budGeo: THREE.BufferGeometry;
    petalGeo: THREE.BufferGeometry;
    rockGeos: THREE.BufferGeometry[];
  }

  let oakTexSuite: TreeTextureSuite | null = null;
  let pineTexSuite: PineTextureSuite | null = null;
  let sakuraTexSuite: SakuraTextureSuite | null = null;
  let rockTexSuite: RockTextureSuite | null = null;
  let bundle: TreeAssetsBundle | null = null;

  const finalizeTreeAssets = () => {
    const useAlphaToCoverage = !isSoftwareGl && msaaSamples >= 2;
    const oakTextures = oakTexSuite!;
    const pineTextures = pineTexSuite!;
    const sakuraTextures = sakuraTexSuite!;
    const rockTextures = rockTexSuite!;
    const sunDir = shared.uSunDir.value;

    const oakMaterials = createTreeMaterials(oakTextures, sunDir, useAlphaToCoverage, shared);
    const pineMaterials = createPineMaterials(
      pineTextures,
      oakTextures.mossAlbedo,
      oakTextures.mossNormal,
      sunDir,
      useAlphaToCoverage,
      shared,
    );
    const sakuraMaterials = createSakuraMaterials(
      sakuraTextures,
      oakTextures.mossAlbedo,
      oakTextures.mossNormal,
      sunDir,
      useAlphaToCoverage,
      shared,
    );
    const rockMaterial = createRockMaterial(rockTextures, oakTextures.mossAlbedo, sunDir, shared);

    fernFoliageMat = createBotanicalFoliageMaterial(
      envTex.fernFrond,
      shared,
      'photoreal-fern-foliage-v2',
      0xb4e84a,
      1.35,
      useAlphaToCoverage,
    );
    shrubFoliageMat = createBotanicalFoliageMaterial(
      {
        map: pineTextures.pineNeedleAlbedo,
        normalMap: pineTextures.pineNeedleNormal,
        translucencyMap: pineTextures.pineNeedleTranslucency,
      },
      shared,
      'photoreal-juniper-shrub-v2',
      0xa6d84e,
      1.05,
      useAlphaToCoverage,
    );

    const oakDepthMat = new THREE.MeshDepthMaterial({
      map: oakTextures.leafAlbedo,
      alphaTest: 0.37,
      depthPacking: THREE.RGBADepthPacking,
      side: THREE.DoubleSide,
    });
    const pineDepthMat = new THREE.MeshDepthMaterial({
      map: pineTextures.pineNeedleAlbedo,
      alphaTest: 0.34,
      depthPacking: THREE.RGBADepthPacking,
      side: THREE.DoubleSide,
    });
    const sakuraDepthMat = new THREE.MeshDepthMaterial({
      map: sakuraTextures.sakuraBlossomAlbedo,
      alphaTest: 0.42,
      depthPacking: THREE.RGBADepthPacking,
      side: THREE.DoubleSide,
    });

    disposables.push(
      oakMaterials,
      pineMaterials,
      sakuraMaterials,
      rockMaterial,
      fernFoliageMat,
      shrubFoliageMat,
      oakDepthMat,
      pineDepthMat,
      sakuraDepthMat,
    );

    const oakBlueprints = [1337, 2749].map((seed) => {
      const bp = generateTreeBlueprint(seed);
      const woodGeo = safeMerge([bp.trunkGeometry, bp.boughsGeometry]);
      disposables.push(woodGeo, bp.twigsGeometry, bp.mossGeometry, bp.fungiGeometry);
      return { woodGeo, bp };
    });

    const pineBlueprints = [4827, 5913].map((seed) => {
      const bp = generatePineBlueprint(seed);
      const woodGeo = safeMerge([bp.trunkGeometry, bp.boughsGeometry]);
      disposables.push(woodGeo, bp.twigsGeometry, bp.conesGeometry, bp.mossGeometry);
      return { woodGeo, bp };
    });

    const sakuraBlueprints = [6029, 7141].map((seed) => {
      const bp = generateSakuraBlueprint(seed);
      const woodGeo = safeMerge([bp.trunkGeometry, bp.boughsGeometry]);
      disposables.push(
        woodGeo,
        bp.twigsGeometry,
        bp.peelingBarkGeometry,
        bp.mossGeometry,
      );
      return { woodGeo, bp };
    });

    const leafGeo = createLeafClusterGeometry();
    const outerLeafGeo = createOuterLeafClusterGeometry();
    const needleGeo = createPineNeedleClusterGeometry();
    const outerNeedleGeo = createOuterPineNeedleClusterGeometry();
    const umbelGeo = createSakuraUmbel3DGeometry();
    const heroBlossomGeo = createHeroBlossom3DGeometry();
    const budGeo = createSakuraBudGeometry();
    const petalGeo = createSinglePetalGeometry();
    const rockGeos = [generateForestRockGeometry(707), generateForestRockGeometry(1709)];

    disposables.push(
      leafGeo,
      outerLeafGeo,
      needleGeo,
      outerNeedleGeo,
      umbelGeo,
      heroBlossomGeo,
      budGeo,
      petalGeo,
      ...rockGeos,
    );

    bundle = {
      oakTextures,
      pineTextures,
      sakuraTextures,
      rockTextures,
      oakMaterials,
      pineMaterials,
      sakuraMaterials,
      rockMaterial,
      oakDepthMat,
      pineDepthMat,
      sakuraDepthMat,
      oakBlueprints,
      pineBlueprints,
      sakuraBlueprints,
      leafGeo,
      outerLeafGeo,
      needleGeo,
      outerNeedleGeo,
      umbelGeo,
      heroBlossomGeo,
      budGeo,
      petalGeo,
      rockGeos,
    };
  };

  const stepInitTreeAndRockAssetsSync = () => {
    oakTexSuite = createTreeTextureSuite(maxAnisotropy, isSoftwareGl);
    pineTexSuite = createPineTextureSuite(maxAnisotropy, isSoftwareGl);
    sakuraTexSuite = createSakuraTextureSuite(maxAnisotropy, isSoftwareGl);
    rockTexSuite = buildRockTextures(maxAnisotropy, isSoftwareGl);
    disposables.push(oakTexSuite, pineTexSuite, sakuraTexSuite, rockTexSuite);
    finalizeTreeAssets();
  };

  const initTreeAndRockAssetsAsync = async (yieldFn: () => Promise<void>) => {
    oakTexSuite = await createTreeTextureSuiteAsync(maxAnisotropy, isSoftwareGl, yieldFn);
    disposables.push(oakTexSuite);
    pineTexSuite = await createPineTextureSuiteAsync(maxAnisotropy, isSoftwareGl, yieldFn);
    disposables.push(pineTexSuite);
    sakuraTexSuite = await createSakuraTextureSuiteAsync(maxAnisotropy, isSoftwareGl, yieldFn);
    disposables.push(sakuraTexSuite);
    rockTexSuite = buildRockTextures(maxAnisotropy, isSoftwareGl);
    disposables.push(rockTexSuite);
    await yieldFn();
    finalizeTreeAssets();
  };

  const registerPool = (pool: SectorCompactedInstanced, excludeFromDepthPass = false) => {
    sectorPools.push(pool);
    if (pool.ownedGeometry) disposables.push(pool.ownedGeometry);
    if (excludeFromDepthPass) depthPassExcluded.push(pool.mesh);
    scene.add(pool.mesh);
  };

  const stepPlaceForest = () => {
    const b = bundle!;
    const treeMat = new THREE.Matrix4();
    const treeQuat = new THREE.Quaternion();
    const treeEuler = new THREE.Euler();
    const treePos = new THREE.Vector3();
    const treeScale = new THREE.Vector3();
    const clusterLocalMat = new THREE.Matrix4();
    const clusterWorldMat = new THREE.Matrix4();
    const clusterWorldPos = new THREE.Vector3();
    const boxTmp = new THREE.Box3();
    const colorTmp = new THREE.Color();

    const makeTreeMatrix = (t: TreePlacement) => {
      treeEuler.set(t.leanX, t.yaw, t.leanZ);
      treeQuat.setFromEuler(treeEuler);
      treePos.set(t.x, t.y, t.z);
      treeScale.set(t.scale, t.scaleY, t.scale);
      treeMat.compose(treePos, treeQuat, treeScale);
    };

    const makeWholePlacement = (geo: THREE.BufferGeometry): InstancedPlacement => {
      const bb = geo.boundingBox ?? new THREE.Box3(new THREE.Vector3(-4, 0, -4), new THREE.Vector3(4, 12, 4));
      boxTmp.copy(bb).applyMatrix4(treeMat);
      return {
        matrix: new Float32Array(treeMat.elements),
        colorR: 1,
        colorG: 1,
        colorB: 1,
        minX: boxTmp.min.x,
        minY: boxTmp.min.y,
        minZ: boxTmp.min.z,
        maxX: boxTmp.max.x,
        maxY: boxTmp.max.y,
        maxZ: boxTmp.max.z,
      };
    };

    const appendClusterPlacements = (
      dst: InstancedPlacement[],
      instances: FoliageInstanceData[],
      treeScaleScalar: number,
      halfExtentBase: number,
      stride: number,
      boostScale: number,
      applyNaturalJitter: boolean,
    ) => {
      for (let i = 0; i < instances.length; i += stride) {
        const inst = instances[i];
        const sx = inst.scale.x * boostScale;
        const sy = inst.scale.y * boostScale;
        const sz = inst.scale.z * boostScale;
        clusterLocalMat.compose(inst.position, inst.quaternion, treeScale.set(sx, sy, sz));
        clusterWorldMat.multiplyMatrices(treeMat, clusterLocalMat);
        clusterWorldPos.copy(inst.position).applyMatrix4(treeMat);
        const rad = Math.max(sx, sy, sz) * treeScaleScalar * halfExtentBase;
        colorTmp.copy(inst.color);
        if (applyNaturalJitter) {
          colorTmp.multiplyScalar(0.95 + rand() * 0.1);
        }
        dst.push({
          matrix: new Float32Array(clusterWorldMat.elements),
          colorR: colorTmp.r,
          colorG: colorTmp.g,
          colorB: colorTmp.b,
          extraVec4: [inst.radialNorm, inst.heightNorm, inst.phase, inst.translucency],
          minX: clusterWorldPos.x - rad,
          minY: clusterWorldPos.y - rad,
          minZ: clusterWorldPos.z - rad,
          maxX: clusterWorldPos.x + rad,
          maxY: clusterWorldPos.y + rad,
          maxZ: clusterWorldPos.z + rad,
        });
      }
    };

    // ------------------------------------------------------------------
    // SPECIES 1: ANCIENT OAK (trunk+boughs, twigs, moss, fungi, foliage)
    // ------------------------------------------------------------------
    const oakShadowLeaf: InstancedPlacement[] = [];
    const oakOuterLeaf: InstancedPlacement[] = [];
    for (let v = 0; v < b.oakBlueprints.length; v++) {
      const { woodGeo, bp } = b.oakBlueprints[v];
      const shadowWood: InstancedPlacement[] = [];
      const outerWood: InstancedPlacement[] = [];
      const twigs: InstancedPlacement[] = [];
      const moss: InstancedPlacement[] = [];
      const fungi: InstancedPlacement[] = [];

      for (const t of distribution.trees) {
        if (t.species !== 'oak' || t.variant !== v) continue;
        makeTreeMatrix(t);
        const wp = makeWholePlacement(woodGeo);
        if (t.inShadowFrustum) {
          shadowWood.push(wp);
          twigs.push(makeWholePlacement(bp.twigsGeometry));
          moss.push(makeWholePlacement(bp.mossGeometry));
          fungi.push(makeWholePlacement(bp.fungiGeometry));
          if (!isSoftwareGl) {
            const leafStride = 3;
            const leafBoost = 1.32;
            const leafExtent = 1.32;
            appendClusterPlacements(oakShadowLeaf, bp.foliageInstances, t.scale, leafExtent, leafStride, leafBoost, false);
          } else {
            appendClusterPlacements(oakShadowLeaf, bp.foliageInstances, t.scale, 1.35, 3, 1.34, false);
          }
        } else {
          outerWood.push(wp);
          const outerStride = 3;
          const outerBoost = 1.22;
          const outerExtent = 1.24;
          appendClusterPlacements(oakOuterLeaf, bp.foliageInstances, t.scale, outerExtent, outerStride, outerBoost, false);
        }
      }

      if (shadowWood.length > 0) {
        registerPool(
          new SectorCompactedInstanced(woodGeo, b.oakMaterials.barkMaterial, shadowWood, {
            hasColor: false,
            castShadow: !isSoftwareGl,
            receiveShadow: true,
            minScreenPx: 3,
          }),
        );
      }
      if (outerWood.length > 0) {
        registerPool(
          new SectorCompactedInstanced(woodGeo, b.oakMaterials.barkMaterial, outerWood, {
            hasColor: false,
            castShadow: false,
            receiveShadow: false,
            minScreenPx: 3,
          }),
          true,
        );
      }
      if (twigs.length > 0) {
        registerPool(
          new SectorCompactedInstanced(bp.twigsGeometry, b.oakMaterials.twigMaterial, twigs, {
            hasColor: false,
            castShadow: false,
            receiveShadow: false,
            minScreenPx: 8,
          }),
          true,
        );
      }
      if (moss.length > 0) {
        registerPool(
          new SectorCompactedInstanced(bp.mossGeometry, b.oakMaterials.mossMaterial, moss, {
            hasColor: false,
            castShadow: false,
            receiveShadow: true,
            minScreenPx: 12,
          }),
          true,
        );
      }
      if (fungi.length > 0) {
        registerPool(
          new SectorCompactedInstanced(bp.fungiGeometry, b.oakMaterials.fungiMaterial, fungi, {
            hasColor: false,
            castShadow: false,
            receiveShadow: false,
            minScreenPx: 14,
          }),
          true,
        );
      }
    }
    if (oakShadowLeaf.length > 0) {
      registerPool(
        new SectorCompactedInstanced(b.leafGeo, b.oakMaterials.foliageMaterial, oakShadowLeaf, {
          hasColor: true,
          castShadow: !isSoftwareGl,
          receiveShadow: false,
          customDepthMaterial: !isSoftwareGl ? b.oakDepthMat : undefined,
          extraVec4AttrName: 'aLeafData',
          minScreenPx: 3,
          cols: 6,
          rows: 5,
        }),
        true,
      );
    }
    if (oakOuterLeaf.length > 0) {
      registerPool(
        new SectorCompactedInstanced(b.outerLeafGeo, b.oakMaterials.outerFoliageMaterial, oakOuterLeaf, {
          hasColor: true,
          castShadow: false,
          receiveShadow: false,
          extraVec4AttrName: 'aLeafData',
          minScreenPx: 4,
          cols: 6,
          rows: 5,
        }),
        true,
      );
    }

    // ------------------------------------------------------------------
    // SPECIES 2: OLD-GROWTH MOUNTAIN PINE (wood, twigs, cones, moss, needles)
    // ------------------------------------------------------------------
    const pineShadowNeedles: InstancedPlacement[] = [];
    const pineOuterNeedles: InstancedPlacement[] = [];
    for (let v = 0; v < b.pineBlueprints.length; v++) {
      const { woodGeo, bp } = b.pineBlueprints[v];
      const shadowWood: InstancedPlacement[] = [];
      const outerWood: InstancedPlacement[] = [];
      const twigs: InstancedPlacement[] = [];
      const cones: InstancedPlacement[] = [];
      const moss: InstancedPlacement[] = [];

      for (const t of distribution.trees) {
        if (t.species !== 'pine' || t.variant !== v) continue;
        makeTreeMatrix(t);
        const wp = makeWholePlacement(woodGeo);
        if (t.inShadowFrustum) {
          shadowWood.push(wp);
          twigs.push(makeWholePlacement(bp.twigsGeometry));
          cones.push(makeWholePlacement(bp.conesGeometry));
          moss.push(makeWholePlacement(bp.mossGeometry));
          if (!isSoftwareGl) {
            const needleStride = 3;
            const needleBoost = 1.32;
            const needleExtent = 1.32;
            appendClusterPlacements(pineShadowNeedles, bp.needleInstances, t.scale, needleExtent, needleStride, needleBoost, false);
          } else {
            appendClusterPlacements(pineShadowNeedles, bp.needleInstances, t.scale, 1.34, 3, 1.34, false);
          }
        } else {
          outerWood.push(wp);
          const outerStride = 3;
          const outerBoost = 1.22;
          const outerExtent = 1.24;
          appendClusterPlacements(pineOuterNeedles, bp.needleInstances, t.scale, outerExtent, outerStride, outerBoost, false);
        }
      }

      if (shadowWood.length > 0) {
        registerPool(
          new SectorCompactedInstanced(woodGeo, b.pineMaterials.pineBarkMaterial, shadowWood, {
            hasColor: false,
            castShadow: !isSoftwareGl,
            receiveShadow: true,
            minScreenPx: 3,
          }),
        );
      }
      if (outerWood.length > 0) {
        registerPool(
          new SectorCompactedInstanced(woodGeo, b.pineMaterials.pineBarkMaterial, outerWood, {
            hasColor: false,
            castShadow: false,
            receiveShadow: false,
            minScreenPx: 3,
          }),
          true,
        );
      }
      if (twigs.length > 0) {
        registerPool(
          new SectorCompactedInstanced(bp.twigsGeometry, b.pineMaterials.pineTwigMaterial, twigs, {
            hasColor: false,
            castShadow: false,
            receiveShadow: false,
            minScreenPx: 8,
          }),
          true,
        );
      }
      if (cones.length > 0) {
        registerPool(
          new SectorCompactedInstanced(bp.conesGeometry, b.pineMaterials.pineConeMaterial, cones, {
            hasColor: false,
            castShadow: false,
            receiveShadow: false,
            minScreenPx: 12,
          }),
          true,
        );
      }
      if (moss.length > 0) {
        registerPool(
          new SectorCompactedInstanced(bp.mossGeometry, b.pineMaterials.pineMossMaterial, moss, {
            hasColor: false,
            castShadow: false,
            receiveShadow: true,
            minScreenPx: 12,
          }),
          true,
        );
      }
    }
    if (pineShadowNeedles.length > 0) {
      registerPool(
        new SectorCompactedInstanced(b.needleGeo, b.pineMaterials.pineNeedleMaterial, pineShadowNeedles, {
          hasColor: true,
          castShadow: !isSoftwareGl,
          receiveShadow: false,
          customDepthMaterial: !isSoftwareGl ? b.pineDepthMat : undefined,
          extraVec4AttrName: 'aLeafData',
          minScreenPx: 3,
          cols: 6,
          rows: 5,
        }),
        true,
      );
    }
    if (pineOuterNeedles.length > 0) {
      registerPool(
        new SectorCompactedInstanced(b.outerNeedleGeo, b.pineMaterials.outerNeedleMaterial, pineOuterNeedles, {
          hasColor: true,
          castShadow: false,
          receiveShadow: false,
          extraVec4AttrName: 'aLeafData',
          minScreenPx: 3,
          cols: 6,
          rows: 5,
        }),
        true,
      );
    }

    // ------------------------------------------------------------------
    // SPECIES 3: ORIENTAL NIWAKI SAKURA (wood, peeling bark, twigs, moss, 3D umbels, hero blossoms, buds, petals)
    // ------------------------------------------------------------------
    const sakuraUmbels: InstancedPlacement[] = [];
    const sakuraHeroes: InstancedPlacement[] = [];
    const sakuraBuds: InstancedPlacement[] = [];
    const sakuraPetals: InstancedPlacement[] = [];
    const petalQuat = new THREE.Quaternion();

    for (let v = 0; v < b.sakuraBlueprints.length; v++) {
      const { woodGeo, bp } = b.sakuraBlueprints[v];
      const woodList: InstancedPlacement[] = [];
      const peelList: InstancedPlacement[] = [];
      const twigList: InstancedPlacement[] = [];
      const mossList: InstancedPlacement[] = [];

      for (const t of distribution.trees) {
        if (t.species !== 'sakura' || t.variant !== v) continue;
        makeTreeMatrix(t);
        woodList.push(makeWholePlacement(woodGeo));
        peelList.push(makeWholePlacement(bp.peelingBarkGeometry));
        twigList.push(makeWholePlacement(bp.twigsGeometry));
        mossList.push(makeWholePlacement(bp.mossGeometry));

        const umbelStride = isSoftwareGl ? 3 : 2;
        const umbelBoost = isSoftwareGl ? 1.18 : 1.06;
        const heroStride = isSoftwareGl ? 6 : (isMobileGpu ? 6 : 5);
        const heroBoost = 1.18;
        const budStride = isSoftwareGl ? 5 : 4;
        const budBoost = 1.24;
        appendClusterPlacements(sakuraUmbels, bp.blossomInstances, t.scale, 0.62, umbelStride, umbelBoost, false);
        appendClusterPlacements(sakuraHeroes, bp.heroBlossomInstances, t.scale, 0.28, heroStride, heroBoost, false);
        appendClusterPlacements(sakuraBuds, bp.budInstances, t.scale, 0.28, budStride, budBoost, false);

        for (let pIdx = 0; pIdx < bp.driftingPetals.length; pIdx++) {
          const p: PetalDriftData = bp.driftingPetals[pIdx];
          clusterLocalMat.compose(p.origin, petalQuat, treeScale.set(p.scale, p.scale, p.scale));
          clusterWorldMat.multiplyMatrices(treeMat, clusterLocalMat);
          clusterWorldPos.copy(p.origin).applyMatrix4(treeMat);
          const swayR = (p.swayAmp + 0.2) * t.scale;
          sakuraPetals.push({
            matrix: new Float32Array(clusterWorldMat.elements),
            colorR: p.color.r,
            colorG: p.color.g,
            colorB: p.color.b,
            extraVec4: [p.phase, p.speed, p.swayAmp, 1.0],
            minX: clusterWorldPos.x - swayR,
            minY: clusterWorldPos.y - 3.6 * t.scaleY,
            minZ: clusterWorldPos.z - swayR,
            maxX: clusterWorldPos.x + swayR,
            maxY: clusterWorldPos.y + 0.4 * t.scaleY,
            maxZ: clusterWorldPos.z + swayR,
          });
        }
      }

      if (woodList.length > 0) {
        registerPool(
          new SectorCompactedInstanced(woodGeo, b.sakuraMaterials.sakuraBarkMaterial, woodList, {
            hasColor: false,
            castShadow: !isSoftwareGl,
            receiveShadow: true,
            minScreenPx: 3,
          }),
        );
      }
      if (peelList.length > 0) {
        registerPool(
          new SectorCompactedInstanced(bp.peelingBarkGeometry, b.sakuraMaterials.sakuraPeelMaterial, peelList, {
            hasColor: false,
            castShadow: false,
            receiveShadow: false,
            minScreenPx: 14,
          }),
          true,
        );
      }
      if (twigList.length > 0) {
        registerPool(
          new SectorCompactedInstanced(bp.twigsGeometry, b.sakuraMaterials.sakuraTwigMaterial, twigList, {
            hasColor: false,
            castShadow: false,
            receiveShadow: false,
            minScreenPx: 8,
          }),
          true,
        );
      }
      if (mossList.length > 0) {
        registerPool(
          new SectorCompactedInstanced(bp.mossGeometry, b.sakuraMaterials.sakuraMossMaterial, mossList, {
            hasColor: false,
            castShadow: false,
            receiveShadow: true,
            minScreenPx: 12,
          }),
          true,
        );
      }
    }

    if (sakuraUmbels.length > 0) {
      registerPool(
        new SectorCompactedInstanced(b.umbelGeo, b.sakuraMaterials.sakuraBlossomMaterial, sakuraUmbels, {
          hasColor: true,
          castShadow: !isSoftwareGl && !isMobileGpu,
          receiveShadow: false,
          customDepthMaterial: !isSoftwareGl && !isMobileGpu ? b.sakuraDepthMat : undefined,
          extraVec4AttrName: 'aLeafData',
          minScreenPx: 4,
          cols: 6,
          rows: 5,
        }),
        true,
      );
    }
    if (sakuraHeroes.length > 0) {
      registerPool(
        new SectorCompactedInstanced(b.heroBlossomGeo, b.sakuraMaterials.sakuraHeroBlossomMaterial, sakuraHeroes, {
          hasColor: true,
          castShadow: false,
          receiveShadow: false,
          extraVec4AttrName: 'aLeafData',
          minScreenPx: 14,
          cols: 6,
          rows: 5,
        }),
        true,
      );
    }
    if (sakuraBuds.length > 0) {
      registerPool(
        new SectorCompactedInstanced(b.budGeo, b.sakuraMaterials.sakuraBudMaterial, sakuraBuds, {
          hasColor: true,
          castShadow: false,
          receiveShadow: false,
          minScreenPx: 14,
          cols: 6,
          rows: 5,
        }),
        true,
      );
    }
    if (sakuraPetals.length > 0) {
      registerPool(
        new SectorCompactedInstanced(b.petalGeo, b.sakuraMaterials.petalMaterial, sakuraPetals, {
          hasColor: true,
          castShadow: false,
          receiveShadow: false,
          extraVec4AttrName: 'aPetalDrift',
          minScreenPx: 12,
          cols: 6,
          rows: 5,
        }),
        true,
      );
    }
  };

  const stepPlaceRocks = () => {
    const b = bundle!;
    const rockBuckets: Array<{ shadow: InstancedPlacement[]; outer: InstancedPlacement[] }> = [
      { shadow: [], outer: [] },
      { shadow: [], outer: [] },
    ];

    for (let i = 0; i < distribution.rocks.length; i++) {
      const r: RockPlacement = distribution.rocks[i];
      dummy.position.set(r.x, r.y, r.z);
      dummy.rotation.set(r.rotX, r.rotY, r.rotZ);
      dummy.scale.set(r.scaleX, r.scaleY, r.scaleZ);
      dummy.updateMatrix();
      const extX = r.scaleX * 1.45;
      const extY = r.scaleY * 1.35;
      const extZ = r.scaleZ * 1.45;
      const place: InstancedPlacement = {
        matrix: new Float32Array(dummy.matrix.elements),
        colorR: 1,
        colorG: 1,
        colorB: 1,
        minX: r.x - extX,
        minY: r.y - 0.15,
        minZ: r.z - extZ,
        maxX: r.x + extX,
        maxY: r.y + extY,
        maxZ: r.z + extZ,
      };
      if (r.inShadowFrustum) rockBuckets[r.variant].shadow.push(place);
      else rockBuckets[r.variant].outer.push(place);
    }

    for (let v = 0; v < b.rockGeos.length; v++) {
      const { shadow, outer } = rockBuckets[v];
      if (shadow.length > 0) {
        registerPool(
          new SectorCompactedInstanced(b.rockGeos[v], b.rockMaterial, shadow, {
            hasColor: false,
            castShadow: !isSoftwareGl,
            receiveShadow: true,
            minScreenPx: 3,
          }),
        );
      }
      if (outer.length > 0) {
        registerPool(
          new SectorCompactedInstanced(b.rockGeos[v], b.rockMaterial, outer, {
            hasColor: false,
            castShadow: false,
            receiveShadow: true,
            minScreenPx: 3,
          }),
        );
      }
    }
  };

  const stepBuildUndergrowth = () => {
  // 5. Forest Undergrowth: Instanced 3D Alpine Ferns & Juniper Shrubs
  const fernGeo = createAlpineFernGeo();
  const shrubGeo = createAlpineShrubGeo();
  disposables.push(fernGeo, shrubGeo);

  const fernSpots: Array<{ x: number; z: number; sc: number; yaw: number }> = [];
  for (const t of allTreeSpots) {
    if (Math.hypot(t.x, t.z) > 65) continue;
    const count = 1 + Math.floor(rand() * 3);
    for (let k = 0; k < count && fernSpots.length < 180; k++) {
      const a = rand() * Math.PI * 2;
      const d = t.sc + 0.45 + rand() * 2.1;
      const fx = t.x + Math.cos(a) * d;
      const fz = t.z + Math.sin(a) * d;
      if (pathSdfAt(fx, fz) < 0.8) continue;
      if (!isPointInSceneEnvelope(fx, fz, 1.2, false, 1.4)) continue;
      fernSpots.push({ x: fx, z: fz, sc: 0.72 + rand() * 0.65, yaw: rand() * Math.PI * 2 });
    }
  }
  for (const b of boulderAnchors) {
    if (Math.hypot(b.x, b.z) > 48) continue;
    for (let k = 0; k < 2 && fernSpots.length < 210; k++) {
      const a = rand() * Math.PI * 2;
      const d = b.r * (0.95 + rand() * 0.65);
      const fx = b.x + Math.cos(a) * d;
      const fz = b.z + Math.sin(a) * d;
      if (pathSdfAt(fx, fz) < 0.6) continue;
      if (!isPointInSceneEnvelope(fx, fz, 1.2, false, 1.4)) continue;
      fernSpots.push({ x: fx, z: fz, sc: 0.65 + rand() * 0.55, yaw: rand() * Math.PI * 2 });
    }
  }

  if (fernSpots.length > 0) {
    const fernPlacements: InstancedPlacement[] = [];
    for (let i = 0; i < fernSpots.length; i++) {
      const f = fernSpots[i];
      const fy = groundHeightAt(f.x, f.z) - 0.04;
      dummy.position.set(f.x, fy, f.z);
      dummy.rotation.set(0, f.yaw, 0);
      dummy.scale.setScalar(f.sc);
      dummy.updateMatrix();
      const fShade = 0.72 + rand() * 0.28;
      tint.setRGB(fShade * 0.88, fShade * 1.04, fShade * 0.76);
      const rad = f.sc * 1.3;
      fernPlacements.push({
        matrix: new Float32Array(dummy.matrix.elements),
        colorR: tint.r,
        colorG: tint.g,
        colorB: tint.b,
        minX: f.x - rad,
        minY: fy - 0.1,
        minZ: f.z - rad,
        maxX: f.x + rad,
        maxY: fy + f.sc * 1.1,
        maxZ: f.z + rad,
      });
    }
    const fernPool = new SectorCompactedInstanced(fernGeo, fernFoliageMat, fernPlacements, {
      hasColor: true,
      castShadow: false,
      receiveShadow: false,
      minScreenPx: 5,
    });
    sectorPools.push(fernPool);
    depthPassExcluded.push(fernPool.mesh);
    scene.add(fernPool.mesh);
  }

  // Low Alpine Juniper Shrubs transitioning meadow -> forest edge
  const shrubSpots: Array<{ x: number; z: number; sc: number; yaw: number }> = [];
  for (let i = 0; i < 64 && shrubSpots.length < 48; i++) {
    const src = i < boulderAnchors.length ? boulderAnchors[i] : allTreeSpots[i % allTreeSpots.length];
    if (!src || Math.hypot(src.x, src.z) > 58) continue;
    const a = rand() * Math.PI * 2;
    const d = 1.6 + rand() * 2.8;
    const sx = src.x + Math.cos(a) * d;
    const sz = src.z + Math.sin(a) * d;
    if (Math.abs(sx) < 25 && Math.abs(sz) < 10.5) continue;
    if (!isPointInSceneEnvelope(sx, sz, 1.4, false, 1.8)) continue;
    shrubSpots.push({ x: sx, z: sz, sc: 0.75 + rand() * 0.62, yaw: rand() * Math.PI * 2 });
  }
  if (shrubSpots.length > 0) {
    const shrubPlacements: InstancedPlacement[] = [];
    for (let i = 0; i < shrubSpots.length; i++) {
      const s = shrubSpots[i];
      const sy = groundHeightAt(s.x, s.z) - 0.08;
      dummy.position.set(s.x, sy, s.z);
      dummy.rotation.set(0, s.yaw, 0);
      dummy.scale.set(s.sc * 1.15, s.sc * 0.85, s.sc);
      dummy.updateMatrix();
      const sShade = 0.70 + rand() * 0.28;
      tint.setRGB(sShade * 0.9, sShade * 1.02, sShade * 0.82);
      const rad = s.sc * 1.5;
      shrubPlacements.push({
        matrix: new Float32Array(dummy.matrix.elements),
        colorR: tint.r,
        colorG: tint.g,
        colorB: tint.b,
        minX: s.x - rad,
        minY: sy - 0.1,
        minZ: s.z - rad,
        maxX: s.x + rad,
        maxY: sy + s.sc * 1.3,
        maxZ: s.z + rad,
      });
    }
    const shrubPool = new SectorCompactedInstanced(shrubGeo, shrubFoliageMat, shrubPlacements, {
      hasColor: true,
      castShadow: false,
      receiveShadow: false,
      minScreenPx: 5,
    });
    sectorPools.push(shrubPool);
    depthPassExcluded.push(shrubPool.mesh);
    scene.add(shrubPool.mesh);
  }

  };

  const stepBuildGrassAndFlowers = () => {
  // 6. Dense GPU-Animated Curved Meadow Grass
  const grassGeo = createCurvedGrassClumpGeo();
  const grassMat = createMeadowGrassMaterial(shared, terrainReaction);
  disposables.push(grassGeo, grassMat);

  const grassSpots: Array<{ x: number; z: number; scX: number; scY: number; yaw: number; warm: number; shade: number }> = [];

  const isInsideFortressOrSlingshot = (x: number, z: number): boolean => {
    if (Math.hypot(x + 19.5, z) < 2.2) return true;
    if (x > 7.5 && x < 23.5 && Math.abs(z) < 4.5) return true;
    return false;
  };

  for (let i = 0; i < 1250 && grassSpots.length < 960; i++) {
    const x = -23 + rand() * 48;
    const side = i % 2 === 0 ? 1 : -1;
    const edgeOffset = 2.65 + Math.pow(rand(), 1.5) * 5.2;
    const z = pathCenterZ(x) + side * edgeOffset;
    if (isInsideFortressOrSlingshot(x, z)) continue;
    const sdf = pathSdfAt(x, z);
    if (sdf < -0.35) continue;
    if (!isPointInSceneEnvelope(x, z, 0.5, false, 0.8)) continue;

    const edgeFade = Math.min(1, Math.max(0.45, (sdf + 0.35) / 1.35));
    grassSpots.push({
      x,
      z,
      scX: (0.95 + rand() * 0.76) * 1.08,
      scY: (0.8 + rand() * 0.74) * edgeFade,
      yaw: rand() * Math.PI * 2,
      warm: (rand() - 0.5) * 0.16,
      shade: 0.8 + rand() * 0.28,
    });
  }

  for (let attempt = 0; attempt < 3400 && grassSpots.length < 2150; attempt++) {
    const x = -26 + rand() * 58;
    const z = -20 + rand() * 36;
    if (isInsideFortressOrSlingshot(x, z)) continue;
    const sdf = pathSdfAt(x, z);
    if (sdf < 0.05) continue;
    if (!isPointInSceneEnvelope(x, z, 0.5, false, 0.8)) continue;
    const n = groundNormalAt(x, z, 0.6);
    if (n.y < 0.78) continue;

    const clumpNoise = fbm2D(x * 0.14, z * 0.14, 661, 2);
    if (clumpNoise < 0.24 && rand() > 0.35) continue;

    grassSpots.push({
      x,
      z,
      scX: (1.0 + rand() * 0.84) * 1.08,
      scY: 0.84 + rand() * 0.86,
      yaw: rand() * Math.PI * 2,
      warm: (rand() - 0.5) * 0.2,
      shade: 0.76 + rand() * 0.32,
    });
  }

  for (const b of boulderAnchors) {
    if (Math.hypot(b.x, b.z) > 40) continue;
    for (let k = 0; k < 8 && grassSpots.length < 2350; k++) {
      const a = rand() * Math.PI * 2;
      const d = b.r * (0.85 + rand() * 0.55);
      const gx = b.x + Math.cos(a) * d;
      const gz = b.z + Math.sin(a) * d;
      if (pathSdfAt(gx, gz) < 0.1) continue;
      if (!isPointInSceneEnvelope(gx, gz, 0.5, false, 0.8)) continue;
      grassSpots.push({
        x: gx,
        z: gz,
        scX: (1.04 + rand() * 0.68) * 1.08,
        scY: 1.05 + rand() * 0.68,
        yaw: rand() * Math.PI * 2,
        warm: (rand() - 0.5) * 0.14,
        shade: 0.74 + rand() * 0.26,
      });
    }
  }

  if (grassSpots.length > 0) {
    const grassPlacements: InstancedPlacement[] = [];
    for (let i = 0; i < grassSpots.length; i++) {
      const g = grassSpots[i];
      const gy = groundHeightAt(g.x, g.z) - 0.03;
      dummy.position.set(g.x, gy, g.z);
      dummy.rotation.set(0, g.yaw, 0);
      dummy.scale.set(g.scX, g.scY, g.scX);
      dummy.updateMatrix();
      tint.setRGB(g.shade * (0.94 + g.warm), g.shade * 1.04, g.shade * (0.82 - g.warm * 0.5));
      const rad = g.scX * 0.45;
      grassPlacements.push({
        matrix: new Float32Array(dummy.matrix.elements),
        colorR: tint.r,
        colorG: tint.g,
        colorB: tint.b,
        minX: g.x - rad,
        minY: gy,
        minZ: g.z - rad,
        maxX: g.x + rad,
        maxY: gy + g.scY * 0.55,
        maxZ: g.z + rad,
      });
    }
    const grassPool = new SectorCompactedInstanced(grassGeo, grassMat, grassPlacements, {
      hasColor: true,
      castShadow: false,
      receiveShadow: false,
      minScreenPx: 8,
    });
    sectorPools.push(grassPool);
    depthPassExcluded.push(grassPool.mesh);
    scene.add(grassPool.mesh);
  }

  // Subtle Alpine Wildflower accents
  const flowerGeo = new THREE.OctahedronGeometry(0.055, 0);
  flowerGeo.scale(1.2, 0.45, 1.2);
  const flowerMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.65,
    metalness: 0.0,
    envMapIntensity: 0.35,
  });
  disposables.push(flowerGeo, flowerMat);

  const flowerCount = 240;
  const flowerPlacements: InstancedPlacement[] = [];
  for (let patch = 0; patch < 34 && flowerPlacements.length < flowerCount; patch++) {
    const px = -22 + rand() * 48;
    const side = patch % 2 === 0 ? 1 : -1;
    const pz = pathCenterZ(px) + side * (4.4 + rand() * 11.0);
    if (isInsideFortressOrSlingshot(px, pz) || pathSdfAt(px, pz) < 0.7) continue;
    if (!isPointInSceneEnvelope(px, pz, 1.2, false, 0.8)) continue;
    const isYellow = patch % 3 !== 0;

    for (let k = 0; k < 10 && flowerPlacements.length < flowerCount; k++) {
      const fx = px + (rand() - 0.5) * 2.4;
      const fz = pz + (rand() - 0.5) * 2.4;
      if (pathSdfAt(fx, fz) < 0.5) continue;
      if (!isPointInSceneEnvelope(fx, fz, 0.2, false, 0.6)) continue;
      const fy = groundHeightAt(fx, fz) + 0.16 + rand() * 0.18;
      dummy.position.set(fx, fy, fz);
      dummy.rotation.set((rand() - 0.5) * 0.4, rand() * Math.PI, (rand() - 0.5) * 0.4);
      dummy.scale.setScalar(0.75 + rand() * 0.65);
      dummy.updateMatrix();
      if (isYellow) {
        tint.setHex(0xf6cf52);
      } else {
        tint.setHex(0xf4f0e4);
      }
      flowerPlacements.push({
        matrix: new Float32Array(dummy.matrix.elements),
        colorR: tint.r,
        colorG: tint.g,
        colorB: tint.b,
        minX: fx - 0.15,
        minY: fy - 0.1,
        minZ: fz - 0.15,
        maxX: fx + 0.15,
        maxY: fy + 0.15,
        maxZ: fz + 0.15,
      });
    }
  }
  if (flowerPlacements.length > 0) {
    const flowerPool = new SectorCompactedInstanced(flowerGeo, flowerMat, flowerPlacements, {
      hasColor: true,
      castShadow: false,
      receiveShadow: false,
      minScreenPx: 6,
    });
    sectorPools.push(flowerPool);
    depthPassExcluded.push(flowerPool.mesh);
    scene.add(flowerPool.mesh);
  }

  };

  const stepBuildCraterOverhangs = () => {
  // 7. 3D Sculpted Crater Overhang / Torn-Turf Rim Lips (breaks 2.5D heightfield silhouette)
  const createCraterOverhangGeo = (): THREE.BufferGeometry => {
    const nx = 6;
    const nz = 5;
    const positions: number[] = [];
    const normals: number[] = [];
    const uvs: number[] = [];
    const innerMask: number[] = [];
    const gridPos = (ix: number, iz: number, isTop: boolean): [number, number, number] => {
      const u = ix / nx - 0.5; // tangent along rim [-0.5, 0.5]
      const v = iz / nz; // 0 = outer anchored turf -> 1 = inner cantilevered lip over crater
      const edgeJagged =
        Math.sin(u * 15.7 + 1.2) * 0.14 +
        Math.cos(u * 27.3 - 0.5) * 0.09;
      const widthScale = (1.0 - v * 0.66) * (0.86 + 0.14 * Math.cos(u * 5.6));
      const x = u * 0.96 * widthScale;
      const z = (v * (0.68 + (v > 0.55 ? edgeJagged : edgeJagged * 0.35))) - 0.30;
      const lump = Math.sin(u * 13.5 + v * 6.4) * 0.036 + Math.cos(u * 21.0 - v * 4.2) * 0.02;
      const archDroop = v * v * -0.19 + Math.sin(v * Math.PI) * 0.065 + lump;
      const thickness = (1.0 - v * 0.62) * (0.18 + Math.cos(u * 6.2) * 0.04);
      const y = isTop ? archDroop + 0.025 * (1 - v) : archDroop - thickness;
      return [x, y, z];
    };
    const pushTri = (
      a: [number, number, number],
      b: [number, number, number],
      c: [number, number, number],
      innerVal: number,
    ) => {
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      let nxv = uy * vz - uz * vy;
      let nyv = uz * vx - ux * vz;
      let nzv = ux * vy - uy * vx;
      const len = Math.hypot(nxv, nyv, nzv) || 1;
      nxv /= len; nyv /= len; nzv /= len;
      for (const p of [a, b, c]) {
        positions.push(p[0], p[1], p[2]);
        normals.push(nxv, nyv, nzv);
        uvs.push(p[0] * 1.3 + 0.5, p[2] * 1.3 + 0.5);
        innerMask.push(innerVal);
      }
    };
    for (let ix = 0; ix < nx; ix++) {
      for (let iz = 0; iz < nz; iz++) {
        const t00 = gridPos(ix, iz, true);
        const t10 = gridPos(ix + 1, iz, true);
        const t01 = gridPos(ix, iz + 1, true);
        const t11 = gridPos(ix + 1, iz + 1, true);
        const edgeSide = ix === 0 || ix === nx - 1 ? 0.42 : 0.0;
        const topInner = Math.min(1.0, (iz / nz) * 0.72 + edgeSide);
        pushTri(t00, t01, t11, topInner);
        pushTri(t00, t11, t10, topInner);

        const b00 = gridPos(ix, iz, false);
        const b10 = gridPos(ix + 1, iz, false);
        const b01 = gridPos(ix, iz + 1, false);
        const b11 = gridPos(ix + 1, iz + 1, false);
        pushTri(b00, b11, b01, 1.0);
        pushTri(b00, b10, b11, 1.0);

        if (iz === nz - 1) {
          pushTri(t01, b01, b11, 0.96);
          pushTri(t01, b11, t11, 0.96);
        }
        if (ix === 0) {
          pushTri(t00, b00, b01, 0.92);
          pushTri(t00, b01, t01, 0.92);
        }
        if (ix === nx - 1) {
          pushTri(t10, t11, b11, 0.92);
          pushTri(t10, b11, b10, 0.92);
        }
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(normals), 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uvs), 2));
    geo.setAttribute('aInnerFace', new THREE.BufferAttribute(new Float32Array(innerMask), 1));
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    return geo;
  };

  const overhangGeo = createCraterOverhangGeo();
  const overhangMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: envTex.dirt.map,
    normalMap: envTex.dirt.normalMap,
    normalScale: new THREE.Vector2(1.55, 1.55),
    roughness: 0.96,
    metalness: 0.0,
    envMapIntensity: 0.14,
  });
  overhangMat.customProgramCacheKey = () => 'crater-overhang-lip-v2';
  overhangMat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aInnerFace;
        varying float vOverhangInner;
        varying vec3 vOverhangLocal;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vOverhangInner = aInnerFace;
        vOverhangLocal = position;`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying float vOverhangInner;
        varying vec3 vOverhangLocal;`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        float rootStreak = fract(sin(dot(floor(vOverhangLocal * 30.0), vec3(12.9898, 78.233, 37.719))) * 43758.5453);
        float clodNoise = fract(sin(dot(floor(vOverhangLocal * 12.0), vec3(41.1, 17.7, 93.3))) * 24634.6345);
        // Linear-RGB calibrated colors matching alpine meadow & scorched crater subsoil
        vec3 turfCol = vec3(0.052, 0.082, 0.026);
        vec3 clayCol = vec3(0.042, 0.028, 0.017);
        vec3 scorchCol = vec3(0.016, 0.013, 0.011);
        vec3 rootCol = vec3(0.11, 0.078, 0.040);
        vec3 lipCol = mix(turfCol, clayCol, smoothstep(0.05, 0.48, vOverhangInner + clodNoise * 0.18));
        lipCol = mix(lipCol, scorchCol, smoothstep(0.55, 0.95, vOverhangInner) * 0.68);
        lipCol = mix(lipCol, rootCol, step(0.84, rootStreak) * smoothstep(0.35, 0.92, vOverhangInner) * 0.55);
        diffuseColor.rgb = mix(diffuseColor.rgb * 0.65, lipCol, 0.72);`,
      );
  };
  disposables.push(overhangGeo, overhangMat);

  overhangMesh = new THREE.InstancedMesh(overhangGeo, overhangMat, MAX_OVERHANG_SEGMENTS);
  overhangMesh.frustumCulled = false;
  overhangMesh.castShadow = false;
  overhangMesh.receiveShadow = true;
  overhangMesh.count = 0;
  overhangMesh.visible = false;
  scene.add(overhangMesh);
  };

  const disposePartially = () => {
    terrainReaction.field.dispose();
    for (const d of disposables) d.dispose();
  };

  const finalize = (): EnvironmentHandle => ({
    update: (
      elapsed,
      dt,
      sunDir,
      sunColor,
      fogColor,
      skyHorizonColor,
      skyZenithColor,
      cameraPos,
    ) => {
      shared.uTime.value = elapsed;
      shared.uSunDir.value.copy(sunDir);
      shared.uSunColor.value.copy(sunColor);
      shared.uFogColor.value.copy(fogColor);
      shared.uHazeHorizon.value.copy(skyHorizonColor);
      shared.uHazeZenith.value.copy(skyZenithColor);
      shared.uCamPos.value.copy(cameraPos);
      terrainReaction.step(dt);

      const pendingOverhangs = terrainReaction.consumePendingOverhangs();
      if (pendingOverhangs.length > 0) {
        for (let oi = 0; oi < pendingOverhangs.length; oi++) {
          const ov = pendingOverhangs[oi];
          const segCount = ov.radius > 4.2 ? 10 : 8;
          let sRand = Math.abs(Math.sin(ov.seed * 91.7 + ov.x * 13.3 + ov.z * 7.1)) + 0.1;
          const nextR = () => {
            sRand = (sRand * 16807) % 2147483647;
            return (sRand - Math.floor(sRand)) || Math.random();
          };
          const ovTint =
            ov.kind === 'lightning'
              ? 0x737d87
              : ov.kind === 'abyssal'
                ? 0x5c5370
                : ov.kind === 'explosion'
                  ? 0x6b5c4d
                  : 0x7a6d5c;
          for (let s = 0; s < segCount; s++) {
            const ang = (s / segCount) * Math.PI * 2 + (nextR() - 0.5) * 0.36;
            const rimR = ov.radius * (0.89 + nextR() * 0.08);
            const rx = ov.x + Math.cos(ang) * rimR;
            const rz = ov.z + Math.sin(ang) * rimR;
            if (computeSlingshotPadMask(rx, rz) < 0.45) continue;
            const ry =
              groundHeightAt(rx, rz) + terrainReaction.evaluateHeightOffset(rx, rz) - 0.13;
            const yaw = Math.atan2(ov.x - rx, ov.z - rz);
            dummy.position.set(rx, ry, rz);
            dummy.rotation.set(0.18 + (nextR() - 0.5) * 0.14, yaw, (nextR() - 0.5) * 0.22);
            const segW = Math.max(0.65, ov.radius * 0.24 * (0.78 + nextR() * 0.42));
            const segH = 0.65 + ov.depth * 0.44;
            const segD = 0.68 + ov.rimHeight * 0.95;
            dummy.scale.set(segW, segH, segD);
            dummy.updateMatrix();
            overhangMesh.setMatrixAt(overhangCursor, dummy.matrix);
            tint.setHex(ovTint);
            overhangMesh.setColorAt(overhangCursor, tint);
            overhangCursor = (overhangCursor + 1) % MAX_OVERHANG_SEGMENTS;
            overhangCount = Math.min(MAX_OVERHANG_SEGMENTS, overhangCount + 1);
          }
        }
        overhangMesh.count = overhangCount;
        overhangMesh.visible = overhangCount > 0;
        overhangMesh.instanceMatrix.needsUpdate = true;
        if (overhangMesh.instanceColor) overhangMesh.instanceColor.needsUpdate = true;
      }

      // Center volumetric sky-dome clouds on camera horizontally for infinite sky parallax
      cloudRes.mesh.position.set(cameraPos.x, -12, cameraPos.z);
    },
    triggerTerrainReaction: (ev) => {
      terrainReaction.trigger(ev);
    },
    getTerrainReactionOffsetAt: (x, z) => terrainReaction.evaluateHeightOffset(x, z),
    sampleTerrainFloor: (x, z, out) => terrainReaction.sampleFloor(x, z, groundHeightAt, out),
    sampleTerrainFloorHeight: (x, z) => terrainReaction.sampleFloorHeightOnly(x, z, groundHeightAt),
    stampTerrainRubble: (x, z, radius, thickness) => {
      terrainReaction.stampRubble(x, z, radius, thickness);
    },
    resetTerrainReactions: () => {
      terrainReaction.reset();
      overhangCursor = 0;
      overhangCount = 0;
      overhangMesh.count = 0;
      overhangMesh.visible = false;
    },
    setCloudVisible: (visible: boolean) => {
      cloudRes.mesh.visible = visible;
    },
    setDepthPassMode: (depthOnly: boolean) => {
      for (const obj of depthPassExcluded) {
        obj.visible = !depthOnly;
      }
    },
    getTerrainOccluderMesh: () => terrainOccluderMesh,
    updateCulling: (culler: OcclusionCuller) => {
      for (let i = 0; i < terrainRes.chunks.length; i++) {
        const ch = terrainRes.chunks[i];
        ch.mesh.visible = culler.isBoxVisible(ch.minX, ch.minY, ch.minZ, ch.maxX, ch.maxY, ch.maxZ);
      }
      for (let i = 0; i < sectorPools.length; i++) {
        sectorPools[i].update(culler);
      }
    },
    dispose: () => {
      terrainReaction.field.dispose();
      for (const d of disposables) d.dispose();
    },
  });

  return {
    initTerrainSync,
    initTerrainAsync,
    initClouds,
    stepInitTreeAndRockAssetsSync,
    initTreeAndRockAssetsAsync,
    stepPlaceForest,
    stepPlaceRocks,
    stepBuildUndergrowth,
    stepBuildGrassAndFlowers,
    stepBuildCraterOverhangs,
    disposePartially,
    finalize,
  };
}

function resolveEnvMaxAnisoAndSamples(
  renderer: THREE.WebGLRenderer,
  isSoftwareGl: boolean,
  isMobileGpu: boolean,
  msaaSamples: number,
): { maxAnisotropy: number; effectiveSamples: number } {
  const maxAnisotropy = Math.min(16, renderer.capabilities.getMaxAnisotropy() || 1);
  let effectiveSamples = msaaSamples;
  if (!isSoftwareGl && isMobileGpu && effectiveSamples < 2) {
    try {
      const glCtx = renderer.getContext();
      const nativeSamples =
        glCtx && typeof glCtx.getParameter === 'function'
          ? Number(glCtx.getParameter(glCtx.SAMPLES) || 0)
          : 0;
      effectiveSamples = Math.max(effectiveSamples, nativeSamples);
    } catch {
      // ignore
    }
  }
  return { maxAnisotropy, effectiveSamples };
}

export function buildEnvironment(
  scene: THREE.Scene,
  renderer: THREE.WebGLRenderer,
  isSoftwareGl: boolean,
  isMobileGpu = false,
  msaaSamples = 0,
): EnvironmentHandle {
  const { maxAnisotropy, effectiveSamples } = resolveEnvMaxAnisoAndSamples(
    renderer,
    isSoftwareGl,
    isMobileGpu,
    msaaSamples,
  );
  const envTex = createEnvironmentTextures(renderer, isSoftwareGl);
  const stages = createEnvironmentStages(scene, maxAnisotropy, isSoftwareGl, isMobileGpu, effectiveSamples, envTex);
  stages.initTerrainSync();
  stages.initClouds();
  stages.stepInitTreeAndRockAssetsSync();
  stages.stepPlaceForest();
  stages.stepPlaceRocks();
  stages.stepBuildUndergrowth();
  stages.stepBuildGrassAndFlowers();
  stages.stepBuildCraterOverhangs();
  return stages.finalize();
}

export async function buildEnvironmentAsync(
  scene: THREE.Scene,
  renderer: THREE.WebGLRenderer,
  isSoftwareGl: boolean,
  isMobileGpu: boolean,
  msaaSamples: number,
  yieldFn: () => Promise<void>,
  shouldAbort?: () => boolean,
): Promise<EnvironmentHandle | null> {
  const { maxAnisotropy, effectiveSamples } = resolveEnvMaxAnisoAndSamples(
    renderer,
    isSoftwareGl,
    isMobileGpu,
    msaaSamples,
  );
  const envTex = await createEnvironmentTexturesAsync(renderer, isSoftwareGl, yieldFn);
  if (shouldAbort?.()) {
    envTex.dispose();
    return null;
  }
  await yieldFn();
  if (shouldAbort?.()) {
    envTex.dispose();
    return null;
  }

  const stages = createEnvironmentStages(scene, maxAnisotropy, isSoftwareGl, isMobileGpu, effectiveSamples, envTex);
  await stages.initTerrainAsync(yieldFn);
  if (shouldAbort?.()) {
    stages.disposePartially();
    return null;
  }
  await yieldFn();
  if (shouldAbort?.()) {
    stages.disposePartially();
    return null;
  }

  stages.initClouds();
  if (shouldAbort?.()) {
    stages.disposePartially();
    return null;
  }
  await yieldFn();
  if (shouldAbort?.()) {
    stages.disposePartially();
    return null;
  }

  await stages.initTreeAndRockAssetsAsync(yieldFn);
  if (shouldAbort?.()) {
    stages.disposePartially();
    return null;
  }
  await yieldFn();
  if (shouldAbort?.()) {
    stages.disposePartially();
    return null;
  }

  const syncSteps = [
    stages.stepPlaceForest,
    stages.stepPlaceRocks,
    stages.stepBuildUndergrowth,
    stages.stepBuildGrassAndFlowers,
    stages.stepBuildCraterOverhangs,
  ];
  for (let i = 0; i < syncSteps.length; i++) {
    syncSteps[i]();
    if (shouldAbort?.()) {
      stages.disposePartially();
      return null;
    }
    if (i < syncSteps.length - 1) {
      await yieldFn();
      if (shouldAbort?.()) {
        stages.disposePartially();
        return null;
      }
    }
  }

  return stages.finalize();
}
