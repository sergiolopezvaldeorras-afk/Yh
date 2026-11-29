import * as THREE from 'three';
import { isPointInSceneEnvelope } from '../cameraEnvelope';
import { fbm2D, forestDensityAt, groundHeightAt, groundNormalAt, pathSdfAt } from '../terrainMath';
import { SeededRNG } from './rng';

export type TreeSpecies = 'oak' | 'pine' | 'sakura';

export interface TreePlacement {
  species: TreeSpecies;
  variant: 0 | 1;
  x: number;
  y: number;
  z: number;
  scale: number;
  scaleY: number;
  yaw: number;
  leanX: number;
  leanZ: number;
  trunkBaseRadius: number;
  crownRadius: number;
  height: number;
  inShadowFrustum: boolean;
}

export interface RockPlacement {
  variant: 0 | 1;
  x: number;
  y: number;
  z: number;
  scaleX: number;
  scaleY: number;
  scaleZ: number;
  rotX: number;
  rotY: number;
  rotZ: number;
  boundRadius: number;
  inShadowFrustum: boolean;
  companionOfTree: boolean;
}

export interface ValleyDistribution {
  trees: TreePlacement[];
  rocks: RockPlacement[];
}

const SPECIES_METRICS: Record<
  TreeSpecies,
  { trunkBaseRadius: number; crownRadius: number; height: number; extraSink: number }
> = {
  oak: { trunkBaseRadius: 0.78, crownRadius: 5.8, height: 11.2, extraSink: 0.08 },
  pine: { trunkBaseRadius: 0.56, crownRadius: 2.8, height: 14.3, extraSink: 0.08 },
  sakura: { trunkBaseRadius: 0.62, crownRadius: 4.15, height: 8.8, extraSink: 0.08 },
};

/**
 * Computes a slope-compensated terrain elevation so flat-capped tree root collars
 * and boulder bases embed cleanly on hillsides without downhill floating gaps.
 */
export function computeSlopeGroundedY(
  x: number,
  z: number,
  footprintRadius: number,
  extraSink = 0.08,
): number {
  const h = groundHeightAt(x, z);
  const n = groundNormalAt(x, z, 0.65);
  const ny = Math.max(0.42, Math.min(1, n.y));
  const sinTheta = Math.sqrt(Math.max(0, 1 - ny * ny));
  const slopeDrop = footprintRadius * (sinTheta / ny);
  return h - slopeDrop - extraSink;
}

/**
 * Returns true if `(x, z)` is clear of the playable arena, slingshot behind-camera
 * corridor, title-screen camera clear radius, and dirt road (when requested).
 */
export function isPlacementClearOfGameplay(
  x: number,
  z: number,
  speciesOrRock: TreeSpecies | 'rock',
): boolean {
  // Playable valley & fortress/slingshot lane
  if (speciesOrRock === 'rock') {
    if (Math.abs(x) < 26.5 && Math.abs(z) < 12.2) return false;
    if (pathSdfAt(x, z) < 0.9) return false;
  } else {
    // Broad-crown Oaks & Sakuras need slightly wider lateral clearance so sweeping boughs
    // frame the arena rather than intruding into projectile trajectories
    const zClear = speciesOrRock === 'pine' ? 13.8 : 15.2;
    if (Math.abs(x) < 27.5 && Math.abs(z) < zClear) return false;
  }

  // Keep camera corridor behind slingshot completely open
  if (x < -12 && x > -38 && z > 1.5 && z < 26) return false;

  // Keep immediate title-camera framing clear around [-21.4, 3.65, -4.4]
  if (Math.hypot(x + 21.4, z + 4.4) < 11.5) return false;

  return true;
}

/**
 * Computes the complete curated + ecological alpine valley distribution for the
 * 3 Arbol.git tree species (Oak, Pine, Sakura) and the Mossy Fractured Granite Boulder.
 */
export function computeValleyDistribution(seed = 88421): ValleyDistribution {
  const rng = new SeededRNG(seed);
  const trees: TreePlacement[] = [];
  const rocks: RockPlacement[] = [];

  const minPairwiseSpacing = (a: TreeSpecies, aScale: number, b: TreeSpecies, bScale: number): number => {
    const rA = SPECIES_METRICS[a].crownRadius * aScale;
    const rB = SPECIES_METRICS[b].crownRadius * bScale;
    // Allow natural canopy edge kissing (~0.72x combined crown radii) while never colliding trunks
    return Math.max(5.5, (rA + rB) * 0.72);
  };

  const canPlaceTree = (
    species: TreeSpecies,
    x: number,
    z: number,
    scale: number,
    minNormalY: number,
    maxHeight: number,
  ): boolean => {
    if (!isPlacementClearOfGameplay(x, z, species)) return false;
    const metrics = SPECIES_METRICS[species];
    if (!isPointInSceneEnvelope(x, z, metrics.crownRadius * scale * 0.72, true, metrics.height * scale)) {
      return false;
    }
    const h = groundHeightAt(x, z);
    if (h > maxHeight) return false;
    const n = groundNormalAt(x, z, 0.7);
    if (n.y < minNormalY) return false;

    for (const prev of trees) {
      const minDist = minPairwiseSpacing(species, scale, prev.species, prev.scale);
      if (Math.hypot(prev.x - x, prev.z - z) < minDist) return false;
    }
    return true;
  };

  const pushTree = (
    species: TreeSpecies,
    variant: 0 | 1,
    x: number,
    z: number,
    scale: number,
    yawOverride?: number,
  ): TreePlacement | null => {
    const metrics = SPECIES_METRICS[species];
    const scaleY = scale * rng.range(0.95, 1.07);
    const y = computeSlopeGroundedY(x, z, metrics.trunkBaseRadius * scale, metrics.extraSink);
    const placement: TreePlacement = {
      species,
      variant,
      x,
      y,
      z,
      scale,
      scaleY,
      yaw: yawOverride ?? rng.range(0, Math.PI * 2),
      leanX: rng.range(-0.045, 0.045),
      leanZ: rng.range(-0.045, 0.045),
      trunkBaseRadius: metrics.trunkBaseRadius * scale,
      crownRadius: metrics.crownRadius * scale,
      height: metrics.height * scaleY,
      inShadowFrustum: x >= -26 && x <= 34 && Math.abs(z) <= 21,
    };
    trees.push(placement);
    return placement;
  };

  // --------------------------------------------------------------------------
  // 1. CURATED SCENIC NIWAKI SAKURAS (6 iconic specimens framing the valley)
  // --------------------------------------------------------------------------
  const sakuraSpecs: Array<[number, number, 0 | 1, number, number]> = [
    [-13.5, -17.6, 0, 1.02, 0.45], // North-left foothill beside meadow (visible in left vista)
    [9.8, -18.2, 1, 1.06, 2.2],    // Behind-left of fortress (dramatic pink blossom backdrop)
    [32.0, -11.5, 0, 1.0, 3.8],    // East-north sunlit shoulder behind fortress
    [18.8, 17.8, 1, 0.98, 5.1],    // South-right meadow shoulder
    [-4.5, 18.8, 0, 0.96, 1.2],    // South-center gentle bank
    [-22.5, -19.8, 1, 1.04, 0.9],  // West-north visible shoulder
  ];

  for (const [sx, sz, variant, baseScale, yaw] of sakuraSpecs) {
    if (canPlaceTree('sakura', sx, sz, baseScale, 0.72, 14.0)) {
      pushTree('sakura', variant, sx, sz, baseScale, yaw);
    }
  }

  // --------------------------------------------------------------------------
  // 2. CURATED & FOOTHILL ANCIENT OAKS (spread across gentle foothills)
  // --------------------------------------------------------------------------
  const curatedOaks: Array<[number, number, 0 | 1, number]> = [
    [-25.5, -19.2, 0, 1.04],
    [-2.5, -20.8, 1, 1.08],
    [22.5, -19.8, 0, 1.06],
    [36.5, 4.2, 1, 1.05],
    [31.5, 16.5, 0, 1.0],
    [7.5, 20.5, 1, 1.02],
    [-16.5, 21.5, 0, 0.98],
    [-38.5, -6.5, 1, 1.04],
    [-34.0, -28.0, 0, 1.1],
    [14.5, -31.5, 1, 1.12],
    [45.5, -18.5, 0, 1.08],
    [47.0, 13.5, 1, 1.06],
  ];

  const oakPlacements: TreePlacement[] = [];
  for (const [ox, oz, variant, sc] of curatedOaks) {
    const scale = sc * rng.range(0.94, 1.08);
    if (canPlaceTree('oak', ox, oz, scale, 0.72, 15.0)) {
      const placed = pushTree('oak', variant, ox, oz, scale);
      if (placed) oakPlacements.push(placed);
    }
  }

  for (let attempt = 0; attempt < 380 && oakPlacements.length < 15; attempt++) {
    // Sample forward/flank visible sector [-1.95 rad .. +0.62 rad] around (+X, -Z) valley vista
    const ang = rng.range(-1.95, 0.62);
    const rad = rng.range(24, 54);
    const ox = Math.cos(ang) * rad * 1.18;
    const oz = Math.sin(ang) * rad * 0.9;
    const density = forestDensityAt(ox, oz);
    if (density < 0.25) continue;
    const scale = rng.range(0.88, 1.12);
    if (canPlaceTree('oak', ox, oz, scale, 0.75, 13.5)) {
      const placed = pushTree('oak', (oakPlacements.length % 2) as 0 | 1, ox, oz, scale);
      if (placed) oakPlacements.push(placed);
    }
  }

  // --------------------------------------------------------------------------
  // 3. MOUNTAIN PINES (tall vertical framing on mid-to-upper slopes & ridges)
  // --------------------------------------------------------------------------
  const curatedPines: Array<[number, number, 0 | 1, number]> = [
    [-19.5, -24.5, 0, 1.06],
    [-9.5, -26.5, 1, 1.1],
    [4.0, -27.0, 0, 1.08],
    [17.5, -26.5, 1, 1.12],
    [29.5, -24.5, 0, 1.05],
    [39.5, -16.5, 1, 1.12],
    [42.5, -4.5, 0, 1.08],
    [40.5, 10.5, 1, 1.04],
    [26.5, 22.5, 0, 1.02],
    [-1.5, 27.0, 1, 1.06],
    [-25.0, 27.5, 0, 1.02],
    [-39.5, -19.5, 1, 1.1],
    // Upper alpine ridgeline tier framing the mountain horizon
    [-24.0, -35.5, 0, 1.18],
    [-8.0, -37.5, 1, 1.2],
    [9.5, -38.0, 0, 1.22],
    [26.5, -36.5, 1, 1.18],
    [41.5, -31.5, 0, 1.2],
    [54.0, -14.0, 1, 1.16],
    [56.0, 2.0, 0, 1.18],
    [52.0, 20.0, 1, 1.14],
    [34.0, 32.0, 0, 1.15],
  ];

  const pinePlacements: TreePlacement[] = [];
  for (const [px, pz, variant, sc] of curatedPines) {
    const scale = sc * rng.range(0.94, 1.1);
    if (canPlaceTree('pine', px, pz, scale, 0.62, 32.0)) {
      const placed = pushTree('pine', variant, px, pz, scale);
      if (placed) pinePlacements.push(placed);
    }
  }

  for (let attempt = 0; attempt < 900 && pinePlacements.length < 38; attempt++) {
    const ang = rng.range(-1.95, 0.65);
    const rad = rng.range(26, 78);
    const px = Math.cos(ang) * rad * 1.22;
    const pz = Math.sin(ang) * rad * 0.94;
    const density = forestDensityAt(px, pz);
    if (density < 0.22 || rng.next() > density + 0.24) continue;
    const scale = rng.range(0.88, 1.24);
    if (canPlaceTree('pine', px, pz, scale, 0.64, 30.0)) {
      const placed = pushTree('pine', (pinePlacements.length % 2) as 0 | 1, px, pz, scale);
      if (placed) pinePlacements.push(placed);
    }
  }

  // --------------------------------------------------------------------------
  // 4. MOSSY FRACTURED GRANITE BOULDERS (curated + tree-companion + outcrops)
  // --------------------------------------------------------------------------
  const canPlaceRock = (x: number, z: number, radius: number, minDistToOtherRock = 2.6): boolean => {
    if (!isPlacementClearOfGameplay(x, z, 'rock')) return false;
    if (!isPointInSceneEnvelope(x, z, radius, true, 3.0)) return false;
    const n = groundNormalAt(x, z, 0.6);
    if (n.y < 0.6) return false;
    for (const prev of rocks) {
      if (Math.hypot(prev.x - x, prev.z - z) < Math.max(minDistToOtherRock, prev.boundRadius + radius)) {
        return false;
      }
    }
    return true;
  };

  const pushRock = (
    variant: 0 | 1,
    x: number,
    z: number,
    baseScale: number,
    companionOfTree: boolean,
    yawOverride?: number,
  ) => {
    const scaleX = baseScale * rng.range(0.95, 1.26);
    const scaleY = baseScale * rng.range(0.76, 1.05);
    const scaleZ = baseScale * rng.range(0.92, 1.22);
    const footR = Math.max(scaleX, scaleZ) * 0.98;
    const y = computeSlopeGroundedY(x, z, footR, 0.05 * scaleY);

    // Subtle terrain-normal tilt so boulders seat naturally into valley slopes
    const n = groundNormalAt(x, z, 0.7);
    const rotX = THREE.MathUtils.clamp(n.z * 0.32 + rng.range(-0.08, 0.08), -0.35, 0.35);
    const rotZ = THREE.MathUtils.clamp(-n.x * 0.32 + rng.range(-0.08, 0.08), -0.35, 0.35);

    rocks.push({
      variant,
      x,
      y,
      z,
      scaleX,
      scaleY,
      scaleZ,
      rotX,
      rotY: yawOverride ?? rng.range(0, Math.PI * 2),
      rotZ,
      boundRadius: Math.max(scaleX, scaleZ) * 1.2,
      inShadowFrustum: x >= -26 && x <= 34 && Math.abs(z) <= 21,
      companionOfTree,
    });
  };

  // A. Companion boulders tucked beside Oak & Pine bases (mirrors Arbol.git's boulder-beside-root composition)
  const companionCandidates = [...oakPlacements.slice(0, 7), ...pinePlacements.slice(0, 5)];
  for (let i = 0; i < companionCandidates.length; i++) {
    const tr = companionCandidates[i];
    const ang = tr.yaw + (i % 2 === 0 ? 1.05 : -1.15);
    const dist = tr.trunkBaseRadius + 1.95 + rng.range(0.15, 0.65);
    const rx = tr.x + Math.cos(ang) * dist;
    const rz = tr.z + Math.sin(ang) * dist;
    const sc = rng.range(0.88, 1.28);
    if (canPlaceRock(rx, rz, sc * 1.1, 2.4)) {
      // Face boulder's moss-free undercut / bevel side cleanly relative to tree
      const faceYaw = Math.atan2(tr.x - rx, tr.z - rz) + rng.range(-0.4, 0.4);
      pushRock((i % 2) as 0 | 1, rx, rz, sc, true, faceYaw);
    }
  }

  // B. Curated foreground/midground alpine granite boulder anchors
  const curatedRocks: Array<[number, number, number]> = [
    [-16.2, -13.4, 1.25],
    [-4.2, -14.8, 1.42],
    [9.4, -13.6, 1.18],
    [22.4, -13.0, 1.38],
    [28.5, -8.2, 1.32],
    [-25.4, 13.4, 1.28],
    [-8.8, 14.2, 1.22],
    [11.2, 14.5, 1.42],
    [25.2, 13.4, 1.32],
    [32.2, 6.4, 1.48],
    [-29.2, -8.2, 1.38],
    [16.2, -21.5, 1.65],
    [-15.2, -21.0, 1.6],
    [32.5, -20.5, 1.75],
  ];

  for (let i = 0; i < curatedRocks.length; i++) {
    const [rx, rz, sc] = curatedRocks[i];
    if (!canPlaceRock(rx, rz, sc * 1.1, 2.8)) continue;
    let tooCloseToTree = false;
    for (const tr of trees) {
      if (Math.hypot(tr.x - rx, tr.z - rz) < tr.trunkBaseRadius + sc * 1.25 + 0.5) {
        tooCloseToTree = true;
        break;
      }
    }
    if (!tooCloseToTree) {
      pushRock((i % 2) as 0 | 1, rx, rz, sc, false);
    }
  }

  // C. Additional hillside geological outcrops scattered across visible slopes
  for (let attempt = 0; attempt < 220 && rocks.length < 40; attempt++) {
    const ang = -1.95 + (attempt / 220) * 2.55 + rng.range(-0.14, 0.14);
    const rad = rng.range(24, 62);
    const rx = Math.cos(ang) * rad * 1.2;
    const rz = Math.sin(ang) * rad * 0.85;
    const sc = rng.range(0.95, 1.85);
    const grove = fbm2D(rx * 0.05, rz * 0.05, 521, 2);
    if (grove < 0.32) continue;
    if (!canPlaceRock(rx, rz, sc * 1.15, 3.2)) continue;
    let collidesTree = false;
    for (const tr of trees) {
      if (Math.hypot(tr.x - rx, tr.z - rz) < tr.trunkBaseRadius + sc * 1.3 + 0.6) {
        collidesTree = true;
        break;
      }
    }
    if (!collidesTree) {
      pushRock((rocks.length % 2) as 0 | 1, rx, rz, sc, false);
    }
  }

  return { trees, rocks };
}
