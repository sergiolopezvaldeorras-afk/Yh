import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { groundHeightAt, groundNormalAt, pathSdfAt } from '../terrainMath';
import { computeValleyDistribution } from './distribution';
import {
  createLeafClusterGeometry,
  generateTreeBlueprint,
  safeMerge,
} from './oak';
import {
  createPineNeedleClusterGeometry,
  generatePineBlueprint,
} from './pine';
import {
  createHeroBlossom3DGeometry,
  createSakuraBudGeometry,
  createSakuraUmbel3DGeometry,
  createSinglePetalGeometry,
  generateSakuraBlueprint,
} from './sakura';
import { generateForestRockGeometry } from './rock';

function assertFiniteGeometry(geo: THREE.BufferGeometry, label: string, minGroundY?: number) {
  const pos = geo.getAttribute('position');
  const norm = geo.getAttribute('normal');
  assert.ok(pos && pos.count > 0, `${label} must have non-empty positions`);
  assert.ok(norm && norm.count === pos.count, `${label} must have matching normals`);
  let minY = Infinity;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    assert.ok(Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z), `${label} has NaN/Inf position`);
    const nx = norm.getX(i);
    const ny = norm.getY(i);
    const nz = norm.getZ(i);
    assert.ok(Number.isFinite(nx) && Number.isFinite(ny) && Number.isFinite(nz), `${label} has NaN/Inf normal`);
    if (y < minY) minY = y;
  }
  if (minGroundY !== undefined) {
    assert.ok(minY >= minGroundY, `${label} minY (${minY.toFixed(3)}) should stay >= ${minGroundY}`);
  }
}

test('Oak, Pine, Sakura, and Granite Rock procedural builders produce valid grounded geometries and botanical attributes', () => {
  const oak = generateTreeBlueprint(1337);
  assertFiniteGeometry(oak.trunkGeometry, 'oak.trunkGeometry', -0.05);
  assertFiniteGeometry(oak.boughsGeometry, 'oak.boughsGeometry');
  assertFiniteGeometry(oak.twigsGeometry, 'oak.twigsGeometry');
  assertFiniteGeometry(oak.mossGeometry, 'oak.mossGeometry');
  assertFiniteGeometry(oak.fungiGeometry, 'oak.fungiGeometry');
  assert.ok(oak.trunkGeometry.getAttribute('aMoss'), 'Oak trunk must carry aMoss attribute');
  assert.ok(oak.foliageInstances.length > 500, 'Oak must generate dense foliage clusters');
  const oakWood = safeMerge([oak.trunkGeometry, oak.boughsGeometry]);
  assertFiniteGeometry(oakWood, 'oak.mergedWood', -0.05);
  oakWood.dispose();
  oak.twigsGeometry.dispose();
  oak.mossGeometry.dispose();
  oak.fungiGeometry.dispose();

  const pine = generatePineBlueprint(4827);
  assertFiniteGeometry(pine.trunkGeometry, 'pine.trunkGeometry', -0.05);
  assertFiniteGeometry(pine.boughsGeometry, 'pine.boughsGeometry');
  assertFiniteGeometry(pine.twigsGeometry, 'pine.twigsGeometry');
  assertFiniteGeometry(pine.conesGeometry, 'pine.conesGeometry');
  assertFiniteGeometry(pine.mossGeometry, 'pine.mossGeometry');
  assert.ok(pine.trunkGeometry.getAttribute('aMoss'), 'Pine trunk must carry aMoss attribute');
  assert.ok(pine.needleInstances.length > 500, 'Pine must generate dense needle clusters');
  const pineWood = safeMerge([pine.trunkGeometry, pine.boughsGeometry]);
  assertFiniteGeometry(pineWood, 'pine.mergedWood', -0.05);
  pineWood.dispose();
  pine.twigsGeometry.dispose();
  pine.conesGeometry.dispose();
  pine.mossGeometry.dispose();

  const sakura = generateSakuraBlueprint(6029);
  assertFiniteGeometry(sakura.trunkGeometry, 'sakura.trunkGeometry', -0.05);
  assertFiniteGeometry(sakura.boughsGeometry, 'sakura.boughsGeometry');
  assertFiniteGeometry(sakura.twigsGeometry, 'sakura.twigsGeometry');
  assertFiniteGeometry(sakura.peelingBarkGeometry, 'sakura.peelingBarkGeometry');
  assertFiniteGeometry(sakura.mossGeometry, 'sakura.mossGeometry');
  assert.ok(sakura.trunkGeometry.getAttribute('aMoss'), 'Sakura trunk must carry aMoss attribute');
  assert.ok(sakura.blossomInstances.length > 400, 'Sakura must generate 3D umbel clusters');
  assert.ok(sakura.heroBlossomInstances.length > 200, 'Sakura must generate showcase 3D corollas');
  assert.ok(sakura.budInstances.length > 100, 'Sakura must generate floral buds');
  assert.ok(sakura.driftingPetals.length >= 100, 'Sakura must generate drifting petals');
  const sakuraWood = safeMerge([sakura.trunkGeometry, sakura.boughsGeometry]);
  assertFiniteGeometry(sakuraWood, 'sakura.mergedWood', -0.05);
  sakuraWood.dispose();
  sakura.twigsGeometry.dispose();
  sakura.peelingBarkGeometry.dispose();
  sakura.mossGeometry.dispose();

  const leafGeo = createLeafClusterGeometry();
  const needleGeo = createPineNeedleClusterGeometry();
  const umbelGeo = createSakuraUmbel3DGeometry();
  const heroGeo = createHeroBlossom3DGeometry();
  const budGeo = createSakuraBudGeometry();
  const petalGeo = createSinglePetalGeometry();
  assertFiniteGeometry(leafGeo, 'leafGeo');
  assertFiniteGeometry(needleGeo, 'needleGeo');
  assertFiniteGeometry(umbelGeo, 'umbelGeo');
  assertFiniteGeometry(heroGeo, 'heroGeo');
  assertFiniteGeometry(budGeo, 'budGeo');
  assertFiniteGeometry(petalGeo, 'petalGeo');
  assert.ok(umbelGeo.getAttribute('aPetalPart'), '3D Sakura umbel must carry aPetalPart attribute');
  assert.ok(heroGeo.getAttribute('aPetalPart'), '3D Sakura hero corolla must carry aPetalPart attribute');
  leafGeo.dispose();
  needleGeo.dispose();
  umbelGeo.dispose();
  heroGeo.dispose();
  budGeo.dispose();
  petalGeo.dispose();

  const rockGeo = generateForestRockGeometry(707);
  assertFiniteGeometry(rockGeo, 'rockGeo', -0.05);
  assert.ok(rockGeo.getAttribute('aRockData'), 'Granite boulder must carry aRockData attribute');
  rockGeo.dispose();
});

test('computeValleyDistribution places all 3 tree species and rocks cleanly across the alpine valley', () => {
  const dist = computeValleyDistribution(88421);

  const oaks = dist.trees.filter((t) => t.species === 'oak');
  const pines = dist.trees.filter((t) => t.species === 'pine');
  const sakuras = dist.trees.filter((t) => t.species === 'sakura');

  assert.ok(oaks.length >= 10, `Expected >= 10 Ancient Oaks, got ${oaks.length}`);
  assert.ok(pines.length >= 25, `Expected >= 25 Mountain Pines, got ${pines.length}`);
  assert.ok(sakuras.length >= 5, `Expected >= 5 Niwaki Sakuras, got ${sakuras.length}`);
  assert.ok(dist.rocks.length >= 25, `Expected >= 25 Granite Boulders, got ${dist.rocks.length}`);

  for (const t of dist.trees) {
    const zClear = t.species === 'pine' ? 13.8 : 15.2;
    assert.ok(
      !(Math.abs(t.x) < 27.5 && Math.abs(t.z) < zClear),
      `Tree (${t.species}) intrudes playable arena at (${t.x.toFixed(1)}, ${t.z.toFixed(1)})`,
    );
    assert.ok(
      !(t.x < -12 && t.x > -38 && t.z > 1.5 && t.z < 26),
      `Tree (${t.species}) blocks slingshot camera corridor at (${t.x.toFixed(1)}, ${t.z.toFixed(1)})`,
    );
    assert.ok(
      Math.hypot(t.x + 21.4, t.z + 4.4) >= 11.5,
      `Tree (${t.species}) too close to title camera at (${t.x.toFixed(1)}, ${t.z.toFixed(1)})`,
    );
    const groundY = groundHeightAt(t.x, t.z);
    assert.ok(t.y <= groundY, `Tree base (${t.y.toFixed(2)}) floats above terrain (${groundY.toFixed(2)})`);
    const n = groundNormalAt(t.x, t.z, 0.7);
    assert.ok(n.y >= 0.62, `Tree placed on cliff too steep (ny=${n.y.toFixed(2)})`);
  }

  for (let i = 0; i < dist.trees.length; i++) {
    for (let j = i + 1; j < dist.trees.length; j++) {
      const a = dist.trees[i];
      const b = dist.trees[j];
      const d = Math.hypot(a.x - b.x, a.z - b.z);
      assert.ok(
        d >= a.trunkBaseRadius + b.trunkBaseRadius + 1.0,
        `Trees ${i} (${a.species}) and ${j} (${b.species}) overlap: dist=${d.toFixed(2)}`,
      );
    }
  }

  for (const r of dist.rocks) {
    assert.ok(
      !(Math.abs(r.x) < 26.5 && Math.abs(r.z) < 12.2),
      `Boulder intrudes playable arena at (${r.x.toFixed(1)}, ${r.z.toFixed(1)})`,
    );
    assert.ok(pathSdfAt(r.x, r.z) >= 0.9, `Boulder blocks dirt road at (${r.x.toFixed(1)}, ${r.z.toFixed(1)})`);
    const groundY = groundHeightAt(r.x, r.z);
    assert.ok(r.y <= groundY, `Boulder (${r.y.toFixed(2)}) floats above terrain (${groundY.toFixed(2)})`);
  }

  const shadowTrees = dist.trees.filter((t) => t.inShadowFrustum);
  const outerTrees = dist.trees.filter((t) => !t.inShadowFrustum);
  assert.ok(shadowTrees.length >= 10 && shadowTrees.length < dist.trees.length, 'Shadow frustum must selectively bound valley casters');
  assert.ok(outerTrees.length >= 15, 'Perimeter trees must route to culled outer pool');
  for (const t of shadowTrees) {
    assert.ok(t.x >= -26 && t.x <= 34 && Math.abs(t.z) <= 21, `Shadow tree out of tight frustum: (${t.x}, ${t.z})`);
  }
});
