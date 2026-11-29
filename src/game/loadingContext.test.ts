import assert from 'node:assert/strict';
import test from 'node:test';
import {
  clampLoadProgress,
  getContextualLoadingInfo,
  stepDisplayProgress,
} from './loadingContext';
import { LEVEL_COUNT } from './levelMetadata';

test('getContextualLoadingInfo resolves valid chapter themes, heroes, and clamped indices for all levels', () => {
  for (let i = 0; i < LEVEL_COUNT; i++) {
    const info = getContextualLoadingInfo(i);
    assert.equal(info.level.id, i + 1);
    assert.ok(info.theme.backdropSrc.startsWith('/src/assets/images/biome_'));
    assert.ok(info.leadHero.name.length > 0);
    assert.ok(info.leadHero.tip.length > 0);
    assert.equal(info.stageNum, String(i + 1).padStart(2, '0'));
  }

  const underflow = getContextualLoadingInfo(-5);
  assert.equal(underflow.level.id, 1);

  const overflow = getContextualLoadingInfo(999);
  assert.equal(overflow.level.id, LEVEL_COUNT);
});

test('clampLoadProgress handles non-finite values and bounds strictly to 0..100', () => {
  assert.equal(clampLoadProgress(-12), 0);
  assert.equal(clampLoadProgress(42.6), 43);
  assert.equal(clampLoadProgress(145), 100);
  assert.equal(clampLoadProgress(Number.NaN), 0);
});

test('stepDisplayProgress advances monotonically toward target without overshooting', () => {
  let cur = 0;
  for (let i = 0; i < 60; i++) {
    const next = stepDisplayProgress(cur, 72, 16);
    assert.ok(next >= cur && next <= 72);
    cur = next;
  }
  assert.ok(cur > 68);

  const settled = stepDisplayProgress(99.8, 100, 16);
  assert.equal(settled, 100);
});
