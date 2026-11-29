import * as THREE from 'three';
import { SeededRNG, tileableFbm2D, tileableRidged2D } from './rng';
import { buildNormalMapFromHeight, configureTexture, dilateAlphaBorders } from './oakTextures';

export interface PineTextureSuite {
  pineBarkAlbedo: THREE.DataTexture;
  pineBarkNormal: THREE.DataTexture;
  pineBarkRoughness: THREE.DataTexture;
  pineBarkAo: THREE.DataTexture;
  pineNeedleAlbedo: THREE.CanvasTexture;
  pineNeedleNormal: THREE.DataTexture;
  pineNeedleTranslucency: THREE.DataTexture;
  dispose: () => void;
}

/**
 * Tileable 2D cellular distance returning plate-edge distance (F2 - F1) and cell ID
 * for jagged, elongated old-growth pine bark plates.
 */
function tileableBarkPlates2D(
  u: number,
  v: number,
  cols: number,
  rows: number,
  seed: number,
): { edge: number; cellId: number } {
  const gx = u * cols;
  const gy = v * rows;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const fx = gx - ix;
  const fy = gy - iy;

  let min1 = 10.0;
  let min2 = 10.0;
  let bestId = 0;

  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const cx = ((ix + dx) % cols + cols) % cols;
      const cy = ((iy + dy) % rows + rows) % rows;
      let h = Math.imul(cx, 374761393) ^ Math.imul(cy, 668265263) ^ Math.imul(seed, 1274126177);
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      const jx = ((h & 255) / 255) * 0.76 + 0.12;
      const jy = (((h >>> 8) & 255) / 255) * 0.76 + 0.12;
      const px = dx + jx - fx;
      const py = dy + jy - fy;
      const d = Math.sqrt(px * px + py * py);
      if (d < min1) {
        min2 = min1;
        min1 = d;
        bestId = ((h >>> 16) & 255) / 255;
      } else if (d < min2) {
        min2 = d;
      }
    }
  }
  return { edge: min2 - min1, cellId: bestId };
}

function buildPineBarkTextures(maxAnisotropy: number, size: number) {
  const height = new Float32Array(size * size);
  const albedoData = new Uint8Array(size * size * 4);
  const roughData = new Uint8Array(size * size * 4);
  const aoData = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;

      const warpU =
        u +
        (tileableFbm2D(u, v, 3, 3, 3, 71) - 0.5) * 0.135 +
        (tileableFbm2D(u, v, 12, 8, 2, 193) - 0.5) * 0.036;
      const warpV =
        v +
        (tileableFbm2D(u, v, 5, 4, 3, 139) - 0.5) * 0.075;

      const primary = tileableBarkPlates2D(warpU, warpV, 14, 4, 317);
      const secondary = tileableBarkPlates2D(warpU + 0.31, warpV + 0.47, 26, 9, 577);
      const plateStep = THREE.MathUtils.smoothstep(primary.edge, 0.012, 0.145);
      const scaleStep = THREE.MathUtils.smoothstep(secondary.edge, 0.02, 0.175);

      const verticalFurrow = tileableRidged2D(warpU, warpV, 20, 5, 4, 433);
      const strata = tileableRidged2D(warpU, warpV, 14, 30, 3, 709);
      const grain = tileableFbm2D(u, v, 56, 26, 3, 829);
      const microPits = tileableRidged2D(u, v, 44, 58, 2, 503);
      const lichen = tileableFbm2D(u, v, 16, 16, 4, 941);

      const plateBase = (plateStep * 0.62 + scaleStep * 0.38) * (0.58 + verticalFurrow * 0.42);
      const plateVar = 0.72 + primary.cellId * 0.42;
      const h = THREE.MathUtils.clamp(
        plateBase * plateVar * (0.7 + strata * 0.3) + grain * 0.18 - (1.0 - plateStep) * 0.22 - (1 - microPits) * 0.06,
        0,
        1,
      );
      height[y * size + x] = h;

      const fissureR = 16;
      const fissureG = 12;
      const fissureB = 9;
      const midR = 68;
      const midG = 46;
      const midB = 34;
      const ridgeR = 122;
      const ridgeG = 94;
      const ridgeB = 74;

      let r: number;
      let g: number;
      let b: number;
      if (h < 0.44) {
        const t = h / 0.44;
        r = THREE.MathUtils.lerp(fissureR, midR, t);
        g = THREE.MathUtils.lerp(fissureG, midG, t);
        b = THREE.MathUtils.lerp(fissureB, midB, t);
      } else {
        const t = (h - 0.44) / 0.56;
        r = THREE.MathUtils.lerp(midR, ridgeR, t);
        g = THREE.MathUtils.lerp(midG, ridgeG, t);
        b = THREE.MathUtils.lerp(midB, ridgeB, t);
      }

      const flakePatch = tileableFbm2D(u, v, 6, 12, 3, 619);
      if (h > 0.45 && flakePatch < 0.46) {
        const russetAmt = THREE.MathUtils.smoothstep(0.46 - flakePatch, 0.0, 0.24) * 0.54;
        r = THREE.MathUtils.lerp(r, 108, russetAmt);
        g = THREE.MathUtils.lerp(g, 58, russetAmt);
        b = THREE.MathUtils.lerp(b, 34, russetAmt);
      }

      if (h > 0.68) {
        const edgeWeath = THREE.MathUtils.smoothstep(h, 0.68, 0.94) * 0.42;
        r = THREE.MathUtils.lerp(r, 128, edgeWeath);
        g = THREE.MathUtils.lerp(g, 118, edgeWeath);
        b = THREE.MathUtils.lerp(b, 106, edgeWeath);
      }

      if (h > 0.52 && lichen > 0.65) {
        const lAmt = THREE.MathUtils.smoothstep(lichen, 0.65, 0.82) * 0.44;
        r = THREE.MathUtils.lerp(r, 114, lAmt);
        g = THREE.MathUtils.lerp(g, 124, lAmt);
        b = THREE.MathUtils.lerp(b, 98, lAmt);
      }

      const micro = 0.78 + grain * 0.42;
      const idx = (y * size + x) * 4;
      albedoData[idx] = THREE.MathUtils.clamp(Math.round(r * micro), 0, 255);
      albedoData[idx + 1] = THREE.MathUtils.clamp(Math.round(g * micro), 0, 255);
      albedoData[idx + 2] = THREE.MathUtils.clamp(Math.round(b * micro), 0, 255);
      albedoData[idx + 3] = 255;

      const rVal = Math.round(THREE.MathUtils.lerp(0.98, 0.7, h) * 255);
      roughData[idx] = rVal;
      roughData[idx + 1] = rVal;
      roughData[idx + 2] = rVal;
      roughData[idx + 3] = 255;

      const aoVal = Math.round(THREE.MathUtils.lerp(0.14, 1.0, Math.pow(h, 0.76)) * 255);
      aoData[idx] = aoVal;
      aoData[idx + 1] = aoVal;
      aoData[idx + 2] = aoVal;
      aoData[idx + 3] = 255;
    }
  }

  const normalData = buildNormalMapFromHeight(height, size, 8.8, true);
  return {
    pineBarkAlbedo: configureTexture(new THREE.DataTexture(albedoData, size, size), maxAnisotropy, true, true),
    pineBarkNormal: configureTexture(new THREE.DataTexture(normalData, size, size), maxAnisotropy, false, true),
    pineBarkRoughness: configureTexture(new THREE.DataTexture(roughData, size, size), maxAnisotropy, false, true),
    pineBarkAo: configureTexture(new THREE.DataTexture(aoData, size, size), maxAnisotropy, false, true),
  };
}

function drawPineNeedle(
  ctx: CanvasRenderingContext2D,
  hCtx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  angle: number,
  length: number,
  width: number,
  curveBias: number,
  hue: number,
  sat: number,
  light: number,
) {
  const dx = Math.sin(angle) * length;
  const dy = -Math.cos(angle) * length;
  const nx = Math.cos(angle);
  const ny = Math.sin(angle);
  const cx = x0 + dx * 0.52 + nx * curveBias * length;
  const cy = y0 + dy * 0.52 + ny * curveBias * length;
  const x1 = x0 + dx;
  const y1 = y0 + dy;

  const grad = ctx.createLinearGradient(x0, y0, x1, y1);
  grad.addColorStop(0, `hsl(${hue}, ${Math.max(52, sat - 2)}%, ${Math.max(12, light - 6)}%)`);
  grad.addColorStop(0.32, `hsl(${hue}, ${sat}%, ${light}%)`);
  grad.addColorStop(0.84, `hsl(${hue - 6}, ${Math.min(84, sat + 8)}%, ${Math.min(54, light + 9)}%)`);
  grad.addColorStop(1, `hsl(${hue - 10}, ${Math.min(82, sat + 7)}%, ${Math.min(58, light + 12)}%)`);

  ctx.strokeStyle = grad;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.quadraticCurveTo(cx, cy, x1, y1);
  ctx.stroke();

  ctx.strokeStyle = `hsla(${hue - 6}, ${Math.min(78, sat + 8)}%, ${Math.min(54, light + 13)}%, 0.36)`;
  ctx.lineWidth = Math.max(1.1, width * 0.3);
  ctx.beginPath();
  ctx.moveTo(x0 + dx * 0.08, y0 + dy * 0.08);
  ctx.quadraticCurveTo(cx, cy, x1 - dx * 0.06, y1 - dy * 0.06);
  ctx.stroke();

  hCtx.strokeStyle = 'rgb(206, 224, 130)';
  hCtx.lineWidth = width * 1.04;
  hCtx.lineCap = 'round';
  hCtx.beginPath();
  hCtx.moveTo(x0, y0);
  hCtx.quadraticCurveTo(cx, cy, x1, y1);
  hCtx.stroke();

  hCtx.strokeStyle = 'rgb(245, 165, 115)';
  hCtx.lineWidth = Math.max(1.2, width * 0.36);
  hCtx.beginPath();
  hCtx.moveTo(x0, y0);
  hCtx.quadraticCurveTo(cx, cy, x1, y1);
  hCtx.stroke();
}

function buildPineNeedleTextures(maxAnisotropy: number, size: number) {
  const rng = new SeededRNG(4919);
  const scaleRatio = size / 1024;

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const ctx = albedoCanvas.getContext('2d', { willReadFrequently: true })!;
  ctx.clearRect(0, 0, size, size);

  const hCanvas = document.createElement('canvas');
  hCanvas.width = size;
  hCanvas.height = size;
  const hCtx = hCanvas.getContext('2d', { willReadFrequently: true })!;
  hCtx.fillStyle = 'rgb(108, 0, 128)';
  hCtx.fillRect(0, 0, size, size);

  const shoots: { pts: [number, number][]; width: number; needleCount: number; spreadScale: number }[] = [
    {
      pts: [
        [0.5, 0.99],
        [0.49, 0.72],
        [0.51, 0.44],
        [0.5, 0.14],
      ],
      width: 11,
      needleCount: 145,
      spreadScale: 1.0,
    },
    {
      pts: [
        [0.49, 0.8],
        [0.33, 0.65],
        [0.18, 0.48],
      ],
      width: 8,
      needleCount: 82,
      spreadScale: 0.78,
    },
    {
      pts: [
        [0.5, 0.76],
        [0.67, 0.61],
        [0.83, 0.44],
      ],
      width: 8,
      needleCount: 82,
      spreadScale: 0.78,
    },
    {
      pts: [
        [0.5, 0.56],
        [0.35, 0.39],
        [0.24, 0.24],
      ],
      width: 6.5,
      needleCount: 68,
      spreadScale: 0.66,
    },
    {
      pts: [
        [0.51, 0.52],
        [0.66, 0.35],
        [0.77, 0.2],
      ],
      width: 6.5,
      needleCount: 68,
      spreadScale: 0.66,
    },
  ];

  const evalShoot = (pts: [number, number][], t: number) => {
    const segs = pts.length - 1;
    const scaled = THREE.MathUtils.clamp(t, 0, 1) * segs;
    const idx = Math.min(segs - 1, Math.floor(scaled));
    const localT = scaled - idx;
    const p0 = pts[idx];
    const p1 = pts[idx + 1];
    const x = THREE.MathUtils.lerp(p0[0], p1[0], localT) * size;
    const y = THREE.MathUtils.lerp(p0[1], p1[1], localT) * size;
    const tx = p1[0] - p0[0];
    const ty = p1[1] - p0[1];
    const baseAngle = Math.atan2(tx, -ty);
    return { x, y, baseAngle };
  };

  for (const shoot of shoots) {
    const denseBackCount = Math.round(shoot.needleCount * 1.32);
    for (let i = 0; i < denseBackCount; i++) {
      const t = THREE.MathUtils.lerp(0.08, 0.99, i / Math.max(denseBackCount - 1, 1));
      const { x, y, baseAngle } = evalShoot(shoot.pts, t);
      const side = i % 2 === 0 ? 1 : -1;
      const fanAngle = side * THREE.MathUtils.lerp(1.30, 0.18, Math.pow(t, 1.05)) + rng.range(-0.22, 0.22);
      const nLen = THREE.MathUtils.lerp(245, 165, t * 0.65) * shoot.spreadScale * rng.range(0.88, 1.15) * scaleRatio;
      const nWidth = rng.range(4.8, 6.8) * scaleRatio;
      const curve = side * rng.range(0.04, 0.14);
      drawPineNeedle(
        ctx,
        hCtx,
        x + rng.range(-4, 4) * scaleRatio,
        y + rng.range(-4, 4) * scaleRatio,
        baseAngle + fanAngle,
        nLen,
        nWidth,
        curve,
        rng.range(136, 148),
        rng.range(60, 74),
        rng.range(14, 21),
      );
    }
  }

  for (const shoot of shoots) {
    const drawTwig = (c: CanvasRenderingContext2D, style: string, lw: number) => {
      c.strokeStyle = style;
      c.lineCap = 'round';
      c.lineJoin = 'round';
      c.lineWidth = lw * scaleRatio;
      c.beginPath();
      c.moveTo(shoot.pts[0][0] * size, shoot.pts[0][1] * size);
      for (let k = 1; k < shoot.pts.length; k++) {
        c.lineTo(shoot.pts[k][0] * size, shoot.pts[k][1] * size);
      }
      c.stroke();
    };
    drawTwig(ctx, '#433522', shoot.width * 0.62);
    drawTwig(hCtx, 'rgb(245, 0, 225)', shoot.width);
  }

  for (const shoot of shoots) {
    const frontCount = Math.round(shoot.needleCount * 1.16);
    for (let i = 0; i < frontCount; i++) {
      const t = THREE.MathUtils.lerp(0.10, 1.0, i / Math.max(frontCount - 1, 1));
      const { x, y, baseAngle } = evalShoot(shoot.pts, t);
      const side = i % 2 === 0 ? -1 : 1;
      const fanAngle = side * THREE.MathUtils.lerp(1.16, 0.05, Math.pow(t, 1.02)) + rng.range(-0.2, 0.2);
      const nLen = THREE.MathUtils.lerp(230, 155, t * 0.62) * shoot.spreadScale * rng.range(0.88, 1.15) * scaleRatio;
      const nWidth = rng.range(4.3, 6.1) * scaleRatio;
      const curve = side * rng.range(0.03, 0.13);
      drawPineNeedle(
        ctx,
        hCtx,
        x + rng.range(-3, 3) * scaleRatio,
        y + rng.range(-3, 3) * scaleRatio,
        baseAngle + fanAngle,
        nLen,
        nWidth,
        curve,
        rng.range(118, 134),
        rng.range(66, 80),
        rng.range(28, 42),
      );
    }
  }

  const imgData = ctx.getImageData(0, 0, size, size);
  dilateAlphaBorders(imgData.data, size, 7);
  ctx.putImageData(imgData, 0, 0);

  const hPixels = hCtx.getImageData(0, 0, size, size).data;
  const heightScalar = new Float32Array(size * size);
  const transBytes = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const srcY = size - 1 - y;
    for (let x = 0; x < size; x++) {
      const dstIdx = y * size + x;
      const srcIdx = (srcY * size + x) * 4;
      heightScalar[dstIdx] = hPixels[srcIdx] / 255;
      const tVal = hPixels[srcIdx + 1];
      const outIdx = dstIdx * 4;
      transBytes[outIdx] = tVal;
      transBytes[outIdx + 1] = tVal;
      transBytes[outIdx + 2] = tVal;
      transBytes[outIdx + 3] = 255;
    }
  }

  const normalBytes = buildNormalMapFromHeight(heightScalar, size, 3.8, false, false);

  return {
    pineNeedleAlbedo: configureTexture(new THREE.CanvasTexture(albedoCanvas), maxAnisotropy, true, false),
    pineNeedleNormal: configureTexture(new THREE.DataTexture(normalBytes, size, size), maxAnisotropy, false, false),
    pineNeedleTranslucency: configureTexture(new THREE.DataTexture(transBytes, size, size), maxAnisotropy, false, false),
  };
}

export function createPineTextureSuite(maxAnisotropy: number, isSoftwareGl = false): PineTextureSuite {
  const texSize = isSoftwareGl ? 256 : 1024;
  const bark = buildPineBarkTextures(maxAnisotropy, texSize);
  const needles = buildPineNeedleTextures(maxAnisotropy, texSize);
  return {
    ...bark,
    ...needles,
    dispose: () => {
      bark.pineBarkAlbedo.dispose();
      bark.pineBarkNormal.dispose();
      bark.pineBarkRoughness.dispose();
      bark.pineBarkAo.dispose();
      needles.pineNeedleAlbedo.dispose();
      needles.pineNeedleNormal.dispose();
      needles.pineNeedleTranslucency.dispose();
    },
  };
}

export async function createPineTextureSuiteAsync(
  maxAnisotropy: number,
  isSoftwareGl: boolean,
  yieldFn: () => Promise<void>,
): Promise<PineTextureSuite> {
  const texSize = isSoftwareGl ? 256 : 1024;
  const bark = buildPineBarkTextures(maxAnisotropy, texSize);
  await yieldFn();
  const needles = buildPineNeedleTextures(maxAnisotropy, texSize);
  await yieldFn();
  return {
    ...bark,
    ...needles,
    dispose: () => {
      bark.pineBarkAlbedo.dispose();
      bark.pineBarkNormal.dispose();
      bark.pineBarkRoughness.dispose();
      bark.pineBarkAo.dispose();
      needles.pineNeedleAlbedo.dispose();
      needles.pineNeedleNormal.dispose();
      needles.pineNeedleTranslucency.dispose();
    },
  };
}
