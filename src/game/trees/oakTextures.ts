import * as THREE from 'three';
import { SeededRNG, tileableFbm2D, tileableRidged2D } from './rng';

export interface TreeTextureSuite {
  barkAlbedo: THREE.DataTexture;
  barkNormal: THREE.DataTexture;
  barkRoughness: THREE.DataTexture;
  barkAo: THREE.DataTexture;
  leafAlbedo: THREE.CanvasTexture;
  leafNormal: THREE.DataTexture;
  leafRoughness: THREE.DataTexture;
  leafTranslucency: THREE.DataTexture;
  mossAlbedo: THREE.DataTexture;
  mossNormal: THREE.DataTexture;
  fungiAlbedo: THREE.DataTexture;
  fungiNormal: THREE.DataTexture;
  dispose: () => void;
}

export function configureTexture<T extends THREE.Texture>(
  tex: T,
  maxAnisotropy: number,
  isColor: boolean,
  repeat = true,
): T {
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = maxAnisotropy;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Computes a seamless tangent-space normal map from a tileable scalar heightfield [0..1].
 */
export function buildNormalMapFromHeight(
  height: Float32Array,
  size: number,
  strength: number,
  tileable: boolean,
  invertY = false,
): Uint8Array {
  const out = new Uint8Array(size * size * 4);
  const sample = (x: number, y: number) => {
    const sx = tileable ? ((x % size) + size) % size : THREE.MathUtils.clamp(x, 0, size - 1);
    const sy = tileable ? ((y % size) + size) % size : THREE.MathUtils.clamp(y, 0, size - 1);
    return height[sy * size + sx];
  };

  const ySign = invertY ? 1 : -1;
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
      out[idx] = Math.round(((-dx * invLen) * 0.5 + 0.5) * 255);
      out[idx + 1] = Math.round(((dy * ySign * invLen) * 0.5 + 0.5) * 255);
      out[idx + 2] = Math.round(((dz * invLen) * 0.5 + 0.5) * 255);
      out[idx + 3] = 255;
    }
  }
  return out;
}

function buildBarkTextures(maxAnisotropy: number, size: number) {
  const height = new Float32Array(size * size);
  const albedoData = new Uint8Array(size * size * 4);
  const roughData = new Uint8Array(size * size * 4);
  const aoData = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;

      const macroWarpU = (tileableFbm2D(u, v, 3, 3, 3, 55) - 0.5) * 0.095;
      const microWarpU = (tileableFbm2D(u, v, 14, 10, 2, 177) - 0.5) * 0.018;
      const warpU = u + macroWarpU + microWarpU;
      const warpV = v + (tileableFbm2D(u, v, 6, 4, 2, 88) - 0.5) * 0.028;

      const primaryRidge = tileableRidged2D(warpU, warpV, 14, 4, 4, 211);
      const secondaryRidge = tileableRidged2D(warpU + 0.31, warpV + 0.17, 28, 8, 3, 313);
      const plateCracks = tileableRidged2D(warpU, warpV, 10, 22, 3, 461);
      const fineGrain = tileableFbm2D(u, v, 56, 26, 3, 409);
      const microPits = tileableRidged2D(u, v, 44, 64, 2, 503);
      const lichen = tileableFbm2D(u, v, 16, 16, 4, 701);

      const primaryPlate = Math.pow(THREE.MathUtils.smoothstep(primaryRidge, 0.12, 0.78), 1.25);
      const secondaryPlate = THREE.MathUtils.smoothstep(secondaryRidge, 0.2, 0.85);
      const crackCut = THREE.MathUtils.smoothstep(plateCracks, 0.14, 0.52);

      const h = THREE.MathUtils.clamp(
        (primaryPlate * 0.58 + secondaryPlate * 0.24) * (0.48 + 0.52 * crackCut) +
          fineGrain * 0.16 -
          (1 - microPits) * 0.07,
        0,
        1,
      );
      height[y * size + x] = h;

      const deepFurrowR = 18;
      const deepFurrowG = 14;
      const deepFurrowB = 10;

      const midBarkR = 76;
      const midBarkG = 56;
      const midBarkB = 40;

      const ridgeR = 142;
      const ridgeG = 122;
      const ridgeB = 102;

      let r: number;
      let g: number;
      let b: number;
      if (h < 0.42) {
        const t = h / 0.42;
        r = THREE.MathUtils.lerp(deepFurrowR, midBarkR, t);
        g = THREE.MathUtils.lerp(deepFurrowG, midBarkG, t);
        b = THREE.MathUtils.lerp(deepFurrowB, midBarkB, t);
      } else {
        const t = (h - 0.42) / 0.58;
        r = THREE.MathUtils.lerp(midBarkR, ridgeR, t);
        g = THREE.MathUtils.lerp(midBarkG, ridgeG, t);
        b = THREE.MathUtils.lerp(midBarkB, ridgeB, t);
      }

      const grainMod = 0.82 + fineGrain * 0.34;
      r *= grainMod;
      g *= grainMod;
      b *= grainMod;

      if (h > 0.55 && lichen > 0.65) {
        const lAmt = THREE.MathUtils.smoothstep(lichen, 0.65, 0.8) * 0.48;
        r = THREE.MathUtils.lerp(r, 126, lAmt);
        g = THREE.MathUtils.lerp(g, 134, lAmt);
        b = THREE.MathUtils.lerp(b, 108, lAmt);
      }

      const idx = (y * size + x) * 4;
      albedoData[idx] = THREE.MathUtils.clamp(Math.round(r), 0, 255);
      albedoData[idx + 1] = THREE.MathUtils.clamp(Math.round(g), 0, 255);
      albedoData[idx + 2] = THREE.MathUtils.clamp(Math.round(b), 0, 255);
      albedoData[idx + 3] = 255;

      const roughVal = Math.round(THREE.MathUtils.lerp(0.98, 0.72, h) * 255);
      roughData[idx] = roughVal;
      roughData[idx + 1] = roughVal;
      roughData[idx + 2] = roughVal;
      roughData[idx + 3] = 255;

      const aoVal = Math.round(THREE.MathUtils.lerp(0.18, 1.0, Math.pow(h, 0.72)) * 255);
      aoData[idx] = aoVal;
      aoData[idx + 1] = aoVal;
      aoData[idx + 2] = aoVal;
      aoData[idx + 3] = 255;
    }
  }

  const normalData = buildNormalMapFromHeight(height, size, 8.6, true);

  return {
    barkAlbedo: configureTexture(new THREE.DataTexture(albedoData, size, size), maxAnisotropy, true, true),
    barkNormal: configureTexture(new THREE.DataTexture(normalData, size, size), maxAnisotropy, false, true),
    barkRoughness: configureTexture(new THREE.DataTexture(roughData, size, size), maxAnisotropy, false, true),
    barkAo: configureTexture(new THREE.DataTexture(aoData, size, size), maxAnisotropy, false, true),
  };
}

/**
 * Draws a single botanical lobed oak leaf onto both Albedo and Height/Mask canvases.
 */
function drawBotanicalOakLeaf(
  ctx: CanvasRenderingContext2D,
  hCtx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  length: number,
  width: number,
  angle: number,
  hueShift: number,
  lightShift: number,
  rng: SeededRNG,
) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);

  hCtx.save();
  hCtx.translate(cx, cy);
  hCtx.rotate(angle);

  const buildLeafPath = (c: CanvasRenderingContext2D) => {
    c.beginPath();
    c.moveTo(0, 0);

    const lobes = [
      { y: -0.18, w: 0.42, sinY: -0.27, sinW: 0.25 },
      { y: -0.37, w: 0.78, sinY: -0.47, sinW: 0.48 },
      { y: -0.60, w: 1.0, sinY: -0.71, sinW: 0.56 },
      { y: -0.82, w: 0.76, sinY: -0.90, sinW: 0.36 },
      { y: -0.96, w: 0.35, sinY: -1.0, sinW: 0.0 },
    ];

    for (let i = 0; i < lobes.length; i++) {
      const lb = lobes[i];
      const jw = rng.range(0.92, 1.08);
      const tipX = width * lb.w * 0.5 * jw;
      const tipY = length * lb.y;
      const sinX = width * lb.sinW * 0.5;
      const sinY = length * lb.sinY;
      c.quadraticCurveTo(tipX * 1.12, (tipY + (i === 0 ? 0 : length * lobes[i - 1].sinY)) * 0.5, tipX, tipY);
      c.quadraticCurveTo(tipX * 0.92, (tipY + sinY) * 0.52, sinX, sinY);
    }

    for (let i = lobes.length - 1; i >= 0; i--) {
      const lb = lobes[i];
      const jw = rng.range(0.91, 1.09);
      const tipX = -width * lb.w * 0.5 * jw;
      const tipY = length * lb.y;
      const prevSinY = i === 0 ? 0 : length * lobes[i - 1].sinY;
      const prevSinX = i === 0 ? 0 : -width * lobes[i - 1].sinW * 0.5;
      c.quadraticCurveTo(tipX * 0.9, (tipY + length * lb.sinY) * 0.48, tipX, tipY);
      c.quadraticCurveTo(tipX * 1.08, (tipY + prevSinY) * 0.5, prevSinX, prevSinY);
    }
    c.closePath();
  };

  buildLeafPath(ctx);
  const grad = ctx.createLinearGradient(0, 0, 0, -length);
  const baseGreen = `hsl(${108 + hueShift}, ${72 + lightShift * 4}%, ${22 + lightShift * 3.2}%)`;
  const midGreen = `hsl(${100 + hueShift}, ${78 + lightShift * 4}%, ${34 + lightShift * 4.2}%)`;
  const tipGreen = `hsl(${88 + hueShift}, ${80 + lightShift * 3}%, ${46 + lightShift * 4.2}%)`;
  grad.addColorStop(0, baseGreen);
  grad.addColorStop(0.55, midGreen);
  grad.addColorStop(1, tipGreen);
  ctx.fillStyle = grad;
  ctx.fill();

  // Crisp subtle leaf-margin rim darkens overlap separation between adjacent leaves
  ctx.strokeStyle = `hsla(${108 + hueShift}, 64%, ${Math.max(10, 14 + lightShift * 2)}%, 0.56)`;
  ctx.lineWidth = Math.max(1.8, width * 0.025);
  ctx.stroke();

  ctx.save();
  buildLeafPath(ctx);
  ctx.clip();
  ctx.strokeStyle = 'rgba(154, 178, 86, 0.80)';
  ctx.lineCap = 'round';
  ctx.lineWidth = Math.max(2.2, width * 0.032);
  ctx.beginPath();
  ctx.moveTo(0, 2);
  ctx.quadraticCurveTo(width * 0.02, -length * 0.5, 0, -length * 0.96);
  ctx.stroke();

  const veinPairs = [0.22, 0.42, 0.62, 0.80];
  for (let v = 0; v < veinPairs.length; v++) {
    const vy = -length * veinPairs[v];
    const vw = width * (v === 2 ? 0.42 : v === 1 ? 0.34 : 0.28);
    ctx.lineWidth = Math.max(1.2, width * 0.016);
    ctx.beginPath();
    ctx.moveTo(0, vy);
    ctx.quadraticCurveTo(vw * 0.5, vy - length * 0.03, vw, vy - length * 0.09);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, vy + length * 0.02);
    ctx.quadraticCurveTo(-vw * 0.5, vy - length * 0.01, -vw, vy - length * 0.07);
    ctx.stroke();
  }
  ctx.restore();

  buildLeafPath(hCtx);
  const hGrad = hCtx.createRadialGradient(0, -length * 0.5, width * 0.05, 0, -length * 0.5, length * 0.62);
  hGrad.addColorStop(0, 'rgb(185, 235, 152)');
  hGrad.addColorStop(0.6, 'rgb(150, 245, 146)');
  hGrad.addColorStop(1, 'rgb(118, 220, 174)');
  hCtx.fillStyle = hGrad;
  hCtx.fill();

  hCtx.save();
  buildLeafPath(hCtx);
  hCtx.clip();
  hCtx.strokeStyle = 'rgb(235, 85, 145)';
  hCtx.lineCap = 'round';
  hCtx.lineWidth = Math.max(3, width * 0.038);
  hCtx.beginPath();
  hCtx.moveTo(0, 2);
  hCtx.lineTo(0, -length * 0.96);
  hCtx.stroke();

  hCtx.strokeStyle = 'rgb(205, 130, 135)';
  hCtx.lineWidth = Math.max(1.5, width * 0.018);
  for (let v = 0; v < veinPairs.length; v++) {
    const vy = -length * veinPairs[v];
    const vw = width * (v === 2 ? 0.42 : v === 1 ? 0.34 : 0.28);
    hCtx.beginPath();
    hCtx.moveTo(0, vy);
    hCtx.quadraticCurveTo(vw * 0.5, vy - length * 0.03, vw, vy - length * 0.09);
    hCtx.stroke();
    hCtx.beginPath();
    hCtx.moveTo(0, vy + length * 0.02);
    hCtx.quadraticCurveTo(-vw * 0.5, vy - length * 0.01, -vw, vy - length * 0.07);
    hCtx.stroke();
  }
  hCtx.restore();

  ctx.restore();
  hCtx.restore();
}

/**
 * Full-canvas 2-pass Chamfer nearest-neighbor RGB propagation into transparent pixels (zero black mipmap bleed).
 */
export function dilateAlphaBorders(data: Uint8ClampedArray, size: number, _passes = 5) {
  const total = size * size;
  const dist = new Int32Array(total);
  const nearest = new Int32Array(total);
  const INF = 1 << 28;

  for (let i = 0; i < total; i++) {
    if (data[i * 4 + 3] > 38) {
      dist[i] = 0;
      nearest[i] = i;
    } else {
      dist[i] = INF;
      nearest[i] = -1;
    }
  }

  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const i = row + x;
      let dBest = dist[i];
      if (dBest === 0) continue;
      let nBest = nearest[i];

      if (x > 0 && dist[i - 1] + 2 < dBest) {
        dBest = dist[i - 1] + 2;
        nBest = nearest[i - 1];
      }
      if (y > 0) {
        const up = i - size;
        if (dist[up] + 2 < dBest) {
          dBest = dist[up] + 2;
          nBest = nearest[up];
        }
        if (x > 0 && dist[up - 1] + 3 < dBest) {
          dBest = dist[up - 1] + 3;
          nBest = nearest[up - 1];
        }
        if (x + 1 < size && dist[up + 1] + 3 < dBest) {
          dBest = dist[up + 1] + 3;
          nBest = nearest[up + 1];
        }
      }
      dist[i] = dBest;
      nearest[i] = nBest;
    }
  }

  for (let y = size - 1; y >= 0; y--) {
    const row = y * size;
    for (let x = size - 1; x >= 0; x--) {
      const i = row + x;
      let dBest = dist[i];
      if (dBest === 0) continue;
      let nBest = nearest[i];

      if (x + 1 < size && dist[i + 1] + 2 < dBest) {
        dBest = dist[i + 1] + 2;
        nBest = nearest[i + 1];
      }
      if (y + 1 < size) {
        const dn = i + size;
        if (dist[dn] + 2 < dBest) {
          dBest = dist[dn] + 2;
          nBest = nearest[dn];
        }
        if (x + 1 < size && dist[dn + 1] + 3 < dBest) {
          dBest = dist[dn + 1] + 3;
          nBest = nearest[dn + 1];
        }
        if (x > 0 && dist[dn - 1] + 3 < dBest) {
          dBest = dist[dn - 1] + 3;
          nBest = nearest[dn - 1];
        }
      }
      dist[i] = dBest;
      nearest[i] = nBest;
      if (nBest >= 0) {
        const dst = i * 4;
        const src = nBest * 4;
        data[dst] = data[src];
        data[dst + 1] = data[src + 1];
        data[dst + 2] = data[src + 2];
      }
    }
  }
}

function buildLeafSprigTextures(maxAnisotropy: number, size: number) {
  const rng = new SeededRNG(8842);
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
  hCtx.fillStyle = 'rgb(110, 0, 120)';
  hCtx.fillRect(0, 0, size, size);

  const drawStem = (c: CanvasRenderingContext2D, stroke: string, w: number) => {
    c.strokeStyle = stroke;
    c.lineCap = 'round';
    c.lineWidth = w * scaleRatio;
    c.beginPath();
    c.moveTo(size * 0.5, size * 0.99);
    c.bezierCurveTo(size * 0.48, size * 0.72, size * 0.53, size * 0.44, size * 0.5, size * 0.16);
    c.stroke();

    const subTwigs = [
      [0.49, 0.78, 0.24, 0.62],
      [0.5, 0.72, 0.76, 0.56],
      [0.51, 0.55, 0.23, 0.36],
      [0.52, 0.48, 0.78, 0.32],
    ];
    for (const [x0, y0, x1, y1] of subTwigs) {
      c.lineWidth = w * 0.55 * scaleRatio;
      c.beginPath();
      c.moveTo(size * x0, size * y0);
      c.quadraticCurveTo(size * ((x0 + x1) * 0.5), size * (y0 - 0.05), size * x1, size * y1);
      c.stroke();
    }
  };
  drawStem(ctx, '#4f3b28', 13);
  drawStem(hCtx, 'rgb(245, 0, 225)', 14);

  const leafSpecs = [
    // Deep-shaded understory leaves create crisp botanical depth behind sunlit outer leaves
    { x: 0.44, y: 0.76, len: 270, w: 170, ang: -0.92, hue: 4, light: -2.4 },
    { x: 0.56, y: 0.74, len: 270, w: 170, ang: 0.90, hue: 5, light: -2.3 },
    { x: 0.37, y: 0.60, len: 268, w: 168, ang: -0.66, hue: 4, light: -2.0 },
    { x: 0.63, y: 0.56, len: 268, w: 168, ang: 0.62, hue: 6, light: -1.9 },
    { x: 0.48, y: 0.54, len: 285, w: 182, ang: -0.16, hue: 5, light: -1.9 },
    { x: 0.53, y: 0.50, len: 280, w: 178, ang: 0.20, hue: 6, light: -1.8 },
    { x: 0.49, y: 0.80, len: 260, w: 168, ang: 0.04, hue: 2, light: -2.1 },
    { x: 0.36, y: 0.42, len: 255, w: 160, ang: -0.46, hue: 6, light: -1.4 },
    { x: 0.64, y: 0.40, len: 255, w: 160, ang: 0.44, hue: 7, light: -1.3 },
    // Crisp sunlit botanical lobed outer leaves
    { x: 0.46, y: 0.86, len: 295, w: 176, ang: -1.22, hue: -2, light: -0.5 },
    { x: 0.54, y: 0.84, len: 295, w: 176, ang: 1.20, hue: 0, light: -0.3 },
    { x: 0.24, y: 0.68, len: 282, w: 170, ang: -0.98, hue: 2, light: 0.1 },
    { x: 0.76, y: 0.64, len: 282, w: 170, ang: 0.94, hue: 4, light: 0.2 },
    { x: 0.46, y: 0.64, len: 308, w: 188, ang: -0.64, hue: 1, light: 0.4 },
    { x: 0.54, y: 0.60, len: 305, w: 186, ang: 0.62, hue: 5, light: 0.5 },
    { x: 0.24, y: 0.42, len: 268, w: 162, ang: -0.80, hue: 6, light: 0.6 },
    { x: 0.76, y: 0.38, len: 270, w: 164, ang: 0.76, hue: 8, light: 0.7 },
    { x: 0.47, y: 0.36, len: 285, w: 174, ang: -0.34, hue: 9, light: 0.8 },
    { x: 0.53, y: 0.32, len: 282, w: 170, ang: 0.36, hue: 10, light: 0.9 },
    { x: 0.50, y: 0.21, len: 256, w: 154, ang: 0.02, hue: 11, light: 1.0 },
  ];
  for (const lf of leafSpecs) {
    drawBotanicalOakLeaf(
      ctx,
      hCtx,
      lf.x * size,
      lf.y * size,
      lf.len * scaleRatio,
      lf.w * scaleRatio,
      lf.ang,
      lf.hue,
      lf.light,
      rng,
    );
  }

  const imgData = ctx.getImageData(0, 0, size, size);
  dilateAlphaBorders(imgData.data, size, 6);
  ctx.putImageData(imgData, 0, 0);

  const hPixels = hCtx.getImageData(0, 0, size, size).data;
  const heightScalar = new Float32Array(size * size);
  const roughBytes = new Uint8Array(size * size * 4);
  const transBytes = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const srcY = size - 1 - y;
    for (let x = 0; x < size; x++) {
      const dstIdx = y * size + x;
      const srcIdx = (srcY * size + x) * 4;
      heightScalar[dstIdx] = hPixels[srcIdx] / 255;
      const tVal = hPixels[srcIdx + 1];
      const rVal = hPixels[srcIdx + 2];
      const outIdx = dstIdx * 4;
      roughBytes[outIdx] = rVal;
      roughBytes[outIdx + 1] = rVal;
      roughBytes[outIdx + 2] = rVal;
      roughBytes[outIdx + 3] = 255;

      transBytes[outIdx] = tVal;
      transBytes[outIdx + 1] = tVal;
      transBytes[outIdx + 2] = tVal;
      transBytes[outIdx + 3] = 255;
    }
  }

  const normalBytes = buildNormalMapFromHeight(heightScalar, size, 3.8, false, false);

  const leafAlbedo = configureTexture(new THREE.CanvasTexture(albedoCanvas), maxAnisotropy, true, false);
  const leafNormal = configureTexture(new THREE.DataTexture(normalBytes, size, size), maxAnisotropy, false, false);
  const leafRoughness = configureTexture(new THREE.DataTexture(roughBytes, size, size), maxAnisotropy, false, false);
  const leafTranslucency = configureTexture(new THREE.DataTexture(transBytes, size, size), maxAnisotropy, false, false);

  return { leafAlbedo, leafNormal, leafRoughness, leafTranslucency };
}

function buildMossTextures(maxAnisotropy: number) {
  const size = 256;
  const height = new Float32Array(size * size);
  const albedo = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const clump = tileableFbm2D(u, v, 6, 6, 4, 811);
      const frond = tileableRidged2D(u, v, 24, 24, 3, 919);
      const h = THREE.MathUtils.clamp(clump * 0.65 + frond * 0.35, 0, 1);
      height[y * size + x] = h;
      const idx = (y * size + x) * 4;
      albedo[idx] = Math.round(THREE.MathUtils.lerp(20, 76, h));
      albedo[idx + 1] = Math.round(THREE.MathUtils.lerp(42, 120, h));
      albedo[idx + 2] = Math.round(THREE.MathUtils.lerp(14, 38, h));
      albedo[idx + 3] = 255;
    }
  }

  const normal = buildNormalMapFromHeight(height, size, 4.2, true);
  return {
    mossAlbedo: configureTexture(new THREE.DataTexture(albedo, size, size), maxAnisotropy, true, true),
    mossNormal: configureTexture(new THREE.DataTexture(normal, size, size), maxAnisotropy, false, true),
  };
}

function buildFungiTextures(maxAnisotropy: number) {
  const size = 256;
  const height = new Float32Array(size * size);
  const albedo = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const noise = tileableFbm2D(u, v, 8, 8, 3, 607);
      const rings = Math.sin((v * 7.5 + noise * 0.9) * Math.PI * 2) * 0.5 + 0.5;
      const h = THREE.MathUtils.clamp(rings * 0.55 + noise * 0.45, 0, 1);
      height[y * size + x] = h;
      const idx = (y * size + x) * 4;
      albedo[idx] = Math.round(THREE.MathUtils.lerp(105, 214, h));
      albedo[idx + 1] = Math.round(THREE.MathUtils.lerp(66, 184, h));
      albedo[idx + 2] = Math.round(THREE.MathUtils.lerp(38, 138, h));
      albedo[idx + 3] = 255;
    }
  }

  const normal = buildNormalMapFromHeight(height, size, 2.4, true);
  return {
    fungiAlbedo: configureTexture(new THREE.DataTexture(albedo, size, size), maxAnisotropy, true, true),
    fungiNormal: configureTexture(new THREE.DataTexture(normal, size, size), maxAnisotropy, false, true),
  };
}

export function createTreeTextureSuite(maxAnisotropy: number, isSoftwareGl = false): TreeTextureSuite {
  const texSize = isSoftwareGl ? 256 : 1024;
  const bark = buildBarkTextures(maxAnisotropy, texSize);
  const leaf = buildLeafSprigTextures(maxAnisotropy, texSize);
  const moss = buildMossTextures(maxAnisotropy);
  const fungi = buildFungiTextures(maxAnisotropy);

  return {
    ...bark,
    ...leaf,
    ...moss,
    ...fungi,
    dispose: () => {
      bark.barkAlbedo.dispose();
      bark.barkNormal.dispose();
      bark.barkRoughness.dispose();
      bark.barkAo.dispose();
      leaf.leafAlbedo.dispose();
      leaf.leafNormal.dispose();
      leaf.leafRoughness.dispose();
      leaf.leafTranslucency.dispose();
      moss.mossAlbedo.dispose();
      moss.mossNormal.dispose();
      fungi.fungiAlbedo.dispose();
      fungi.fungiNormal.dispose();
    },
  };
}

export async function createTreeTextureSuiteAsync(
  maxAnisotropy: number,
  isSoftwareGl: boolean,
  yieldFn: () => Promise<void>,
): Promise<TreeTextureSuite> {
  const texSize = isSoftwareGl ? 256 : 1024;
  const bark = buildBarkTextures(maxAnisotropy, texSize);
  await yieldFn();
  const leaf = buildLeafSprigTextures(maxAnisotropy, texSize);
  await yieldFn();
  const moss = buildMossTextures(maxAnisotropy);
  const fungi = buildFungiTextures(maxAnisotropy);
  await yieldFn();

  return {
    ...bark,
    ...leaf,
    ...moss,
    ...fungi,
    dispose: () => {
      bark.barkAlbedo.dispose();
      bark.barkNormal.dispose();
      bark.barkRoughness.dispose();
      bark.barkAo.dispose();
      leaf.leafAlbedo.dispose();
      leaf.leafNormal.dispose();
      leaf.leafRoughness.dispose();
      leaf.leafTranslucency.dispose();
      moss.mossAlbedo.dispose();
      moss.mossNormal.dispose();
      fungi.fungiAlbedo.dispose();
      fungi.fungiNormal.dispose();
    },
  };
}
