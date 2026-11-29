import * as THREE from 'three';
import { SeededRNG, tileableFbm2D, tileableRidged2D } from './rng';
import { buildNormalMapFromHeight, configureTexture, dilateAlphaBorders } from './oakTextures';

export interface SakuraTextureSuite {
  sakuraBarkAlbedo: THREE.DataTexture;
  sakuraBarkNormal: THREE.DataTexture;
  sakuraBarkRoughness: THREE.DataTexture;
  sakuraBarkAo: THREE.DataTexture;
  sakuraBlossomAlbedo: THREE.CanvasTexture;
  sakuraBlossomNormal: THREE.DataTexture;
  sakuraBlossomTranslucency: THREE.DataTexture;
  sakuraPetalAlbedo: THREE.CanvasTexture;
  dispose: () => void;
}

function buildSakuraBarkTextures(maxAnisotropy: number, size: number) {
  const height = new Float32Array(size * size);
  const albedoData = new Uint8Array(size * size * 4);
  const roughData = new Uint8Array(size * size * 4);
  const aoData = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;

      const warpV = v + (tileableFbm2D(u, v, 4, 8, 3, 61) - 0.5) * 0.048;
      const warpU = u + (tileableFbm2D(u, v, 3, 6, 2, 107) - 0.5) * 0.042;

      const bandNoise = tileableFbm2D(warpU, warpV, 2, 28, 3, 223);
      const peelBand = tileableRidged2D(warpU, warpV, 3, 16, 3, 281);
      const lenticelDash = tileableRidged2D(warpU, warpV, 18, 52, 2, 331);
      const fineGrain = tileableFbm2D(u, v, 20, 64, 3, 449);
      const verticalCrack = tileableRidged2D(warpU, warpV, 14, 4, 3, 563);

      const lichenMacro = tileableFbm2D(warpU, warpV, 7, 7, 3, 677);
      const lichenDetail = tileableFbm2D(u, v, 28, 28, 2, 739);

      const isLenticel =
        THREE.MathUtils.smoothstep(lenticelDash, 0.5, 0.78) * THREE.MathUtils.smoothstep(bandNoise, 0.34, 0.72);
      const isPeelSeam = THREE.MathUtils.smoothstep(peelBand, 0.68, 0.88);
      const ringBand = THREE.MathUtils.smoothstep(bandNoise, 0.28, 0.78);
      const crackMask = THREE.MathUtils.smoothstep(verticalCrack, 0.14, 0.44);

      const h = THREE.MathUtils.clamp(
        (0.45 + ringBand * 0.16 + fineGrain * 0.14) * (0.55 + 0.45 * crackMask) +
          isLenticel * 0.3 -
          isPeelSeam * 0.12,
        0,
        1,
      );
      height[y * size + x] = h;

      const darkR = 18;
      const darkG = 10;
      const darkB = 12;
      const midR = 64;
      const midG = 38;
      const midB = 34;
      const copperR = 128;
      const copperG = 62;
      const copperB = 42;
      const lenticelR = 178;
      const lenticelG = 124;
      const lenticelB = 94;

      let r = THREE.MathUtils.lerp(darkR, midR, THREE.MathUtils.clamp(h * 1.15, 0, 1));
      let g = THREE.MathUtils.lerp(darkG, midG, THREE.MathUtils.clamp(h * 1.15, 0, 1));
      let b = THREE.MathUtils.lerp(darkB, midB, THREE.MathUtils.clamp(h * 1.15, 0, 1));

      if (isPeelSeam > 0.04) {
        r = THREE.MathUtils.lerp(r, copperR, isPeelSeam * 0.72);
        g = THREE.MathUtils.lerp(g, copperG, isPeelSeam * 0.72);
        b = THREE.MathUtils.lerp(b, copperB, isPeelSeam * 0.72);
      }
      if (isLenticel > 0.04) {
        r = THREE.MathUtils.lerp(r, lenticelR, isLenticel * 0.9);
        g = THREE.MathUtils.lerp(g, lenticelG, isLenticel * 0.9);
        b = THREE.MathUtils.lerp(b, lenticelB, isLenticel * 0.9);
      }

      const lichenMask =
        THREE.MathUtils.smoothstep(lichenMacro + (lichenDetail - 0.5) * 0.28, 0.62, 0.78) *
        THREE.MathUtils.smoothstep(crackMask, 0.28, 0.65);
      if (lichenMask > 0.02) {
        const ochreMix = THREE.MathUtils.smoothstep(lichenDetail, 0.55, 0.85);
        const lr = THREE.MathUtils.lerp(136, 152, ochreMix);
        const lg = THREE.MathUtils.lerp(148, 144, ochreMix);
        const lb = THREE.MathUtils.lerp(126, 102, ochreMix);
        r = THREE.MathUtils.lerp(r, lr, lichenMask * 0.58);
        g = THREE.MathUtils.lerp(g, lg, lichenMask * 0.58);
        b = THREE.MathUtils.lerp(b, lb, lichenMask * 0.58);
      }

      const micro = 0.84 + fineGrain * 0.3;
      const idx = (y * size + x) * 4;
      albedoData[idx] = THREE.MathUtils.clamp(Math.round(r * micro), 0, 255);
      albedoData[idx + 1] = THREE.MathUtils.clamp(Math.round(g * micro), 0, 255);
      albedoData[idx + 2] = THREE.MathUtils.clamp(Math.round(b * micro), 0, 255);
      albedoData[idx + 3] = 255;

      let rough = THREE.MathUtils.lerp(0.86, 0.46, crackMask);
      rough = THREE.MathUtils.lerp(rough, 0.58, isPeelSeam);
      rough = THREE.MathUtils.lerp(rough, 0.91, isLenticel);
      rough = THREE.MathUtils.lerp(rough, 0.94, lichenMask * 0.75);
      const rVal = Math.round(rough * 255);
      roughData[idx] = rVal;
      roughData[idx + 1] = rVal;
      roughData[idx + 2] = rVal;
      roughData[idx + 3] = 255;

      const aoVal = Math.round(THREE.MathUtils.lerp(0.22, 1.0, Math.pow(h, 0.65)) * 255);
      aoData[idx] = aoVal;
      aoData[idx + 1] = aoVal;
      aoData[idx + 2] = aoVal;
      aoData[idx + 3] = 255;
    }
  }

  const normalData = buildNormalMapFromHeight(height, size, 8.4, true);
  return {
    sakuraBarkAlbedo: configureTexture(new THREE.DataTexture(albedoData, size, size), maxAnisotropy, true, true),
    sakuraBarkNormal: configureTexture(new THREE.DataTexture(normalData, size, size), maxAnisotropy, false, true),
    sakuraBarkRoughness: configureTexture(new THREE.DataTexture(roughData, size, size), maxAnisotropy, false, true),
    sakuraBarkAo: configureTexture(new THREE.DataTexture(aoData, size, size), maxAnisotropy, false, true),
  };
}

function drawSakuraFlower(
  ctx: CanvasRenderingContext2D,
  hCtx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  radius: number,
  rot: number,
  tiltX: number,
  pinkShift: number,
  lightShift: number,
  rng: SeededRNG,
) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(rot);
  ctx.scale(1.0, tiltX);

  hCtx.save();
  hCtx.translate(cx, cy);
  hCtx.rotate(rot);
  hCtx.scale(1.0, tiltX);

  const petalCount = 5;
  for (let p = 0; p < petalCount; p++) {
    const pAngle = (p / petalCount) * Math.PI * 2 + rng.range(-0.08, 0.08);
    const pLen = radius * rng.range(0.92, 1.08);
    const pWidth = pLen * rng.range(0.58, 0.72);

    const drawPetalPath = (c: CanvasRenderingContext2D) => {
      c.save();
      c.rotate(pAngle);
      c.beginPath();
      c.moveTo(0, 0);
      c.bezierCurveTo(-pWidth * 0.65, -pLen * 0.25, -pWidth * 0.85, -pLen * 0.78, -pWidth * 0.22, -pLen * 0.98);
      c.lineTo(0, -pLen * 0.84);
      c.lineTo(pWidth * 0.22, -pLen * 0.98);
      c.bezierCurveTo(pWidth * 0.85, -pLen * 0.78, pWidth * 0.65, -pLen * 0.25, 0, 0);
      c.closePath();
    };

    drawPetalPath(ctx);
    const grad = ctx.createRadialGradient(0, -pLen * 0.08, pLen * 0.03, 0, -pLen * 0.56, pLen * 0.96);
    const h = 342 + pinkShift;
    grad.addColorStop(0, `hsl(${h - 6}, 72%, ${Math.max(30, 38 + lightShift)}%)`);
    grad.addColorStop(0.24, `hsl(${h - 1}, 68%, ${Math.min(78, 66 + lightShift)}%)`);
    grad.addColorStop(0.64, `hsl(${h + 3}, 56%, ${Math.min(90, 82 + lightShift)}%)`);
    grad.addColorStop(1, `hsl(${h + 6}, 36%, ${Math.min(96, 92 + lightShift)}%)`);
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.strokeStyle = `hsla(${h - 6}, 54%, 52%, 0.24)`;
    ctx.lineWidth = Math.max(1, radius * 0.024);
    ctx.beginPath();
    ctx.moveTo(0, -pLen * 0.08);
    ctx.lineTo(-pWidth * 0.16, -pLen * 0.74);
    ctx.moveTo(0, -pLen * 0.08);
    ctx.lineTo(0, -pLen * 0.68);
    ctx.moveTo(0, -pLen * 0.08);
    ctx.lineTo(pWidth * 0.16, -pLen * 0.74);
    ctx.stroke();
    ctx.restore();

    drawPetalPath(hCtx);
    const hGrad = hCtx.createRadialGradient(0, -pLen * 0.1, 2, 0, -pLen * 0.55, pLen);
    hGrad.addColorStop(0, 'rgb(142, 165, 130)');
    hGrad.addColorStop(0.45, 'rgb(206, 245, 128)');
    hGrad.addColorStop(1, 'rgb(184, 250, 142)');
    hCtx.fillStyle = hGrad;
    hCtx.fill();
    hCtx.restore();
  }

  ctx.fillStyle = `hsl(${340 + pinkShift}, 68%, 24%)`;
  ctx.beginPath();
  ctx.arc(0, 0, radius * 0.17, 0, Math.PI * 2);
  ctx.fill();

  const stamenCount = 14;
  for (let s = 0; s < stamenCount; s++) {
    const sa = (s / stamenCount) * Math.PI * 2 + rng.range(-0.15, 0.15);
    const sl = radius * rng.range(0.22, 0.35);
    const sx = Math.cos(sa) * sl;
    const sy = Math.sin(sa) * sl;
    ctx.strokeStyle = 'rgba(205, 108, 136, 0.78)';
    ctx.lineWidth = Math.max(1, radius * 0.022);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(sx, sy);
    ctx.stroke();

    ctx.fillStyle = s % 3 === 0 ? '#ffda66' : '#efae38';
    ctx.beginPath();
    ctx.arc(sx, sy, Math.max(1.5, radius * 0.044), 0, Math.PI * 2);
    ctx.fill();
  }

  hCtx.fillStyle = 'rgb(245, 90, 150)';
  hCtx.beginPath();
  hCtx.arc(0, 0, radius * 0.17, 0, Math.PI * 2);
  hCtx.fill();

  ctx.restore();
  hCtx.restore();
}

function drawSakuraBudOnSprite(
  ctx: CanvasRenderingContext2D,
  hCtx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  sizePx: number,
  ang: number,
) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(ang);
  const g = ctx.createLinearGradient(0, 0, 0, -sizePx);
  g.addColorStop(0, '#6a2838');
  g.addColorStop(0.42, '#c85074');
  g.addColorStop(1, '#f9b8cd');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.bezierCurveTo(-sizePx * 0.42, -sizePx * 0.3, -sizePx * 0.36, -sizePx * 0.8, 0, -sizePx);
  ctx.bezierCurveTo(sizePx * 0.36, -sizePx * 0.8, sizePx * 0.42, -sizePx * 0.3, 0, 0);
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  hCtx.save();
  hCtx.translate(cx, cy);
  hCtx.rotate(ang);
  hCtx.fillStyle = 'rgb(210, 150, 140)';
  hCtx.beginPath();
  hCtx.ellipse(0, -sizePx * 0.5, sizePx * 0.34, sizePx * 0.5, 0, 0, Math.PI * 2);
  hCtx.fill();
  hCtx.restore();
}

function drawSakuraSpringLeaf(
  ctx: CanvasRenderingContext2D,
  hCtx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  len: number,
  ang: number,
) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(ang);
  const w = len * 0.38;
  const drawPath = (c: CanvasRenderingContext2D) => {
    c.beginPath();
    c.moveTo(0, 0);
    c.quadraticCurveTo(-w, -len * 0.45, 0, -len);
    c.quadraticCurveTo(w, -len * 0.45, 0, 0);
    c.closePath();
  };
  drawPath(ctx);
  const g = ctx.createLinearGradient(0, 0, 0, -len);
  g.addColorStop(0, '#6c482a');
  g.addColorStop(0.55, '#687e34');
  g.addColorStop(1, '#849a42');
  ctx.fillStyle = g;
  ctx.fill();
  ctx.restore();

  hCtx.save();
  hCtx.translate(cx, cy);
  hCtx.rotate(ang);
  drawPath(hCtx);
  hCtx.fillStyle = 'rgb(175, 200, 145)';
  hCtx.fill();
  hCtx.restore();
}

function buildSakuraBlossomTextures(maxAnisotropy: number, size: number) {
  const rng = new SeededRNG(7731);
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
  hCtx.fillStyle = 'rgb(112, 0, 130)';
  hCtx.fillRect(0, 0, size, size);

  const drawTwigs = (c: CanvasRenderingContext2D, stroke: string, lw: number) => {
    c.strokeStyle = stroke;
    c.lineCap = 'round';
    c.lineWidth = lw * scaleRatio;
    c.beginPath();
    c.moveTo(size * 0.5, size * 0.99);
    c.bezierCurveTo(size * 0.47, size * 0.72, size * 0.54, size * 0.45, size * 0.5, size * 0.2);
    c.stroke();

    const branches = [
      [0.49, 0.76, 0.25, 0.56],
      [0.51, 0.7, 0.76, 0.52],
      [0.51, 0.5, 0.27, 0.3],
      [0.52, 0.44, 0.74, 0.26],
    ];
    for (const [x0, y0, x1, y1] of branches) {
      c.lineWidth = lw * 0.6 * scaleRatio;
      c.beginPath();
      c.moveTo(size * x0, size * y0);
      c.quadraticCurveTo(size * ((x0 + x1) * 0.5), size * (y0 - 0.06), size * x1, size * y1);
      c.stroke();
    }
  };
  drawTwigs(ctx, '#381e20', 12);
  drawTwigs(hCtx, 'rgb(245, 0, 210)', 13);

  const leafBuds = [
    { x: 0.42, y: 0.74, len: 102, ang: -1.1 },
    { x: 0.58, y: 0.70, len: 96, ang: 1.05 },
    { x: 0.32, y: 0.44, len: 88, ang: -0.78 },
    { x: 0.69, y: 0.40, len: 90, ang: 0.82 },
    { x: 0.49, y: 0.31, len: 74, ang: -0.35 },
  ];
  for (const bd of leafBuds) {
    drawSakuraSpringLeaf(ctx, hCtx, bd.x * size, bd.y * size, bd.len * scaleRatio, bd.ang);
  }

  const closedBuds = [
    { x: 0.46, y: 0.85, sz: 58, ang: -0.6 },
    { x: 0.54, y: 0.81, sz: 54, ang: 0.65 },
    { x: 0.23, y: 0.57, sz: 48, ang: -0.95 },
    { x: 0.76, y: 0.53, sz: 48, ang: 0.9 },
    { x: 0.37, y: 0.26, sz: 44, ang: -0.55 },
  ];
  for (const cb of closedBuds) {
    drawSakuraBudOnSprite(ctx, hCtx, cb.x * size, cb.y * size, cb.sz * scaleRatio, cb.ang);
  }

  const flowerSpecs = [
    { x: 0.34, y: 0.73, r: 94, tilt: 0.84, pink: -4, light: -7 },
    { x: 0.66, y: 0.71, r: 96, tilt: 0.82, pink: -3, light: -6 },
    { x: 0.22, y: 0.54, r: 88, tilt: 0.78, pink: -2, light: -5 },
    { x: 0.78, y: 0.50, r: 90, tilt: 0.80, pink: -2, light: -5 },
    { x: 0.38, y: 0.32, r: 88, tilt: 0.84, pink: 0, light: -3 },
    { x: 0.64, y: 0.30, r: 86, tilt: 0.82, pink: 1, light: -3 },
    { x: 0.50, y: 0.17, r: 86, tilt: 0.85, pink: 2, light: 0 },
    { x: 0.48, y: 0.76, r: 100, tilt: 0.90, pink: 0, light: -2 },
    { x: 0.28, y: 0.62, r: 94, tilt: 0.90, pink: 2, light: -1 },
    { x: 0.72, y: 0.60, r: 96, tilt: 0.88, pink: 1, light: 0 },
    { x: 0.38, y: 0.48, r: 98, tilt: 0.94, pink: 3, light: 1 },
    { x: 0.62, y: 0.44, r: 96, tilt: 0.92, pink: 2, light: 1 },
    { x: 0.24, y: 0.34, r: 84, tilt: 0.84, pink: 4, light: 2 },
    { x: 0.76, y: 0.32, r: 82, tilt: 0.84, pink: 4, light: 3 },
    { x: 0.52, y: 0.60, r: 104, tilt: 0.96, pink: 3, light: 3 },
    { x: 0.36, y: 0.54, r: 94, tilt: 0.96, pink: 5, light: 4 },
    { x: 0.64, y: 0.54, r: 92, tilt: 0.95, pink: 4, light: 4 },
    { x: 0.48, y: 0.38, r: 100, tilt: 0.98, pink: 5, light: 5 },
    { x: 0.54, y: 0.24, r: 90, tilt: 0.94, pink: 6, light: 5 },
    { x: 0.44, y: 0.24, r: 86, tilt: 0.92, pink: 4, light: 5 },
  ];
  for (const fl of flowerSpecs) {
    drawSakuraFlower(
      ctx,
      hCtx,
      fl.x * size,
      fl.y * size,
      fl.r * scaleRatio,
      rng.range(0, Math.PI * 2),
      fl.tilt,
      fl.pink,
      fl.light,
      rng,
    );
  }

  const imgData = ctx.getImageData(0, 0, size, size);
  dilateAlphaBorders(imgData.data, size, 6);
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

  const normalBytes = buildNormalMapFromHeight(heightScalar, size, 4.6, false, false);

  return {
    sakuraBlossomAlbedo: configureTexture(new THREE.CanvasTexture(albedoCanvas), maxAnisotropy, true, false),
    sakuraBlossomNormal: configureTexture(new THREE.DataTexture(normalBytes, size, size), maxAnisotropy, false, false),
    sakuraBlossomTranslucency: configureTexture(
      new THREE.DataTexture(transBytes, size, size),
      maxAnisotropy,
      false,
      false,
    ),
  };
}

function buildSakuraSinglePetalTexture(maxAnisotropy: number, size: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.clearRect(0, 0, size, size);

  ctx.save();
  ctx.translate(size * 0.5, size * 0.94);
  const pLen = size * 0.88;
  const pWidth = size * 0.47;

  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.bezierCurveTo(-pWidth * 0.94, -pLen * 0.22, -pWidth * 1.14, -pLen * 0.78, -pWidth * 0.34, -pLen * 0.99);
  ctx.quadraticCurveTo(-pWidth * 0.14, -pLen * 1.0, 0, -pLen * 0.85);
  ctx.quadraticCurveTo(pWidth * 0.14, -pLen * 1.0, pWidth * 0.34, -pLen * 0.99);
  ctx.bezierCurveTo(pWidth * 1.14, -pLen * 0.78, pWidth * 0.94, -pLen * 0.22, 0, 0);
  ctx.closePath();

  const grad = ctx.createRadialGradient(0, -pLen * 0.08, pLen * 0.03, 0, -pLen * 0.54, pLen * 0.96);
  grad.addColorStop(0, 'hsl(340, 74%, 50%)');
  grad.addColorStop(0.28, 'hsl(344, 72%, 78%)');
  grad.addColorStop(0.72, 'hsl(347, 56%, 89%)');
  grad.addColorStop(1, 'hsl(350, 38%, 95%)');
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.strokeStyle = 'hsla(338, 68%, 58%, 0.34)';
  ctx.lineWidth = Math.max(1.4, (size / 512) * 2.8);
  const veins = [-0.44, -0.22, 0, 0.22, 0.44];
  for (const vx of veins) {
    ctx.beginPath();
    ctx.moveTo(0, -pLen * 0.06);
    ctx.quadraticCurveTo(pWidth * vx * 0.65, -pLen * 0.48, pWidth * vx * 0.82, -pLen * 0.84);
    ctx.stroke();
  }
  ctx.restore();

  const imgData = ctx.getImageData(0, 0, size, size);
  dilateAlphaBorders(imgData.data, size, 8);
  ctx.putImageData(imgData, 0, 0);

  return configureTexture(new THREE.CanvasTexture(canvas), maxAnisotropy, true, false);
}

export function createSakuraTextureSuite(maxAnisotropy: number, isSoftwareGl = false): SakuraTextureSuite {
  const texSize = isSoftwareGl ? 256 : 1024;
  const petalSize = isSoftwareGl ? 128 : 512;
  const bark = buildSakuraBarkTextures(maxAnisotropy, texSize);
  const blossoms = buildSakuraBlossomTextures(maxAnisotropy, texSize);
  const sakuraPetalAlbedo = buildSakuraSinglePetalTexture(maxAnisotropy, petalSize);
  return {
    ...bark,
    ...blossoms,
    sakuraPetalAlbedo,
    dispose: () => {
      bark.sakuraBarkAlbedo.dispose();
      bark.sakuraBarkNormal.dispose();
      bark.sakuraBarkRoughness.dispose();
      bark.sakuraBarkAo.dispose();
      blossoms.sakuraBlossomAlbedo.dispose();
      blossoms.sakuraBlossomNormal.dispose();
      blossoms.sakuraBlossomTranslucency.dispose();
      sakuraPetalAlbedo.dispose();
    },
  };
}

export async function createSakuraTextureSuiteAsync(
  maxAnisotropy: number,
  isSoftwareGl: boolean,
  yieldFn: () => Promise<void>,
): Promise<SakuraTextureSuite> {
  const texSize = isSoftwareGl ? 256 : 1024;
  const petalSize = isSoftwareGl ? 128 : 512;
  const bark = buildSakuraBarkTextures(maxAnisotropy, texSize);
  await yieldFn();
  const blossoms = buildSakuraBlossomTextures(maxAnisotropy, texSize);
  await yieldFn();
  const sakuraPetalAlbedo = buildSakuraSinglePetalTexture(maxAnisotropy, petalSize);
  await yieldFn();
  return {
    ...bark,
    ...blossoms,
    sakuraPetalAlbedo,
    dispose: () => {
      bark.sakuraBarkAlbedo.dispose();
      bark.sakuraBarkNormal.dispose();
      bark.sakuraBarkRoughness.dispose();
      bark.sakuraBarkAo.dispose();
      blossoms.sakuraBlossomAlbedo.dispose();
      blossoms.sakuraBlossomNormal.dispose();
      blossoms.sakuraBlossomTranslucency.dispose();
      sakuraPetalAlbedo.dispose();
    },
  };
}
