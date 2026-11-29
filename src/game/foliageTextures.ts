import * as THREE from 'three';

export interface FoliageAtlasSet {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  translucencyMap: THREE.CanvasTexture;
  dispose: () => void;
}

export interface TerrainLayerPBR {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  heightMap: THREE.CanvasTexture;
  dispose: () => void;
}

export interface EnvironmentTextures {
  fernFrond: FoliageAtlasSet;
  meadow: TerrainLayerPBR;
  dirt: TerrainLayerPBR;
  cliffRock: TerrainLayerPBR;
  forestDuff: TerrainLayerPBR;
  dispose: () => void;
}

function makeCanvas(size: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  return [canvas, ctx];
}

function hash2(x: number, y: number, seed: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}

function periodicSmoothNoise(x: number, y: number, seed: number, period: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const wrap = (n: number) => ((n % period) + period) % period;
  const x0 = wrap(ix);
  const x1 = wrap(ix + 1);
  const y0 = wrap(iy);
  const y1 = wrap(iy + 1);
  const a = hash2(x0, y0, seed);
  const b = hash2(x1, y0, seed);
  const c = hash2(x0, y1, seed);
  const d = hash2(x1, y1, seed);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function periodicFbm(x: number, y: number, seed: number, octaves: number, basePeriod: number): number {
  let val = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    val += amp * periodicSmoothNoise(x * freq, y * freq, seed + i * 29, Math.round(basePeriod * freq));
    norm += amp;
    freq *= 2;
    amp *= 0.5;
  }
  return val / norm;
}

function periodicVoronoi(x: number, y: number, seed: number, period: number): [number, number, number] {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  let d1 = 9;
  let d2 = 9;
  let cellId = 0;
  const wrap = (n: number) => ((n % period) + period) % period;

  for (let oy = -1; oy <= 1; oy++) {
    for (let ox = -1; ox <= 1; ox++) {
      const cx = wrap(ix + ox);
      const cy = wrap(iy + oy);
      const px = ox + hash2(cx, cy, seed) - fx;
      const py = oy + hash2(cx, cy, seed + 19) - fy;
      const d = px * px + py * py;
      if (d < d1) {
        d2 = d1;
        d1 = d;
        cellId = hash2(cx, cy, seed + 71);
      } else if (d < d2) {
        d2 = d;
      }
    }
  }
  const sd1 = Math.sqrt(d1);
  const sd2 = Math.sqrt(d2);
  return [sd1, sd2 - sd1, cellId];
}

function configTex(
  canvas: HTMLCanvasElement,
  isColor: boolean,
  maxAniso: number,
  wrapMode: THREE.Wrapping = THREE.RepeatWrapping,
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = wrapMode;
  tex.wrapT = wrapMode;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = maxAniso;
  if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function buildNormalFromHeight(
  heightBuf: Float32Array,
  size: number,
  strength: number,
  tileable: boolean,
): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(size);
  const img = ctx.createImageData(size, size);
  const sample = (x: number, y: number) => {
    const sx = tileable ? ((x % size) + size) % size : Math.min(size - 1, Math.max(0, x));
    const sy = tileable ? ((y % size) + size) % size : Math.min(size - 1, Math.max(0, y));
    return heightBuf[sy * size + sx];
  };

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
      let nx = -dx;
      let ny = -dy;
      let nz = 1.0;
      const inv = 1 / Math.hypot(nx, ny, nz);
      nx *= inv;
      ny *= inv;
      nz *= inv;

      const idx = (y * size + x) * 4;
      img.data[idx] = Math.round((nx * 0.5 + 0.5) * 255);
      img.data[idx + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      img.data[idx + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

/**
 * Dilates RGB colors into transparent neighbors so mipmaps NEVER bleed black fringes
 * around alpha-tested foliage needles and fern leaflets.
 */
function dilateAlphaEdgeColors(ctx: CanvasRenderingContext2D, size: number, passes = 5): void {
  const img = ctx.getImageData(0, 0, size, size);
  const src = new Uint8ClampedArray(img.data);
  const dst = new Uint8ClampedArray(img.data);

  for (let pass = 0; pass < passes; pass++) {
    src.set(dst);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const idx = (y * size + x) * 4;
        if (src[idx + 3] > 20) continue;

        let rSum = 0;
        let gSum = 0;
        let bSum = 0;
        let count = 0;
        for (let oy = -1; oy <= 1; oy++) {
          const ny = y + oy;
          if (ny < 0 || ny >= size) continue;
          for (let ox = -1; ox <= 1; ox++) {
            const nx = x + ox;
            if (nx < 0 || nx >= size) continue;
            const nIdx = (ny * size + nx) * 4;
            if (src[nIdx + 3] > 20 || (pass > 0 && (src[nIdx] + src[nIdx + 1] + src[nIdx + 2] > 0))) {
              rSum += src[nIdx];
              gSum += src[nIdx + 1];
              bSum += src[nIdx + 2];
              count++;
            }
          }
        }
        if (count > 0) {
          dst[idx] = Math.round(rSum / count);
          dst[idx + 1] = Math.round(gSum / count);
          dst[idx + 2] = Math.round(bSum / count);
        }
      }
    }
  }

  // Restore original crisp alpha while keeping dilated RGB
  for (let i = 0; i < img.data.length; i += 4) {
    img.data[i] = dst[i];
    img.data[i + 1] = dst[i + 1];
    img.data[i + 2] = dst[i + 2];
  }
  ctx.putImageData(img, 0, 0);
}


/**
 * Generates an alpine woodland fern frond atlas (256x256) with pinnate leaflets.
 */
function generateFernFrondAtlas(size: number, maxAniso: number): FoliageAtlasSet {
  const [cCol, ctxCol] = makeCanvas(size);
  const [cRgh, ctxRgh] = makeCanvas(size);
  const [cTrn, ctxTrn] = makeCanvas(size);
  const [cHgt, ctxHgt] = makeCanvas(size);

  ctxCol.clearRect(0, 0, size, size);
  ctxRgh.fillStyle = 'rgb(165,165,165)';
  ctxRgh.fillRect(0, 0, size, size);
  ctxTrn.fillStyle = 'rgb(0,0,0)';
  ctxTrn.fillRect(0, 0, size, size);
  ctxHgt.fillStyle = 'rgb(0,0,0)';
  ctxHgt.fillRect(0, 0, size, size);

  const cx = size * 0.5;
  const y0 = size * 0.96;
  const y1 = size * 0.06;

  // Stem (rachis)
  ctxCol.strokeStyle = '#3d5e24';
  ctxCol.lineWidth = size * 0.018;
  ctxCol.lineCap = 'round';
  ctxCol.beginPath();
  ctxCol.moveTo(cx, y0);
  ctxCol.lineTo(cx, y1);
  ctxCol.stroke();

  const pairs = 15;
  for (let i = 0; i < pairs; i++) {
    const t = (i + 0.6) / (pairs + 0.5);
    const py = y0 + (y1 - y0) * t;
    const env = Math.sin(Math.pow(t, 0.72) * Math.PI);
    const pinnaLen = size * (0.08 + 0.34 * env);

    for (const side of [-1, 1]) {
      const ang = -Math.PI * 0.5 + side * (1.22 - t * 0.42);
      const ex = cx + Math.cos(ang) * pinnaLen;
      const ey = py + Math.sin(ang) * pinnaLen;

      // Draw scalloped fern leaflets along pinna
      const subLobes = Math.max(3, Math.round(env * 8));
      for (let s = 0; s < subLobes; s++) {
        const st = (s + 0.5) / subLobes;
        const lx = cx + (ex - cx) * st;
        const ly = py + (ey - py) * st;
        const lobeR = size * 0.026 * (1 - st * 0.55) * (0.65 + 0.45 * env);

        const gCol = Math.round(98 + t * 54 + st * 26);
        const rCol = Math.round(40 + t * 24 + st * 12);
        const bCol = Math.round(18 + (1 - t) * 10);

        ctxCol.fillStyle = `rgb(${rCol},${gCol},${bCol})`;
        ctxCol.beginPath();
        ctxCol.ellipse(lx, ly, lobeR * 1.4, lobeR * 0.72, ang + side * 0.5, 0, Math.PI * 2);
        ctxCol.fill();

        const tr = Math.round(165 + st * 75);
        ctxTrn.fillStyle = `rgb(${tr},${tr},${tr})`;
        ctxTrn.beginPath();
        ctxTrn.ellipse(lx, ly, lobeR * 1.35, lobeR * 0.7, ang + side * 0.5, 0, Math.PI * 2);
        ctxTrn.fill();

        const hv = Math.round(135 + (1 - st) * 70);
        ctxHgt.fillStyle = `rgb(${hv},${hv},${hv})`;
        ctxHgt.beginPath();
        ctxHgt.ellipse(lx, ly, lobeR * 1.4, lobeR * 0.72, ang + side * 0.5, 0, Math.PI * 2);
        ctxHgt.fill();
      }
    }
  }

  dilateAlphaEdgeColors(ctxCol, size, 5);

  const hData = ctxHgt.getImageData(0, 0, size, size).data;
  const hBuf = new Float32Array(size * size);
  for (let i = 0; i < size * size; i++) hBuf[i] = hData[i * 4] / 255;
  const cNrm = buildNormalFromHeight(hBuf, size, 2.8, false);

  const map = configTex(cCol, true, maxAniso, THREE.ClampToEdgeWrapping);
  const normalMap = configTex(cNrm, false, maxAniso, THREE.ClampToEdgeWrapping);
  const roughnessMap = configTex(cRgh, false, maxAniso, THREE.ClampToEdgeWrapping);
  const translucencyMap = configTex(cTrn, false, maxAniso, THREE.ClampToEdgeWrapping);

  return {
    map,
    normalMap,
    roughnessMap,
    translucencyMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
      translucencyMap.dispose();
    },
  };
}

function finalizeTerrainLayer(
  cCol: HTMLCanvasElement,
  cRgh: HTMLCanvasElement,
  heightBuf: Float32Array,
  size: number,
  normalStrength: number,
  maxAniso: number,
): TerrainLayerPBR {
  const [cHgt, ctxHgt] = makeCanvas(size);
  const imgH = ctxHgt.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    const v = Math.min(255, Math.max(0, Math.round(heightBuf[i] * 255)));
    imgH.data[i * 4] = v;
    imgH.data[i * 4 + 1] = v;
    imgH.data[i * 4 + 2] = v;
    imgH.data[i * 4 + 3] = 255;
  }
  ctxHgt.putImageData(imgH, 0, 0);
  const cNrm = buildNormalFromHeight(heightBuf, size, normalStrength, true);

  const map = configTex(cCol, true, maxAniso);
  const normalMap = configTex(cNrm, false, maxAniso);
  const roughnessMap = configTex(cRgh, false, maxAniso);
  const heightMap = configTex(cHgt, false, maxAniso);

  return {
    map,
    normalMap,
    roughnessMap,
    heightMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
      heightMap.dispose();
    },
  };
}

/**
 * 512x512 High-detail alpine meadow turf: interwoven micro grass blades, soil pockets, clover, dry thatch.
 */
function generateMeadowLayer(size: number, maxAniso: number): TerrainLayerPBR {
  const [cCol, ctxCol] = makeCanvas(size);
  const [cRgh, ctxRgh] = makeCanvas(size);
  const imgCol = ctxCol.createImageData(size, size);
  const imgRgh = ctxRgh.createImageData(size, size);
  const hBuf = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const nx = x / size;
      const ny = y / size;
      const idx = (y * size + x) * 4;

      const macro = periodicFbm(nx * 4, ny * 4, 19, 4, 4);
      const tuft = periodicFbm(nx * 16, ny * 16, 53, 3, 16);
      // Anisotropic grass blade micro-strokes in two crossed orientations
      const bladeA = periodicFbm(nx * 56, ny * 18, 97, 3, 56);
      const bladeB = periodicFbm(nx * 20, ny * 54, 131, 3, 54);
      const blade = Math.max(bladeA, bladeB * 0.92);

      const soilMask = Math.max(0, 0.34 - macro * 0.82 - tuft * 0.25) * 2.4;
      const dryMask = Math.max(0, tuft - 0.62) * 1.65;

      // Rich natural photographic emerald-olive meadow greens (clean, low-moire contrast)
      const gR = 36 + blade * 22 + dryMask * 38;
      const gG = 72 + macro * 20 + blade * 24 + dryMask * 14;
      const gB = 18 + blade * 8 + macro * 5;

      const sR = 54 + blade * 12;
      const sG = 42 + blade * 10;
      const sB = 26 + blade * 6;

      const sm = Math.min(0.65, soilMask * 0.72);
      imgCol.data[idx] = Math.min(255, Math.round(gR * (1 - sm) + sR * sm));
      imgCol.data[idx + 1] = Math.min(255, Math.round(gG * (1 - sm) + sG * sm));
      imgCol.data[idx + 2] = Math.min(255, Math.round(gB * (1 - sm) + sB * sm));
      imgCol.data[idx + 3] = 255;

      const hVal = Math.min(1, Math.max(0, (0.32 + blade * 0.44 + tuft * 0.14) * (1 - sm * 0.35)));
      hBuf[y * size + x] = hVal;

      const rgh = Math.round((0.86 + (1 - blade) * 0.10 + sm * 0.03) * 255);
      imgRgh.data[idx] = imgRgh.data[idx + 1] = imgRgh.data[idx + 2] = Math.min(255, rgh);
      imgRgh.data[idx + 3] = 255;
    }
  }
  ctxCol.putImageData(imgCol, 0, 0);
  ctxRgh.putImageData(imgRgh, 0, 0);

  return finalizeTerrainLayer(cCol, cRgh, hBuf, size, 2.75, maxAniso);
}

/**
 * 512x512 Compacted alpine clay & loam dirt trail with subtle muted river stones (no terrazzo noise).
 */
function generateDirtLayer(size: number, maxAniso: number): TerrainLayerPBR {
  const [cCol, ctxCol] = makeCanvas(size);
  const [cRgh, ctxRgh] = makeCanvas(size);
  const imgCol = ctxCol.createImageData(size, size);
  const imgRgh = ctxRgh.createImageData(size, size);
  const hBuf = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const nx = x / size;
      const ny = y / size;
      const idx = (y * size + x) * 4;

      const earth = periodicFbm(nx * 5, ny * 5, 223, 4, 5);
      const clay = periodicFbm(nx * 14, ny * 14, 241, 3, 14);
      const grit = periodicFbm(nx * 36, ny * 36, 269, 3, 36);
      const [vd1, vEdge, cellId] = periodicVoronoi(nx * 20, ny * 20, 313, 20);
      // Sparse natural earth-toned pebbles embedded in soil (only ~18% of cells)
      const pebbleMask = cellId > 0.80 ? Math.max(0, 1 - vd1 * 2.4) : 0;
      const pebbleEdge = Math.min(1, vEdge * 5.0);

      const pebbleHeight = pebbleMask * pebbleEdge * 0.34;
      const hVal = Math.min(1, Math.max(0, 0.28 + earth * 0.22 + clay * 0.2 + grit * 0.18 + pebbleHeight));
      hBuf[y * size + x] = hVal;

      const baseShade = 0.66 + earth * 0.26 + (clay - 0.5) * 0.20 + (grit - 0.5) * 0.16;
      let r = 108 * baseShade;
      let g = 79 * baseShade;
      let b = 50 * baseShade;

      if (pebbleMask > 0.06) {
        const pTone = 96 + cellId * 38;
        const mixP = Math.min(0.88, pebbleMask * 1.18);
        r = r * (1 - mixP) + pTone * mixP;
        g = g * (1 - mixP) + (pTone - 5) * mixP;
        b = b * (1 - mixP) + (pTone - 12) * mixP;
      }

      imgCol.data[idx] = Math.min(255, Math.max(0, Math.round(r)));
      imgCol.data[idx + 1] = Math.min(255, Math.max(0, Math.round(g)));
      imgCol.data[idx + 2] = Math.min(255, Math.max(0, Math.round(b)));
      imgCol.data[idx + 3] = 255;

      const rgh = Math.round((0.90 - pebbleMask * 0.18 + (1 - grit) * 0.06) * 255);
      imgRgh.data[idx] = imgRgh.data[idx + 1] = imgRgh.data[idx + 2] = Math.min(255, Math.max(145, rgh));
      imgRgh.data[idx + 3] = 255;
    }
  }
  ctxCol.putImageData(imgCol, 0, 0);
  ctxRgh.putImageData(imgRgh, 0, 0);

  return finalizeTerrainLayer(cCol, cRgh, hBuf, size, 2.75, maxAniso);
}

/**
 * 512x512 Stratified Alpine Granite: warped metamorphic layers, mineral veins, and fine crystalline grit (zero cellular grids).
 */
function generateCliffRockLayer(size: number, maxAniso: number): TerrainLayerPBR {
  const [cCol, ctxCol] = makeCanvas(size);
  const [cRgh, ctxRgh] = makeCanvas(size);
  const imgCol = ctxCol.createImageData(size, size);
  const imgRgh = ctxRgh.createImageData(size, size);
  const hBuf = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const nx = x / size;
      const ny = y / size;
      const idx = (y * size + x) * 4;

      const warpX = (periodicFbm(nx * 3, ny * 3, 401, 3, 3) - 0.5) * 0.20;
      const warpY = (periodicFbm(nx * 3, ny * 3, 419, 3, 3) - 0.5) * 0.20;

      // Tilted geological bedding & metamorphic striations (seamless periodic)
      const strataA = periodicFbm((nx + warpX * 0.85) * 3, (ny + warpY + nx * 0.25) * 9, 439, 4, 9);
      const strataB = periodicFbm((nx - warpY * 0.6) * 5, (ny + warpX * 0.7) * 16, 479, 3, 16);

      // Ridged natural tectonic micro-veins (organic, non-polygonal)
      const ridgeFieldA = Math.abs(periodicFbm((nx + warpX) * 4, (ny + warpY) * 4, 509, 3, 4) - 0.5) * 2.0;
      const ridgeFieldB = Math.abs(periodicFbm((nx - warpX * 0.7) * 8, (ny + warpY * 0.7) * 8, 541, 3, 8) - 0.5) * 2.0;
      const crackMask = Math.min(1, Math.max(0, Math.min(ridgeFieldA, ridgeFieldB * 1.15) * 3.8));

      const grit = periodicFbm(nx * 18, ny * 18, 521, 3, 18);
      const macroTone = periodicFbm(nx * 4, ny * 4, 547, 3, 4);

      const hVal = Math.min(
        1,
        Math.max(
          0,
          (0.32 + strataA * 0.34 + strataB * 0.18 + grit * 0.16) * (0.76 + 0.24 * crackMask),
        ),
      );
      hBuf[y * size + x] = hVal;

      const lum = (0.46 + hVal * 0.50) * (0.76 + 0.24 * crackMask);
      const warmShift = (macroTone - 0.5) * 16;
      imgCol.data[idx] = Math.min(255, Math.round((122 + warmShift) * lum));
      imgCol.data[idx + 1] = Math.min(255, Math.round((118 + warmShift * 0.62) * lum));
      imgCol.data[idx + 2] = Math.min(255, Math.round((122 - warmShift * 0.36) * lum));
      imgCol.data[idx + 3] = 255;

      const rgh = Math.round((0.83 + (1 - hVal) * 0.13) * 255);
      imgRgh.data[idx] = imgRgh.data[idx + 1] = imgRgh.data[idx + 2] = Math.min(255, Math.max(145, rgh));
      imgRgh.data[idx + 3] = 255;
    }
  }
  ctxCol.putImageData(imgCol, 0, 0);
  ctxRgh.putImageData(imgRgh, 0, 0);

  return finalizeTerrainLayer(cCol, cRgh, hBuf, size, 2.35, maxAniso);
}

/**
 * 512x512 Shaded Forest Floor Pine-Needle Humus & Deep Woodland Moss under conifer canopy.
 */
function generateForestDuffLayer(size: number, maxAniso: number): TerrainLayerPBR {
  const [cCol, ctxCol] = makeCanvas(size);
  const [cRgh, ctxRgh] = makeCanvas(size);
  const imgCol = ctxCol.createImageData(size, size);
  const imgRgh = ctxRgh.createImageData(size, size);
  const hBuf = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const nx = x / size;
      const ny = y / size;
      const idx = (y * size + x) * 4;

      const humus = periodicFbm(nx * 6, ny * 6, 607, 4, 6);
      const needleA = periodicFbm(nx * 44, ny * 14, 641, 3, 44);
      const needleB = periodicFbm(nx * 14, ny * 44, 677, 3, 44);
      const mossPatch = Math.max(0, periodicFbm(nx * 7, ny * 7, 709, 3, 7) - 0.44) * 2.1;
      const litter = Math.max(needleA, needleB);

      const hVal = Math.min(1, Math.max(0, 0.24 + humus * 0.26 + litter * 0.5));
      hBuf[y * size + x] = hVal;

      const dR = 54 + litter * 32;
      const dG = 38 + litter * 20;
      const dB = 20 + litter * 10;

      const mR = 28 + litter * 18;
      const mG = 58 + litter * 26;
      const mB = 18 + litter * 8;

      const mm = Math.min(1, mossPatch);
      imgCol.data[idx] = Math.min(255, Math.round(dR * (1 - mm) + mR * mm));
      imgCol.data[idx + 1] = Math.min(255, Math.round(dG * (1 - mm) + mG * mm));
      imgCol.data[idx + 2] = Math.min(255, Math.round(dB * (1 - mm) + mB * mm));
      imgCol.data[idx + 3] = 255;

      const rgh = Math.round((0.88 + (1 - litter) * 0.1) * 255);
      imgRgh.data[idx] = imgRgh.data[idx + 1] = imgRgh.data[idx + 2] = Math.min(255, rgh);
      imgRgh.data[idx + 3] = 255;
    }
  }
  ctxCol.putImageData(imgCol, 0, 0);
  ctxRgh.putImageData(imgRgh, 0, 0);

  return finalizeTerrainLayer(cCol, cRgh, hBuf, size, 2.75, maxAniso);
}

function finalizeEnvironmentTextures(
  fernFrond: FoliageAtlasSet,
  meadow: TerrainLayerPBR,
  dirt: TerrainLayerPBR,
  cliffRock: TerrainLayerPBR,
  forestDuff: TerrainLayerPBR,
): EnvironmentTextures {
  return {
    fernFrond,
    meadow,
    dirt,
    cliffRock,
    forestDuff,
    dispose: () => {
      fernFrond.dispose();
      meadow.dispose();
      dirt.dispose();
      cliffRock.dispose();
      forestDuff.dispose();
    },
  };
}

export function createEnvironmentTextures(
  renderer: THREE.WebGLRenderer,
  isSoftwareGl = false,
): EnvironmentTextures {
  const maxAniso = Math.min(16, renderer.capabilities.getMaxAnisotropy() || 1);
  const terrainSize = 512;
  const cliffSize = isSoftwareGl ? 512 : 1024;
  const fernFrond = generateFernFrondAtlas(isSoftwareGl ? 256 : 1024, maxAniso);
  const meadow = generateMeadowLayer(terrainSize, maxAniso);
  const dirt = generateDirtLayer(terrainSize, maxAniso);
  const cliffRock = generateCliffRockLayer(cliffSize, maxAniso);
  const forestDuff = generateForestDuffLayer(terrainSize, maxAniso);

  return finalizeEnvironmentTextures(
    fernFrond,
    meadow,
    dirt,
    cliffRock,
    forestDuff,
  );
}

export async function createEnvironmentTexturesAsync(
  renderer: THREE.WebGLRenderer,
  isSoftwareGl: boolean,
  yieldFn: () => Promise<void>,
): Promise<EnvironmentTextures> {
  const maxAniso = Math.min(16, renderer.capabilities.getMaxAnisotropy() || 1);
  const terrainSize = 512;
  const cliffSize = isSoftwareGl ? 512 : 1024;
  const fernFrond = generateFernFrondAtlas(isSoftwareGl ? 256 : 1024, maxAniso);
  await yieldFn();
  const meadow = generateMeadowLayer(terrainSize, maxAniso);
  await yieldFn();
  const dirt = generateDirtLayer(terrainSize, maxAniso);
  await yieldFn();
  const cliffRock = generateCliffRockLayer(cliffSize, maxAniso);
  await yieldFn();
  const forestDuff = generateForestDuffLayer(terrainSize, maxAniso);

  return finalizeEnvironmentTextures(
    fernFrond,
    meadow,
    dirt,
    cliffRock,
    forestDuff,
  );
}
