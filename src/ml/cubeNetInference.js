// Zero-dependency pure JavaScript Float32 inference engine for CubeNet-DSNT
// (7-keypoint Rubik's Cube corner detector trained in ml/train_cubenet.py).
//
// Runs identically in Node.js (for verification against PyTorch) and in a Browser Web Worker
// on iOS Safari / Android Chrome at ~15-30ms per frame with zero WASM/TF.js overhead.

export const VERTEX_ORDER = ['C', 'T', 'TR', 'BR', 'B', 'BL', 'TL'];

// IEEE-754 Float16 (uint16) -> Float32 conversion (universally supported across all Safari/JS engines)
export function decodeFloat16Buffer(arrayBuffer, byteOffset, length) {
  const u16 = new Uint16Array(arrayBuffer, byteOffset, length);
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const h = u16[i];
    const s = (h & 0x8000) ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x03ff;
    if (e === 0) {
      out[i] = s * Math.pow(2, -14) * (m / 1024);
    } else if (e === 31) {
      out[i] = m === 0 ? s * Infinity : NaN;
    } else {
      out[i] = s * Math.pow(2, e - 15) * (1 + m / 1024);
    }
  }
  return out;
}

function relu6(v) {
  return v <= 0 ? 0 : v >= 6 ? 6 : v;
}

function conv2d(input, inC, inH, inW, weight, bias, outC, kSize, stride, pad, groups, act) {
  const outH = Math.floor((inH + 2 * pad - kSize) / stride) + 1;
  const outW = Math.floor((inW + 2 * pad - kSize) / stride) + 1;
  const out = new Float32Array(outC * outH * outW);
  const useRelu6 = act === 'relu6';

  if (groups === inC && inC === outC && kSize === 3) {
    // Fast path: 3x3 depthwise convolution
    for (let c = 0; c < outC; c++) {
      const bVal = bias[c];
      const wOff = c * 9;
      const w0 = weight[wOff + 0], w1 = weight[wOff + 1], w2 = weight[wOff + 2];
      const w3 = weight[wOff + 3], w4 = weight[wOff + 4], w5 = weight[wOff + 5];
      const w6 = weight[wOff + 6], w7 = weight[wOff + 7], w8 = weight[wOff + 8];
      const inOff = c * inH * inW;
      const outOff = c * outH * outW;

      for (let oy = 0; oy < outH; oy++) {
        const iy = oy * stride - pad;
        const r0 = iy >= 0 && iy < inH ? inOff + iy * inW : -1;
        const r1 = iy + 1 >= 0 && iy + 1 < inH ? inOff + (iy + 1) * inW : -1;
        const r2 = iy + 2 >= 0 && iy + 2 < inH ? inOff + (iy + 2) * inW : -1;
        const oRow = outOff + oy * outW;

        for (let ox = 0; ox < outW; ox++) {
          const ix = ox * stride - pad;
          let sum = bVal;
          const x0 = ix >= 0 && ix < inW;
          const x1 = ix + 1 >= 0 && ix + 1 < inW;
          const x2 = ix + 2 >= 0 && ix + 2 < inW;

          if (r0 !== -1) {
            if (x0) sum += input[r0 + ix] * w0;
            if (x1) sum += input[r0 + ix + 1] * w1;
            if (x2) sum += input[r0 + ix + 2] * w2;
          }
          if (r1 !== -1) {
            if (x0) sum += input[r1 + ix] * w3;
            if (x1) sum += input[r1 + ix + 1] * w4;
            if (x2) sum += input[r1 + ix + 2] * w5;
          }
          if (r2 !== -1) {
            if (x0) sum += input[r2 + ix] * w6;
            if (x1) sum += input[r2 + ix + 1] * w7;
            if (x2) sum += input[r2 + ix + 2] * w8;
          }
          out[oRow + ox] = useRelu6 ? relu6(sum) : sum;
        }
      }
    }
    return { data: out, c: outC, h: outH, w: outW };
  }

  if (kSize === 1 && groups === 1 && stride === 1 && pad === 0) {
    // Fast path: 1x1 pointwise convolution
    const spatial = inH * inW;
    for (let oc = 0; oc < outC; oc++) {
      const bVal = bias[oc];
      const wRow = oc * inC;
      const oBase = oc * spatial;
      out.fill(bVal, oBase, oBase + spatial);

      for (let ic = 0; ic < inC; ic++) {
        const wVal = weight[wRow + ic];
        if (wVal === 0) continue;
        const iBase = ic * spatial;
        for (let s = 0; s < spatial; s++) {
          out[oBase + s] += input[iBase + s] * wVal;
        }
      }
      if (useRelu6) {
        for (let s = 0; s < spatial; s++) {
          const v = out[oBase + s];
          out[oBase + s] = v <= 0 ? 0 : v >= 6 ? 6 : v;
        }
      }
    }
    return { data: out, c: outC, h: outH, w: outW };
  }

  // General Conv2D (used by stem 3x3 stride 2)
  for (let oc = 0; oc < outC; oc++) {
    const bVal = bias[oc];
    const wOcBase = oc * inC * kSize * kSize;
    const oBase = oc * outH * outW;

    for (let oy = 0; oy < outH; oy++) {
      const iyBase = oy * stride - pad;
      const oRow = oBase + oy * outW;
      for (let ox = 0; ox < outW; ox++) {
        const ixBase = ox * stride - pad;
        let sum = bVal;
        for (let ic = 0; ic < inC; ic++) {
          const iBase = ic * inH * inW;
          const wIcBase = wOcBase + ic * kSize * kSize;
          for (let ky = 0; ky < kSize; ky++) {
            const iy = iyBase + ky;
            if (iy < 0 || iy >= inH) continue;
            const iRow = iBase + iy * inW;
            const wRow = wIcBase + ky * kSize;
            for (let kx = 0; kx < kSize; kx++) {
              const ix = ixBase + kx;
              if (ix < 0 || ix >= inW) continue;
              sum += input[iRow + ix] * weight[wRow + kx];
            }
          }
        }
        out[oRow + ox] = useRelu6 ? relu6(sum) : sum;
      }
    }
  }
  return { data: out, c: outC, h: outH, w: outW };
}

function addTensors(a, b) {
  const out = new Float32Array(a.data.length);
  for (let i = 0; i < out.length; i++) out[i] = a.data[i] + b.data[i];
  return { data: out, c: a.c, h: a.h, w: a.w };
}

function upsample2xNearest(t) {
  const outH = t.h * 2;
  const outW = t.w * 2;
  const out = new Float32Array(t.c * outH * outW);
  for (let c = 0; c < t.c; c++) {
    const iBase = c * t.h * t.w;
    const oBase = c * outH * outW;
    for (let y = 0; y < t.h; y++) {
      const iRow = iBase + y * t.w;
      const oRow0 = oBase + (y * 2) * outW;
      const oRow1 = oRow0 + outW;
      for (let x = 0; x < t.w; x++) {
        const v = t.data[iRow + x];
        const ox = x * 2;
        out[oRow0 + ox] = v;
        out[oRow0 + ox + 1] = v;
        out[oRow1 + ox] = v;
        out[oRow1 + ox + 1] = v;
      }
    }
  }
  return { data: out, c: t.c, h: outH, w: outW };
}

function linear(vec, weight, bias, outDim, act) {
  const inDim = vec.length;
  const out = new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let sum = bias[o];
    const row = o * inDim;
    for (let i = 0; i < inDim; i++) sum += vec[i] * weight[row + i];
    out[o] = act === 'relu' && sum < 0 ? 0 : sum;
  }
  return out;
}

export class CubeNetModel {
  constructor(manifest, weightBuffer) {
    this.imgSize = manifest.imgSize;
    this.hmSize = manifest.hmSize;
    this.numKeypoints = manifest.numKeypoints;
    this.layers = new Map();

    for (const l of manifest.layers) {
      this.layers.set(l.name, {
        ...l,
        w: decodeFloat16Buffer(weightBuffer, l.weight.offset, l.weight.length),
        b: decodeFloat16Buffer(weightBuffer, l.bias.offset, l.bias.length)
      });
    }

    // Precompute CoordConv X and Y planes in [-1, 1]
    const n = this.imgSize;
    this.coordX = new Float32Array(n * n);
    this.coordY = new Float32Array(n * n);
    for (let y = 0; y < n; y++) {
      const ny = (y / (n - 1)) * 2 - 1;
      for (let x = 0; x < n; x++) {
        const nx = (x / (n - 1)) * 2 - 1;
        this.coordX[y * n + x] = nx;
        this.coordY[y * n + x] = ny;
      }
    }
  }

  _conv(name, t) {
    const l = this.layers.get(name);
    const outC = l.weight.shape[0];
    const kSize = l.weight.shape[2];
    return conv2d(t.data, t.c, t.h, t.w, l.w, l.b, outC, kSize, l.stride, l.padding, l.groups, l.act);
  }

  _dsBlock(name, t, useRes) {
    const dw = this._conv(`${name}.dw`, t);
    const pw = this._conv(`${name}.pw`, dw);
    return useRes ? addTensors(pw, t) : pw;
  }

  // Run inference on a letterboxed 96x96 RGB buffer (Uint8Array / Uint8ClampedArray of length 96*96*3 or 96*96*4).
  // Returns { presence: 0..1, vertices: { C, T, TR, BR, B, BL, TL } in [0,1]^2, sharpness: 0..1 }
  predictLetterboxed(pixelData, channels = 4) {
    const n = this.imgSize;
    const plane = n * n;
    const inputData = new Float32Array(5 * plane);

    const inv1275 = 1 / 127.5;
    for (let i = 0; i < plane; i++) {
      const p = i * channels;
      inputData[i] = pixelData[p] * inv1275 - 1;
      inputData[plane + i] = pixelData[p + 1] * inv1275 - 1;
      inputData[2 * plane + i] = pixelData[p + 2] * inv1275 - 1;
    }
    inputData.set(this.coordX, 3 * plane);
    inputData.set(this.coordY, 4 * plane);

    let x = { data: inputData, c: 5, h: n, w: n };
    x = this._conv('stem', x);
    x = this._dsBlock('s1_a', x, false);
    const f24 = this._dsBlock('s2_a', this._dsBlock('s1_b', x, false), true);
    const f12 = this._dsBlock('s3_a', this._dsBlock('s2_b', f24, false), true);
    const f6 = this._dsBlock('s4_b', this._dsBlock('s4_a', this._dsBlock('s3_b', f12, false), true), true);

    // Presence head: Global Average Pool over f6
    const gap = new Float32Array(f6.c);
    const f6Spatial = f6.h * f6.w;
    for (let c = 0; c < f6.c; c++) {
      let s = 0;
      const base = c * f6Spatial;
      for (let i = 0; i < f6Spatial; i++) s += f6.data[base + i];
      gap[c] = s / f6Spatial;
    }
    const fc1 = this.layers.get('pres_fc1');
    const fc2 = this.layers.get('pres_fc2');
    const h1 = linear(gap, fc1.w, fc1.b, fc1.weight.shape[0], fc1.act);
    const logit = linear(h1, fc2.w, fc2.b, 1, 'none')[0];
    const presence = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, logit))));

    // FPN Decoder -> 24x24 heatmaps
    const u12 = addTensors(upsample2xNearest(this._conv('lat6', f6)), this._conv('lat12', f12));
    const d12 = this._dsBlock('dec12', u12, true);
    const u24 = addTensors(upsample2xNearest(this._conv('lat12_up', d12)), this._conv('lat24', f24));
    const d24 = this._dsBlock('dec24', u24, true);
    const hm = this._conv('hm_head', d24);

    // DSNT 2D Softmax -> continuous (x, y) in [0, 1]
    const hmSize = this.hmSize;
    const hmArea = hmSize * hmSize;
    const vertices = {};
    let peakSum = 0;

    for (let k = 0; k < this.numKeypoints; k++) {
      const base = k * hmArea;
      let maxV = -Infinity;
      for (let i = 0; i < hmArea; i++) {
        const v = hm.data[base + i];
        if (v > maxV) maxV = v;
      }
      let expSum = 0;
      let sumX = 0;
      let sumY = 0;
      let maxProb = 0;

      for (let y = 0; y < hmSize; y++) {
        const cy = (y + 0.5) / hmSize;
        const row = base + y * hmSize;
        for (let xIdx = 0; xIdx < hmSize; xIdx++) {
          const e = Math.exp(hm.data[row + xIdx] - maxV);
          expSum += e;
          sumX += e * ((xIdx + 0.5) / hmSize);
          sumY += e * cy;
          if (e > maxProb) maxProb = e;
        }
      }

      vertices[VERTEX_ORDER[k]] = {
        x: sumX / expSum,
        y: sumY / expSum
      };
      peakSum += maxProb / expSum;
    }

    return {
      presence,
      vertices,
      sharpness: peakSum / this.numKeypoints
    };
  }
}

// Compute letterbox geometry for mapping any (srcW x srcH) frame into (size x size) and back.
export function getLetterboxParams(srcW, srcH, size = 96) {
  const scale = size / Math.max(srcW, srcH, 1);
  const nw = Math.max(1, Math.round(srcW * scale));
  const nh = Math.max(1, Math.round(srcH * scale));
  const padX = Math.floor((size - nw) / 2);
  const padY = Math.floor((size - nh) / 2);
  return { scale, nw, nh, padX, padY, size };
}

// Convert normalized [0,1] letterbox vertices back into (srcW x srcH) coordinates.
export function unletterboxVertices(normVerts, srcW, srcH, size = 96) {
  const { scale, padX, padY } = getLetterboxParams(srcW, srcH, size);
  const out = {};
  for (const k of VERTEX_ORDER) {
    out[k] = {
      x: (normVerts[k].x * size - padX) / scale,
      y: (normVerts[k].y * size - padY) / scale
    };
  }
  return out;
}

// Geometric sanity check on predicted 7 vertices (C inside hexagon, non-collapsed area,
// and physically plausible 3D cube edge ratios so stretched background false-positives are rejected).
export function isValidCubeGeometry(verts, srcW, srcH) {
  const minDim = Math.min(srcW, srcH);
  const xs = VERTEX_ORDER.map((k) => verts[k].x);
  const ys = VERTEX_ORDER.map((k) => verts[k].y);
  const spanX = Math.max(...xs) - Math.min(...xs);
  const spanY = Math.max(...ys) - Math.min(...ys);
  if (spanX < minDim * 0.14 || spanY < minDim * 0.14) return false;
  if (spanX > srcW * 1.12 || spanY > srcH * 1.12) return false;

  // T must be above C above B; TL left of C left of TR; BL left of BR
  if (verts.T.y >= verts.C.y || verts.C.y >= verts.B.y) return false;
  if (verts.TL.x >= verts.TR.x || verts.BL.x >= verts.BR.x) return false;
  if (verts.TL.x >= verts.C.x || verts.C.x >= verts.TR.x) return false;

  // 3D perspective invariant: C->B is the frontmost vertical edge, so back vertical edges
  // TL->BL and TR->BR cannot be hugely longer than C->B (prevents stretched marble drift!)
  const eCB = Math.hypot(verts.C.x - verts.B.x, verts.C.y - verts.B.y);
  const eTLBL = Math.hypot(verts.TL.x - verts.BL.x, verts.TL.y - verts.BL.y);
  const eTRBR = Math.hypot(verts.TR.x - verts.BR.x, verts.TR.y - verts.BR.y);
  if (eCB < minDim * 0.05) return false;
  if (eTLBL > eCB * 1.52 || eTRBR > eCB * 1.52) return false;
  if (eTLBL < eCB * 0.35 || eTRBR < eCB * 0.35) return false;

  // Top face back edges cannot be wildly longer than front top edges
  const eCTL = Math.hypot(verts.C.x - verts.TL.x, verts.C.y - verts.TL.y);
  const eCTR = Math.hypot(verts.C.x - verts.TR.x, verts.C.y - verts.TR.y);
  const eTTL = Math.hypot(verts.T.x - verts.TL.x, verts.T.y - verts.TL.y);
  const eTTR = Math.hypot(verts.T.x - verts.TR.x, verts.T.y - verts.TR.y);
  if (eTTL > eCTR * 1.45 || eTTR > eCTL * 1.45) return false;
  return true;
}
