// Promise client for the CubeNet-DSNT Web Worker with Two-Stage Coarse-to-Fine Crop-Zoom!
// - Pass 1 (full frame): locates the cube anywhere in frame (even small ~20% countertop cubes).
// - Pass 2 (zoomed crop): crops a tight 1.52x square around the detected cube so it fills ~66%
//   of the 96x96 network input, eliminating busy background textures (like marble countertops)
//   and pinpointing all 7 corners with sub-pixel precision!
// - While tracking continuously, only Pass 2 runs (~20 ms/frame), falling back to Pass 1 if lost.

import { VERTEX_ORDER, getLetterboxParams, isValidCubeGeometry } from './cubeNetInference.js';

function computeSquareCropFromVertices(verts, srcW, srcH, padFactor = 1.55) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const k of VERTEX_ORDER) {
    const v = verts[k];
    if (v.x < minX) minX = v.x;
    if (v.x > maxX) maxX = v.x;
    if (v.y < minY) minY = v.y;
    if (v.y > maxY) maxY = v.y;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const span = Math.max(maxX - minX, maxY - minY);
  const side = Math.min(Math.max(span * padFactor, 64), Math.max(srcW, srcH) * 1.15);
  return {
    cropX: cx - side * 0.5,
    cropY: cy - side * 0.5,
    side
  };
}

export class CubeDetectorClient {
  constructor() {
    this.worker = null;
    this.reqId = 0;
    this.pending = new Map();
    this.ready = false;
    this.busy = false;
    this.lbCanvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;
    if (this.lbCanvas) {
      this.lbCanvas.width = 96;
      this.lbCanvas.height = 96;
      this.lbCtx = this.lbCanvas.getContext('2d', { willReadFrequently: true });
    }
    this.baseUrl = typeof window !== 'undefined'
      ? new URL('./', window.location.href).href
      : './';
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    this.worker = new Worker(new URL('./detector.worker.js', import.meta.url), {
      type: 'module'
    });
    this.worker.onmessage = (event) => {
      const msg = event.data || {};
      if (msg.type === 'ready') {
        this.ready = true;
        return;
      }
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      if (msg.type === 'error') {
        entry.reject(new Error(msg.error || 'Detector error'));
      } else {
        entry.resolve(msg);
      }
    };
    this.worker.onerror = (err) => {
      for (const entry of this.pending.values()) {
        entry.reject(new Error(err.message || 'Detector worker failed'));
      }
      this.pending.clear();
      this.busy = false;
    };
    return this.worker;
  }

  warmup() {
    const worker = this._ensureWorker();
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ type: 'init', id, baseUrl: this.baseUrl });
    });
  }

  _runWorker(rgbaBuffer, srcW, srcH) {
    const worker = this._ensureWorker();
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage(
        { type: 'detect', id, baseUrl: this.baseUrl, rgbaBuffer, srcW, srcH },
        [rgbaBuffer]
      );
    });
  }

  // Run Pass 1 on the full letterboxed canvas.
  async _detectFullFrame(srcCanvas) {
    const srcW = srcCanvas.width;
    const srcH = srcCanvas.height;
    const { nw, nh, padX, padY } = getLetterboxParams(srcW, srcH, 96);

    this.lbCtx.fillStyle = '#000';
    this.lbCtx.fillRect(0, 0, 96, 96);
    this.lbCtx.drawImage(srcCanvas, 0, 0, srcW, srcH, padX, padY, nw, nh);
    const imgData = this.lbCtx.getImageData(0, 0, 96, 96);
    return this._runWorker(imgData.data.buffer, srcW, srcH);
  }

  // Run Pass 2 on a tight square crop centered around candidate vertices.
  async _detectZoomedCrop(srcCanvas, seedVerts) {
    const srcW = srcCanvas.width;
    const srcH = srcCanvas.height;
    const { cropX, cropY, side } = computeSquareCropFromVertices(seedVerts, srcW, srcH, 1.55);

    this.lbCtx.fillStyle = '#000';
    this.lbCtx.fillRect(0, 0, 96, 96);

    // Intersect crop rectangle with source bounds so drawImage works cleanly on all browsers (incl. Safari!)
    const sx0 = Math.max(0, cropX);
    const sy0 = Math.max(0, cropY);
    const sx1 = Math.min(srcW, cropX + side);
    const sy1 = Math.min(srcH, cropY + side);
    if (sx1 - sx0 < 8 || sy1 - sy0 < 8) return null;

    const scale = 96 / side;
    const dx = (sx0 - cropX) * scale;
    const dy = (sy0 - cropY) * scale;
    const dw = (sx1 - sx0) * scale;
    const dh = (sy1 - sy0) * scale;
    this.lbCtx.drawImage(srcCanvas, sx0, sy0, sx1 - sx0, sy1 - sy0, dx, dy, dw, dh);

    const imgData = this.lbCtx.getImageData(0, 0, 96, 96);
    const raw = await this._runWorker(imgData.data.buffer, 96, 96);
    if (!raw || !raw.normVertices) return raw;

    // Map refined [0, 1] crop vertices back into full srcCanvas coordinates
    const vertices = {};
    for (const k of VERTEX_ORDER) {
      vertices[k] = {
        x: cropX + raw.normVertices[k].x * side,
        y: cropY + raw.normVertices[k].y * side
      };
    }
    const geomOk = isValidCubeGeometry(vertices, srcW, srcH);
    return {
      ...raw,
      vertices,
      detected: raw.presence >= 0.65 && geomOk,
      zoomed: true
    };
  }

  // Coarse-to-fine detection on any HTMLCanvasElement.
  // Pass prevVerts (in srcCanvas pixel coords) while tracking to stay fast (1 zoomed pass).
  async detectOnCanvas(srcCanvas, prevVerts = null) {
    if (this.busy || !this.lbCtx) return null;
    this.busy = true;
    try {
      // Fast tracking path: try tight zoomed crop around previous frame's cube first!
      if (prevVerts) {
        const refined = await this._detectZoomedCrop(srcCanvas, prevVerts);
        if (refined?.detected && refined.presence >= 0.70) {
          return refined;
        }
      }

      // Full-frame search (Pass 1)
      const coarse = await this._detectFullFrame(srcCanvas);
      if (!coarse?.detected) return coarse;

      // Immediately refine with Pass 2 zoomed crop when cube occupies < 65% of the frame!
      const xs = VERTEX_ORDER.map((k) => coarse.vertices[k].x);
      const ys = VERTEX_ORDER.map((k) => coarse.vertices[k].y);
      const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
      if (span < Math.min(srcCanvas.width, srcCanvas.height) * 0.72) {
        const refined = await this._detectZoomedCrop(srcCanvas, coarse.vertices);
        if (refined?.detected) return refined;
      }
      return coarse;
    } finally {
      this.busy = false;
    }
  }

  dispose() {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.pending.clear();
  }
}
