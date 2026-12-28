// Promise client for the CubeNet-DSNT Web Worker.
// Transfers 96x96 letterboxed RGBA frames cleanly with zero-copy ArrayBuffer transfer.

import { getLetterboxParams } from './cubeNetInference.js';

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

  // Detect cube 7 corners on any HTMLCanvasElement (or cropped video frame drawn onto canvas).
  async detectOnCanvas(srcCanvas) {
    if (this.busy || !this.lbCtx) return null;
    this.busy = true;
    try {
      const srcW = srcCanvas.width;
      const srcH = srcCanvas.height;
      const { nw, nh, padX, padY } = getLetterboxParams(srcW, srcH, 96);

      this.lbCtx.fillStyle = '#000';
      this.lbCtx.fillRect(0, 0, 96, 96);
      this.lbCtx.drawImage(srcCanvas, 0, 0, srcW, srcH, padX, padY, nw, nh);
      const imgData = this.lbCtx.getImageData(0, 0, 96, 96);
      const buf = imgData.data.buffer;

      const worker = this._ensureWorker();
      const id = ++this.reqId;
      return await new Promise((resolve, reject) => {
        this.pending.set(id, { resolve, reject });
        worker.postMessage(
          { type: 'detect', id, baseUrl: this.baseUrl, rgbaBuffer: buf, srcW, srcH },
          [buf]
        );
      });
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
