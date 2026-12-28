// Promise client for the Kociemba Web Worker solver.

export class SolverClient {
  constructor() {
    this.worker = null;
    this.reqId = 0;
    this.pending = new Map();
    this.statusListeners = new Set();
    this.status = 'idle';
  }

  onStatus(cb) {
    this.statusListeners.add(cb);
    cb(this.status);
    return () => this.statusListeners.delete(cb);
  }

  _setStatus(status) {
    this.status = status;
    for (const cb of this.statusListeners) cb(status);
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    this.worker = new Worker(new URL('./solver.worker.js', import.meta.url), {
      type: 'module'
    });
    this.worker.onmessage = (event) => {
      const msg = event.data || {};
      if (msg.type === 'status') {
        this._setStatus(msg.status);
        return;
      }
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      if (msg.type === 'error') {
        entry.reject(new Error(msg.error || 'Solver error'));
      } else {
        entry.resolve(msg);
      }
    };
    this.worker.onerror = (err) => {
      this._setStatus('error');
      for (const entry of this.pending.values()) {
        entry.reject(new Error(err.message || 'Solver worker failed'));
      }
      this.pending.clear();
    };
    return this.worker;
  }

  warmup() {
    const worker = this._ensureWorker();
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ type: 'init', id });
    });
  }

  solve(facelets) {
    const worker = this._ensureWorker();
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ type: 'solve', id, facelets });
    });
  }

  dispose() {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.pending.clear();
  }
}
