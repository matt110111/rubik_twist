// Dedicated Web Worker running CubeNet-DSNT 7-keypoint detection off the main thread.

import { CubeNetModel, unletterboxVertices, isValidCubeGeometry } from './cubeNetInference.js';

let model = null;
let loadingPromise = null;

async function ensureModel(baseUrl) {
  if (model) return model;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const manifestRes = await fetch(`${baseUrl}models/cubenet-v1.json`);
    if (!manifestRes.ok) throw new Error(`Model manifest HTTP ${manifestRes.status}`);
    const manifest = await manifestRes.json();

    const binRes = await fetch(`${baseUrl}models/cubenet-v1.bin`);
    if (!binRes.ok) throw new Error(`Model weights HTTP ${binRes.status}`);
    const weightBuffer = await binRes.arrayBuffer();

    model = new CubeNetModel(manifest, weightBuffer);
    self.postMessage({ type: 'ready' });
    return model;
  })();

  return loadingPromise;
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  try {
    if (msg.type === 'init') {
      await ensureModel(msg.baseUrl);
      self.postMessage({ type: 'init-done', id: msg.id });
      return;
    }

    if (msg.type === 'detect') {
      const net = await ensureModel(msg.baseUrl);
      const t0 = performance.now();
      const pixels = new Uint8ClampedArray(msg.rgbaBuffer);
      const res = net.predictLetterboxed(pixels, 4);
      const vertices = unletterboxVertices(res.vertices, msg.srcW, msg.srcH, net.imgSize);
      const geomOk = isValidCubeGeometry(vertices, msg.srcW, msg.srcH);
      const ms = Math.round(performance.now() - t0);

      self.postMessage({
        type: 'result',
        id: msg.id,
        presence: res.presence,
        sharpness: res.sharpness,
        detected: res.presence >= 0.65 && geomOk,
        vertices,
        normVertices: res.vertices,
        ms
      });
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      id: msg.id,
      error: err instanceof Error ? err.message : String(err)
    });
  }
};
