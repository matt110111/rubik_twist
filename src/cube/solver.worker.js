// Dedicated Web Worker running Herbert Kociemba's Two-Phase Algorithm (cubejs).
// Keeps the mobile UI completely responsive during table initialization and solving.

import Cube from 'cubejs';

let initialized = false;

function ensureInitialized() {
  if (!initialized) {
    self.postMessage({ type: 'status', status: 'initializing' });
    Cube.initSolver();
    initialized = true;
    self.postMessage({ type: 'status', status: 'ready' });
  }
}

self.onmessage = (event) => {
  const { type, id, facelets } = event.data || {};
  try {
    if (type === 'init') {
      ensureInitialized();
      self.postMessage({ type: 'init-done', id });
      return;
    }

    if (type === 'solve') {
      ensureInitialized();
      const t0 = performance.now();
      const cube = Cube.fromString(facelets);
      if (cube.isSolved()) {
        self.postMessage({ type: 'solved', id, solution: '', moves: [], ms: 0 });
        return;
      }
      const solution = cube.solve();
      const moves = solution ? solution.trim().split(/\s+/).filter(Boolean) : [];
      const ms = Math.round(performance.now() - t0);
      self.postMessage({ type: 'solved', id, solution: solution.trim(), moves, ms });
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      id,
      error: err instanceof Error ? err.message : String(err)
    });
  }
};
