import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import Cube from 'cubejs';

import {
  SOLVED_STRING,
  CENTER_INDEX,
  applyMoveString,
  applySequence,
  validateCubeState,
  getDemoScramble,
  getYellowCrossPreset
} from '../src/cube/model.js';
import {
  createDefaultHexVertices,
  getPhotoSamplePoints,
  samplePatchMedianRGB,
  faceletTo3DPoint,
  projectIsoCorner,
  bilerpQuad
} from '../src/cube/photoMapping.js';
import {
  classifyAllStickers,
  analyzeFrameReadiness
} from '../src/cube/colorClassifier.js';
import {
  CubeNetModel,
  unletterboxVertices,
  isValidCubeGeometry
} from '../src/ml/cubeNetInference.js';

test('model.js single moves match cubejs identically on all 54 stickers', () => {
  const moves = [
    'U', "U'", 'U2',
    'R', "R'", 'R2',
    'F', "F'", 'F2',
    'D', "D'", 'D2',
    'L', "L'", 'L2',
    'B', "B'", 'B2'
  ];

  for (const m of moves) {
    const c = new Cube();
    c.move(m);
    const ours = applyMoveString(SOLVED_STRING, m);
    assert.equal(ours, c.asString(), `Mismatch on move ${m}`);
  }
});

test('model.js move sequences match cubejs identically', () => {
  const seq = ['R', 'U', "R'", "U'", 'F2', 'D', "L'", 'B', 'U2', "R'", 'F'];
  const c = new Cube();
  c.move(seq.join(' '));
  assert.equal(applySequence(SOLVED_STRING, seq), c.asString());
});

test('Photo 1 + Photo 2 sample points form an exact bijection over 0..53', () => {
  const verts = createDefaultHexVertices(600, 600, 0.34);
  const p1 = getPhotoSamplePoints(1, verts);
  const p2 = getPhotoSamplePoints(2, verts);

  assert.equal(p1.length, 27);
  assert.equal(p2.length, 27);

  const all = [...p1, ...p2];
  const indices = new Set(all.map((p) => p.index));
  assert.equal(indices.size, 54);
  for (let i = 0; i < 54; i++) {
    assert.ok(indices.has(i), `Missing facelet index ${i}`);
  }

  // Verify centers are at exact indices 4,13,22 (P1) and 4,13,22 (P2)
  assert.deepEqual(
    [p1[4].index, p1[13].index, p1[22].index],
    [CENTER_INDEX.U, CENTER_INDEX.F, CENTER_INDEX.R]
  );
  assert.deepEqual(
    [p2[4].index, p2[13].index, p2[22].index],
    [CENTER_INDEX.D, CENTER_INDEX.L, CENTER_INDEX.B]
  );
});

test('Photo 1 & Photo 2 bilinear quads match exact 3D isometric projections', () => {
  const size = 1000;
  const radius = size * 0.34;
  // In screen space, a unit cube corner (+1,+1,+1) projects to distance sqrt(2/3)*sqrt(2) = 2/sqrt(3)*sqrt(2)
  const sampleVertex = projectIsoCorner(1, { x: -1, y: 1, z: -1 }); // T vertex
  const isoScale = radius / Math.hypot(sampleVertex.x, sampleVertex.y);

  const verts = createDefaultHexVertices(size, size, 0.34);

  for (const photoNumber of [1, 2]) {
    const pts = getPhotoSamplePoints(photoNumber, verts);
    for (const pt of pts) {
      const p3d = faceletTo3DPoint(pt.face, pt.row, pt.col);
      const proj = projectIsoCorner(photoNumber, p3d);
      const expectedX = size / 2 + proj.x * isoScale;
      const expectedY = size / 2 + proj.y * isoScale;

      const err = Math.hypot(pt.x - expectedX, pt.y - expectedY);
      assert.ok(
        err < 0.01,
        `Photo ${photoNumber} ${pt.face}[${pt.row},${pt.col}] drifted by ${err.toFixed(4)}px`
      );
    }
  }
});

test('validateCubeState catches invalid states and accepts valid states', () => {
  assert.equal(validateCubeState(SOLVED_STRING).valid, true);
  assert.equal(validateCubeState(SOLVED_STRING).solved, true);

  const demo = getDemoScramble();
  assert.equal(validateCubeState(demo).valid, true);
  assert.equal(validateCubeState(demo).solved, false);

  // Wrong color count
  const badCount = 'R' + SOLVED_STRING.slice(1);
  assert.equal(validateCubeState(badCount).valid, false);

  // Single flipped edge (UF: 7 <-> 19)
  const flippedArr = SOLVED_STRING.split('');
  [flippedArr[7], flippedArr[19]] = [flippedArr[19], flippedArr[7]];
  assert.equal(validateCubeState(flippedArr.join('')).valid, false);

  // Single twisted corner (URF: 8 -> 9 -> 20 -> 8)
  const twistArr = SOLVED_STRING.split('');
  const tmp = twistArr[8];
  twistArr[8] = twistArr[9];
  twistArr[9] = twistArr[20];
  twistArr[20] = tmp;
  assert.equal(validateCubeState(twistArr.join('')).valid, false);

  // Parity swap: swap two edges (UF: 7,19 with UR: 5,10)
  const parityArr = SOLVED_STRING.split('');
  [parityArr[7], parityArr[5]] = [parityArr[5], parityArr[7]];
  [parityArr[19], parityArr[10]] = [parityArr[10], parityArr[19]];
  assert.equal(validateCubeState(parityArr.join('')).valid, false);
});

test('classifyAllStickers recovers exact state under warm tint & shadow variation', () => {
  const truePalette = {
    U: [248, 210, 12],  // Yellow
    D: [242, 244, 248], // White
    F: [215, 32, 54],   // Red
    B: [240, 120, 28],  // Orange
    R: [32, 92, 224],   // Blue
    L: [24, 158, 72]    // Green
  };

  const target = getDemoScramble();
  const samples = [];
  for (let i = 0; i < 54; i++) {
    const base = truePalette[target[i]];
    // Simulate slight warm tint & brightness variation per sticker
    const shade = 0.85 + ((i * 17) % 30) / 100;
    samples.push({
      index: i,
      rgb: [
        Math.min(255, Math.round(base[0] * shade + 8)),
        Math.min(255, Math.round(base[1] * shade + 3)),
        Math.min(255, Math.round(base[2] * shade * 0.92))
      ]
    });
  }

  const res = classifyAllStickers(samples);
  assert.equal(res.facelets, target);
  assert.equal(res.confidence, 1);
});

test('classifyAllStickers recovers heavily shadowed side faces (window on top)', () => {
  const truePalette = {
    U: [250, 218, 22],  // Bright Yellow top
    D: [244, 245, 248], // White
    F: [210, 32, 48],   // Shadowed Red front-left
    B: [240, 120, 28],  // Orange
    R: [28, 86, 225],   // Very dark shadowed Blue front-right
    L: [24, 158, 72]    // Green
  };

  const target = getDemoScramble();
  const faceShade = { U: 1.0, D: 0.9, F: 0.48, B: 0.72, R: 0.36, L: 0.58 };
  const samples = [];
  for (let i = 0; i < 54; i++) {
    const faceIdx = Math.floor(i / 9);
    const faceLetter = ['U', 'R', 'F', 'D', 'L', 'B'][faceIdx];
    const base = truePalette[target[i]];
    const shade = faceShade[faceLetter];
    samples.push({
      index: i,
      rgb: [
        Math.round(base[0] * shade),
        Math.round(base[1] * shade),
        Math.round(base[2] * shade)
      ]
    });
  }

  const res = classifyAllStickers(samples);
  assert.equal(res.facelets, target);
  // Canonical vivid display colors must be assigned uniquely across all 6 faces
  const colorNames = Object.values(res.faceColors).map((c) => c.name).sort();
  assert.deepEqual(colorNames, ['Blue', 'Green', 'Orange', 'Red', 'White', 'Yellow']);
  assert.equal(res.faceColors.U.hex, '#ffd500');
  assert.equal(res.faceColors.D.hex, '#f8fafc');
  assert.equal(res.faceColors.R.hex, '#2563eb');
});

test('classifyAllStickers maps warm-lit GAN cube centers to crisp canonical colors', () => {
  // Approximates the real uploaded photos: U=Yellow, F=Orange, R=Shadowed Blue, D=Warm White, L=Green, B=Red
  const photoPalette = {
    U: [232, 212, 72],
    F: [204, 100, 56],
    R: [36, 56, 86],
    D: [218, 190, 152],
    L: [110, 158, 74],
    B: [195, 76, 82]
  };
  const samples = [];
  const faces = ['U', 'R', 'F', 'D', 'L', 'B'];
  for (let fi = 0; fi < 6; fi++) {
    const rgb = photoPalette[faces[fi]];
    for (let s = 0; s < 9; s++) {
      samples.push({ index: fi * 9 + s, rgb });
    }
  }
  const res = classifyAllStickers(samples);
  assert.equal(res.faceColors.U.name, 'Yellow');
  assert.equal(res.faceColors.F.name, 'Orange');
  assert.equal(res.faceColors.R.name, 'Blue');
  assert.equal(res.faceColors.D.name, 'White');
  assert.equal(res.faceColors.L.name, 'Green');
  assert.equal(res.faceColors.B.name, 'Red');
  assert.equal(res.facelets, SOLVED_STRING);
});

test('analyzeFrameReadiness detects steady distinct cube and rejects duplicate P1 corner for P2', () => {
  const u = [245, 210, 15];
  const f = [215, 30, 50];
  const r = [30, 90, 225];
  const p1Frame = [
    ...Array(9).fill(u),
    ...Array(9).fill(f),
    ...Array(9).fill(r)
  ];

  // Same steady frame should be ready for Photo 1
  const ok1 = analyzeFrameReadiness(p1Frame, p1Frame, null);
  assert.equal(ok1.ready, true);

  // Same corner presented for Photo 2 must be rejected!
  const dupP2 = analyzeFrameReadiness(p1Frame, p1Frame, [u, f, r]);
  assert.equal(dupP2.ready, false);
  assert.equal(dupP2.oppositeOk, false);

  // Opposite corner (D, L, B) should pass for Photo 2!
  const d = [245, 245, 245];
  const l = [25, 160, 72];
  const b = [245, 120, 25];
  const p2Frame = [
    ...Array(9).fill(d),
    ...Array(9).fill(l),
    ...Array(9).fill(b)
  ];
  const ok2 = analyzeFrameReadiness(p2Frame, p2Frame, [u, f, r]);
  assert.equal(ok2.ready, true);
  assert.equal(ok2.oppositeOk, true);
});

test('Yellow Cross preset validates and solves cleanly to SOLVED_STRING', () => {
  const preset = getYellowCrossPreset();
  assert.equal(validateCubeState(preset.facelets).valid, true);
  assert.equal(preset.solution.length, 34);

  // Translate post-y moves (R -> B) to verify exact algebraic solution
  let cur = preset.facelets;
  let afterY = false;
  for (const m of preset.solution) {
    if (m === 'y') { afterY = true; continue; }
    const mapped = afterY && m[0] === 'R' ? 'B' + m.slice(1) : m;
    cur = applyMoveString(cur, mapped);
  }
  assert.equal(cur, SOLVED_STRING);
});

test('Kociemba solver solves demo scramble end-to-end', () => {
  Cube.initSolver();
  const demo = getDemoScramble();
  const cube = Cube.fromString(demo);
  const sol = cube.solve().trim().split(/\s+/).filter(Boolean);
  assert.ok(sol.length > 0 && sol.length <= 25, `Unexpected solution length ${sol.length}`);
  assert.equal(applySequence(demo, sol), SOLVED_STRING);
});

test('Projective homography maps perspective-tapered quad corners exactly', () => {
  const p00 = { x: 100, y: 80 };
  const p10 = { x: 300, y: 110 };
  const p11 = { x: 260, y: 290 };
  const p01 = { x: 130, y: 250 };
  for (const [u, v, exp] of [
    [0, 0, p00],
    [1, 0, p10],
    [1, 1, p11],
    [0, 1, p01]
  ]) {
    const pt = bilerpQuad(p00, p10, p11, p01, u, v);
    assert.ok(Math.hypot(pt.x - exp.x, pt.y - exp.y) < 1e-4);
  }
});

test('CubeNet-DSNT pure JS model loads FP16 weights and rejects blank frames', () => {
  const manifest = JSON.parse(fs.readFileSync('public/models/cubenet-v1.json', 'utf8'));
  const bin = fs.readFileSync('public/models/cubenet-v1.bin');
  const ab = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
  const net = new CubeNetModel(manifest, ab);

  // Blank gray frame should produce low cube presence probability
  const blank = new Uint8ClampedArray(96 * 96 * 4);
  blank.fill(120);
  const res = net.predictLetterboxed(blank, 4);
  assert.ok(Number.isFinite(res.presence));
  assert.ok(res.presence < 0.25, `Expected low presence on blank frame, got ${res.presence}`);

  const verts = unletterboxVertices(res.vertices, 360, 480, 96);
  assert.equal(typeof isValidCubeGeometry(verts, 360, 480), 'boolean');
});

test('samplePatchMedianRGB center ring bypasses bright blue GAN center logo on White sticker', () => {
  const w = 100, h = 100;
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const d = Math.hypot(x - 50, y - 50);
      const idx = (y * w + x) * 4;
      // Central blue GAN logo (r <= 11) surrounded by pure white plastic (r > 11)
      if (d <= 11) {
        data[idx] = 45; data[idx + 1] = 125; data[idx + 2] = 205; data[idx + 3] = 255;
      } else {
        data[idx] = 220; data[idx + 1] = 218; data[idx + 2] = 210; data[idx + 3] = 255;
      }
    }
  }
  const rgb = samplePatchMedianRGB({ data, width: w, height: h }, 50, 50, 15, { isCenter: true });
  assert.ok(rgb[0] > 200 && rgb[1] > 200 && rgb[2] > 195, `Expected pure white, got [${rgb}]`);
});

test('classifyAllStickers separates glared Blue vs White and dark shadowed Red vs Orange', () => {
  // Exact real-world iPhone lighting conditions from marble countertop scan:
  // U=White, R=Blue (shadowed), F=Red (shadowed), D=Yellow, L=Green, B=Orange
  const base = {
    U: [212, 203, 187],
    R: [24, 58, 108],
    F: [108, 30, 36],
    D: [217, 214, 15],
    L: [73, 109, 62],
    B: [154, 67, 41]
  };
  const target = getDemoScramble();
  const samples = [];
  for (let i = 0; i < 54; i++) {
    let rgb = base[target[i]].slice();
    // Inject glared Blue sticker (D[0,1]-style) and very dark Red / shaded Orange stickers
    if (i !== 4 && i !== 13 && i !== 22 && i !== 31 && i !== 40 && i !== 49) {
      if (target[i] === 'R' && i % 7 === 0) rgb = [134, 151, 162]; // glared Blue
      if (target[i] === 'F' && i % 5 === 0) rgb = [75, 3, 13];     // deep shadowed Red
      if (target[i] === 'B' && i % 5 === 0) rgb = [135, 70, 53];   // shaded Orange
    }
    samples.push({ index: i, rgb });
  }
  const res = classifyAllStickers(samples);
  assert.equal(res.facelets, target);
});

test('classifyAllStickers separates glared Orange F[1,0] from shadowed crimson Red F[1,2]', () => {
  // Exact user iPhone RGBs where white window glare washed out F[1,0] (Orange) & F[1,1] (Red)
  // while F[1,2] (Red) was in deep shadow. Specular-invariant HSV hue separates them cleanly!
  const base = {
    U: [204, 204, 196],
    R: [41, 57, 73],
    F: [115, 66, 62],
    D: [220, 212, 24],
    L: [41, 82, 48],
    B: [115, 52, 34]
  };
  const map = { W: 'U', B: 'R', R: 'F', Y: 'D', G: 'L', O: 'B' };
  const target = (
    'WWWWWWWWW' +
    'BBBGBGBYO' +
    'RRRORRYYR' +
    'GBYYYROYB' +
    'GGGBGBYGR' +
    'OOOOORYOG'
  ).split('').map((c) => map[c]).join('');

  const samples = [];
  for (let i = 0; i < 54; i++) {
    let rgb = base[target[i]].slice();
    if (i === 21) rgb = [147, 79, 68]; // F[1,0]: glared Orange on FRONT face
    if (i === 23) rgb = [87, 8, 13];   // F[1,2]: deep shadowed Red on FRONT face
    if (i === 50) rgb = [94, 0, 9];    // B[1,2]: deep shadowed Red on BACK face
    if (i === 28) rgb = [134, 151, 162]; // D[0,1]: glared Blue on BOT face
    samples.push({ index: i, rgb });
  }
  const res = classifyAllStickers(samples);
  assert.equal(res.facelets, target);
  assert.equal(validateCubeState(res.facelets).valid, true);
});
