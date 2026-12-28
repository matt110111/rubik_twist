// Canonical 54-facelet URFDLB model, move descriptions, presets & full solvability validator.

export const FACE_ORDER = ['U', 'R', 'F', 'D', 'L', 'B'];

export const FACE_OFFSET = {
  U: 0,
  R: 9,
  F: 18,
  D: 27,
  L: 36,
  B: 45
};

export const CENTER_INDEX = {
  U: 4,
  R: 13,
  F: 22,
  D: 31,
  L: 40,
  B: 49
};

export const OPPOSITE_FACE = {
  U: 'D',
  D: 'U',
  F: 'B',
  B: 'F',
  R: 'L',
  L: 'R'
};

// Default display colors (matching the original 3D Yellow Cross viewer: U=Yellow, D=White, F=Red, B=Orange, R=Blue, L=Green)
export const FACE_COLOR_META = {
  U: { name: 'Yellow', hex: '#ffd500', int: 0xffd500, short: 'Y' },
  D: { name: 'White',  hex: '#f8fafc', int: 0xf8fafc, short: 'W' },
  F: { name: 'Red',    hex: '#e11d48', int: 0xe11d48, short: 'R' },
  B: { name: 'Orange', hex: '#f97316', int: 0xf97316, short: 'O' },
  R: { name: 'Blue',   hex: '#2563eb', int: 0x2563eb, short: 'B' },
  L: { name: 'Green',  hex: '#16a34a', int: 0x16a34a, short: 'G' }
};

export const SOLVED_STRING =
  'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';

export const MOVE_DESCRIPTIONS = {
  R:   'Turn Right face clockwise (away from you)',
  "R'":'Turn Right face counter-clockwise (toward you)',
  R2:  'Turn Right face 180° (half turn)',
  L:   'Turn Left face clockwise (toward you)',
  "L'":'Turn Left face counter-clockwise (away from you)',
  L2:  'Turn Left face 180° (half turn)',
  U:   'Turn Top face clockwise (to the left)',
  "U'":'Turn Top face counter-clockwise (to the right)',
  U2:  'Turn Top face 180° (half turn)',
  D:   'Turn Bottom face clockwise (to the right)',
  "D'":'Turn Bottom face counter-clockwise (to the left)',
  D2:  'Turn Bottom face 180° (half turn)',
  F:   'Turn Front face clockwise',
  "F'":'Turn Front face counter-clockwise',
  F2:  'Turn Front face 180° (half turn)',
  B:   'Turn Back face clockwise',
  "B'":'Turn Back face counter-clockwise',
  B2:  'Turn Back face 180° (half turn)',
  y:   'Rotate whole cube clockwise (viewed from top)',
  "y'":'Rotate whole cube counter-clockwise (viewed from top)'
};

export const INVERSE_MOVE = {
  R: "R'",  "R'": 'R',  R2: 'R2_REV', R2_REV: 'R2',
  L: "L'",  "L'": 'L',  L2: 'L2_REV', L2_REV: 'L2',
  U: "U'",  "U'": 'U',  U2: 'U2_REV', U2_REV: 'U2',
  D: "D'",  "D'": 'D',  D2: 'D2_REV', D2_REV: 'D2',
  F: "F'",  "F'": 'F',  F2: 'F2_REV', F2_REV: 'F2',
  B: "B'",  "B'": 'B',  B2: 'B2_REV', B2_REV: 'B2',
  y: "y'",  "y'": 'y'
};

// Standard Singmaster move permutations (clockwise 90°) for URFDLB 54-facelet arrays.
function rotateFaceCW(arr, offset) {
  const f = arr.slice(offset, offset + 9);
  arr[offset + 0] = f[6];
  arr[offset + 1] = f[3];
  arr[offset + 2] = f[0];
  arr[offset + 3] = f[7];
  arr[offset + 4] = f[4];
  arr[offset + 5] = f[1];
  arr[offset + 6] = f[8];
  arr[offset + 7] = f[5];
  arr[offset + 8] = f[2];
}

function cycle4(arr, a, b, c, d) {
  // arr[d] <- arr[c] <- arr[b] <- arr[a] <- old arr[d]
  const tmp = arr[d];
  arr[d] = arr[c];
  arr[c] = arr[b];
  arr[b] = arr[a];
  arr[a] = tmp;
}

const SINGLE_FACE_TURNS = {
  U(s) {
    rotateFaceCW(s, FACE_OFFSET.U);
    cycle4(s, 18, 36, 45, 9);   // F0 -> L0 -> B0 -> R0 -> F0
    cycle4(s, 19, 37, 46, 10);
    cycle4(s, 20, 38, 47, 11);
  },
  D(s) {
    rotateFaceCW(s, FACE_OFFSET.D);
    cycle4(s, 24, 15, 51, 42);  // F6 -> R6 -> B6 -> L6 -> F6
    cycle4(s, 25, 16, 52, 43);
    cycle4(s, 26, 17, 53, 44);
  },
  R(s) {
    rotateFaceCW(s, FACE_OFFSET.R);
    cycle4(s, 2, 51, 29, 20);   // U2 -> B6 -> D2 -> F2 -> U2
    cycle4(s, 5, 48, 32, 23);   // U5 -> B3 -> D5 -> F5 -> U5
    cycle4(s, 8, 45, 35, 26);   // U8 -> B0 -> D8 -> F8 -> U8
  },
  L(s) {
    rotateFaceCW(s, FACE_OFFSET.L);
    cycle4(s, 0, 18, 27, 53);   // U0 -> F0 -> D0 -> B8 -> U0
    cycle4(s, 3, 21, 30, 50);   // U3 -> F3 -> D3 -> B5 -> U3
    cycle4(s, 6, 24, 33, 47);   // U6 -> F6 -> D6 -> B2 -> U6
  },
  F(s) {
    rotateFaceCW(s, FACE_OFFSET.F);
    cycle4(s, 6, 9, 29, 44);    // U6 -> R0 -> D2 -> L8 -> U6
    cycle4(s, 7, 12, 28, 41);   // U7 -> R3 -> D1 -> L5 -> U7
    cycle4(s, 8, 15, 27, 38);   // U8 -> R6 -> D0 -> L2 -> U8
  },
  B(s) {
    rotateFaceCW(s, FACE_OFFSET.B);
    cycle4(s, 2, 36, 33, 17);   // U2 -> L0 -> D6 -> R8 -> U2
    cycle4(s, 1, 39, 34, 14);   // U1 -> L3 -> D7 -> R5 -> U1
    cycle4(s, 0, 42, 35, 11);   // U0 -> L6 -> D8 -> R2 -> U0
  }
};

export function applyMoveString(facelets, move) {
  const s = typeof facelets === 'string' ? facelets.split('') : facelets.slice();
  const face = move[0];
  const mod = move.slice(1);
  const fn = SINGLE_FACE_TURNS[face];
  if (!fn) throw new Error(`Unknown move: ${move}`);
  const times = mod === '2' ? 2 : mod === "'" ? 3 : 1;
  for (let i = 0; i < times; i++) fn(s);
  return s.join('');
}

export function applySequence(facelets, moves) {
  const list = typeof moves === 'string' ? parseMoveList(moves) : moves;
  let cur = typeof facelets === 'string' ? facelets : facelets.join('');
  for (const m of list) {
    cur = applyMoveString(cur, m);
  }
  return cur;
}

export function parseMoveList(alg) {
  return alg
    .trim()
    .split(/\s+/)
    .filter((tok) => tok && /^[URFDLB]['2]?$/.test(tok));
}

export function invertMoveList(moves) {
  return moves
    .slice()
    .reverse()
    .map((m) => {
      if (m.endsWith('2')) return m;
      if (m.endsWith("'")) return m[0];
      return `${m}'`;
    });
}

// Presets
export function getDemoScramble() {
  const scramble = ['R', 'U2', 'F', "D'", 'L', 'B2', "R'", 'U', "F'", 'L2', 'D', 'B', "U'"];
  return applySequence(SOLVED_STRING, scramble);
}

// Exact starting state from the original 3d_rubik_s_cube_yellow_cross_to_solved.html!
export function getYellowCrossPreset() {
  // Original sequence solved the cube in 34 moves (with a y rotation before Ua-perm).
  // Equivalent pure-face moves before y: replace y-frame (R->F, U->U) in Stage 3.
  const stage1 = ['R', 'U', "R'", 'U', 'R', 'U2', "R'"];
  const stage2 = ['R', 'U', "R'", "U'", "R'", 'F', 'R2', "U'", "R'", "U'", 'R', 'U', "R'", "F'", 'U2'];
  // After y rotation (clockwise viewed from top), old R is now F, old F is now L, old L is now B, old B is now R.
  // So a move in the post-y frame on R acts on original B!
  const stage3OrigFrame = ['B', "U'", 'B', 'U', 'B', 'U', 'B', "U'", "B'", "U'", 'B2'];
  const fullSolution = [...stage1, ...stage2, ...stage3OrigFrame];
  const inverse = invertMoveList(fullSolution);
  return {
    facelets: applySequence(SOLVED_STRING, inverse),
    solution: [...stage1, ...stage2, 'y', 'R', "U'", 'R', 'U', 'R', 'U', 'R', "U'", "R'", "U'", 'R2'],
    stages: [
      { title: '1. Yellow Top (Sune)', start: 0, end: 7, note: 'Makes top face solid Yellow.' },
      { title: '2. Corners (T-Perm + U2)', start: 7, end: 22, note: 'Solves all 4 top corners.' },
      { title: '3. Final Edges (y + Ua-Perm)', start: 22, end: 34, note: 'Cycles last 3 edges to solved!' }
    ]
  };
}

// Full mathematical solvability validator (counts, centers, corners, edges, parity)
const CORNER_FACELETS = [
  [8, 9, 20],   // URF
  [6, 18, 38],  // UFL
  [0, 36, 47],  // ULB
  [2, 45, 11],  // UBR
  [29, 26, 15], // DFR
  [27, 44, 24], // DLF
  [33, 53, 42], // DBL
  [35, 17, 51]  // DRB
];

const CORNER_COLORS = [
  ['U', 'R', 'F'],
  ['U', 'F', 'L'],
  ['U', 'L', 'B'],
  ['U', 'B', 'R'],
  ['D', 'F', 'R'],
  ['D', 'L', 'F'],
  ['D', 'B', 'L'],
  ['D', 'R', 'B']
];

const EDGE_FACELETS = [
  [5, 10],  // UR
  [7, 19],  // UF
  [3, 37],  // UL
  [1, 46],  // UB
  [32, 16], // DR
  [28, 25], // DF
  [30, 43], // DL
  [34, 52], // DB
  [23, 12], // FR
  [21, 41], // FL
  [50, 39], // BL
  [48, 14]  // BR
];

const EDGE_COLORS = [
  ['U', 'R'],
  ['U', 'F'],
  ['U', 'L'],
  ['U', 'B'],
  ['D', 'R'],
  ['D', 'F'],
  ['D', 'L'],
  ['D', 'B'],
  ['F', 'R'],
  ['F', 'L'],
  ['B', 'L'],
  ['B', 'R']
];

function permutationParity(perm) {
  let parity = 0;
  for (let i = perm.length - 1; i > 0; i--) {
    for (let j = i - 1; j >= 0; j--) {
      if (perm[j] > perm[i]) parity ^= 1;
    }
  }
  return parity;
}

export function countFacelets(facelets) {
  const counts = { U: 0, R: 0, F: 0, D: 0, L: 0, B: 0 };
  for (const ch of facelets) {
    if (ch in counts) counts[ch]++;
  }
  return counts;
}

export function validateCubeState(facelets, colorMeta = FACE_COLOR_META) {
  if (typeof facelets !== 'string' || facelets.length !== 54) {
    return { valid: false, error: 'Cube must have exactly 54 stickers.' };
  }

  // 1. Check centers
  const centers = FACE_ORDER.map((f) => facelets[CENTER_INDEX[f]]);
  if (new Set(centers).size !== 6) {
    return { valid: false, error: 'All 6 center stickers must be different colors.' };
  }

  // Normalize so each sticker maps to the face whose center has that sticker's letter
  const toCanonical = {};
  FACE_ORDER.forEach((f) => {
    toCanonical[facelets[CENTER_INDEX[f]]] = f;
  });

  // 2. Check counts
  const counts = countFacelets(facelets);
  const badCounts = FACE_ORDER.filter((f) => counts[f] !== 9);
  if (badCounts.length > 0) {
    const details = badCounts
      .map((f) => `${colorMeta[f]?.name ?? f}: ${counts[f]}`)
      .join(', ');
    return {
      valid: false,
      error: `Each color must appear exactly 9 times (${details}). Tap stickers to fix.`,
      counts
    };
  }

  const s = facelets.split('').map((ch) => toCanonical[ch]);

  // 3. Validate 8 corners + twist sum
  const cp = new Array(8).fill(-1);
  const co = new Array(8).fill(0);
  for (let i = 0; i < 8; i++) {
    const cols = CORNER_FACELETS[i].map((idx) => s[idx]);
    const ori = cols.findIndex((c) => c === 'U' || c === 'D');
    if (ori === -1) {
      return { valid: false, error: 'Impossible corner piece detected (missing Top/Bottom color).', counts };
    }
    const c1 = cols[(ori + 1) % 3];
    const c2 = cols[(ori + 2) % 3];
    let matched = -1;
    for (let j = 0; j < 8; j++) {
      if (c1 === CORNER_COLORS[j][1] && c2 === CORNER_COLORS[j][2] && cols[ori] === CORNER_COLORS[j][0]) {
        matched = j;
        break;
      }
    }
    if (matched === -1) {
      return { valid: false, error: 'A corner piece has an impossible color combination. Double-check the corners.', counts };
    }
    if (cp.includes(matched)) {
      return { valid: false, error: 'Duplicate corner piece detected. Double-check the corner stickers.', counts };
    }
    cp[i] = matched;
    co[i] = ori % 3;
  }

  const twistSum = co.reduce((a, b) => a + b, 0);
  if (twistSum % 3 !== 0) {
    return { valid: false, error: 'Corner twist error — one corner sticker looks misread. Double-check the corners.', counts };
  }

  // 4. Validate 12 edges + flip sum
  const ep = new Array(12).fill(-1);
  const eo = new Array(12).fill(0);
  for (let i = 0; i < 12; i++) {
    const [a, b] = EDGE_FACELETS[i].map((idx) => s[idx]);
    let matched = -1;
    let flip = 0;
    for (let j = 0; j < 12; j++) {
      if (a === EDGE_COLORS[j][0] && b === EDGE_COLORS[j][1]) {
        matched = j;
        flip = 0;
        break;
      }
      if (a === EDGE_COLORS[j][1] && b === EDGE_COLORS[j][0]) {
        matched = j;
        flip = 1;
        break;
      }
    }
    if (matched === -1) {
      return { valid: false, error: 'An edge piece has opposite colors (e.g., Yellow+White). Double-check the edges.', counts };
    }
    if (ep.includes(matched)) {
      return { valid: false, error: 'Duplicate edge piece detected. Double-check the edge stickers.', counts };
    }
    ep[i] = matched;
    eo[i] = flip;
  }

  const flipSum = eo.reduce((a, b) => a + b, 0);
  if (flipSum % 2 !== 0) {
    return { valid: false, error: 'Edge flip error — an edge sticker looks swapped or misread.', counts };
  }

  // 5. Parity
  if (permutationParity(cp) !== permutationParity(ep)) {
    return { valid: false, error: 'Parity error — two stickers look swapped (cannot be solved without twisting/swapping pieces).', counts };
  }

  return {
    valid: true,
    solved: s.join('') === SOLVED_STRING,
    counts
  };
}
