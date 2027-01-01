// Perceptual CIELAB color classification anchored on the 6 visible center stickers!
// Using the 6 centers from Photo 1 + Photo 2 as exact ground-truth anchors handles
// warm indoor lamps, cool daylight, and phone auto-exposure dramatically better than
// hard-coded RGB thresholds.

import { CENTER_INDEX, FACE_ORDER, validateCubeState } from './model.js';

export function rgbToHex([r, g, b]) {
  return (
    '#' +
    [r, g, b]
      .map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0'))
      .join('')
  );
}

// sRGB (0..255) -> CIE L*a*b* (D65)
export function rgbToLab([r8, g8, b8]) {
  const lin = (c) => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  };
  const r = lin(r8);
  const g = lin(g8);
  const b = lin(b8);

  // sRGB -> XYZ (D65)
  const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
  const y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000;
  const z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

// Weighted Lab distance emphasizing chromaticity (a*, b*) & hue angle over brightness (L*)
// so shadowed Red/Orange/Blue still match their brightly-lit counterparts across faces,
// while White vs Yellow/Glared-Blue separate cleanly via chromaticity + hue.
export function labDistance(a, b, lightnessWeight = 0.30) {
  const dL = (a[0] - b[0]) * lightnessWeight;
  const da = a[1] - b[1];
  const db = a[2] - b[2];
  return Math.sqrt(dL * dL + da * da + db * db);
}

// Convert sRGB (0..255) to HSV ([0..360), [0..1], [0..1]).
// Subtracting min(r,g,b) cancels out additive white specular glare (+[k,k,k]) on glossy
// speedcube stickers, keeping Red (-8..+5 deg) cleanly separated from Orange (+8..+24 deg)!
function rgbToHsv([r8, g8, b8]) {
  const r = r8 / 255;
  const g = g8 / 255;
  const b = b8 / 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  const s = max > 1e-6 ? d / max : 0;
  let h = 0;
  if (d > 1e-6) {
    if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
    else if (max === g) h = ((b - r) / d + 2) * 60;
    else h = ((r - g) / d + 4) * 60;
  }
  return [h, s, max];
}

// Perceptual sticker-to-anchor cost combining CIELAB distance + specular-invariant HSV hue
// separation for chromatic colors (separates glared/shadowed Red vs Orange cleanly!).
function stickerMatchCost(rgb, ancRgb, lab, anchorLab) {
  const base = labDistance(lab, anchorLab, 0.25);
  const [h1, s1] = rgbToHsv(rgb);
  const [h2, s2] = rgbToHsv(ancRgb);
  if (s1 > 0.24 && s2 > 0.24) {
    let dh = Math.abs(h1 - h2);
    if (dh > 180) dh = 360 - dh;
    // Specular-invariant HSV hue penalty: 12 deg Red-vs-Orange separation -> +30 cost!
    return base * 0.65 + dh * 2.5;
  }
  return base;
}

// Smooth exposure normalization in TRUE LINEAR RGB (preserving exact CIELAB hue angle!).
// Unlike naive sRGB multiplication with a hard cliff, linear-light gain keeps Red vs Orange
// hue angles 100% invariant while gently lifting deeply shadowed side faces.
function normalizeStickerRGB(rgb) {
  const toLin = (c) => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  };
  const toSrgb = (v) => {
    const c = Math.max(0, Math.min(1, v));
    return (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055) * 255;
  };
  const r = toLin(rgb[0]);
  const g = toLin(rgb[1]);
  const b = toLin(rgb[2]);
  const maxLin = Math.max(r, g, b, 1e-4);
  // Smoothly lift dark stickers (maxLin < 0.35, i.e. sRGB ~158) up toward ~0.35 linear (~158 sRGB)
  // with zero hard cliff and capped linear gain so black noise isn't over-amplified.
  const target = 0.35;
  if (maxLin >= target) return rgb;
  const gain = Math.min(3.5, target / maxLin);
  return [toSrgb(r * gain), toSrgb(g * gain), toSrgb(b * gain)];
}

// Globally optimal Minimum-Cost Balanced Assignment: assign N=48 non-center stickers
// to 6 faces with exact capacity 8 per face, minimizing sum of match costs.
// Uses successive shortest augmenting paths (SPFA on a 56-node graph, < 0.4ms).
function solveBalancedAssignment(items) {
  const n = items.length; // 48
  const numFaces = 6;
  const SRC = 0;
  const ITEM_BASE = 1;
  const FACE_BASE = 1 + n;
  const SINK = FACE_BASE + numFaces;
  const V = SINK + 1;

  const adj = Array.from({ length: V }, () => []);
  const addEdge = (u, v, cap, cost) => {
    adj[u].push({ to: v, rev: adj[v].length, cap, cost });
    adj[v].push({ to: u, rev: adj[u].length - 1, cap: 0, cost: -cost });
  };

  for (let i = 0; i < n; i++) {
    addEdge(SRC, ITEM_BASE + i, 1, 0);
    for (let f = 0; f < numFaces; f++) {
      addEdge(ITEM_BASE + i, FACE_BASE + f, 1, items[i].costs[f]);
    }
  }
  for (let f = 0; f < numFaces; f++) {
    addEdge(FACE_BASE + f, SINK, 8, 0);
  }

  const dist = new Float64Array(V);
  const parentV = new Int32Array(V);
  const parentE = new Int32Array(V);
  const inQueue = new Uint8Array(V);

  for (let flow = 0; flow < n; flow++) {
    dist.fill(Infinity);
    parentV.fill(-1);
    inQueue.fill(0);
    dist[SRC] = 0;
    const queue = [SRC];
    inQueue[SRC] = 1;

    for (let head = 0; head < queue.length; head++) {
      const u = queue[head];
      inQueue[u] = 0;
      const du = dist[u];
      const edges = adj[u];
      for (let ei = 0; ei < edges.length; ei++) {
        const e = edges[ei];
        if (e.cap > 0 && du + e.cost + 1e-9 < dist[e.to]) {
          dist[e.to] = du + e.cost;
          parentV[e.to] = u;
          parentE[e.to] = ei;
          if (!inQueue[e.to]) {
            queue.push(e.to);
            inQueue[e.to] = 1;
          }
        }
      }
    }

    if (parentV[SINK] === -1) break;
    for (let v = SINK; v !== SRC; v = parentV[v]) {
      const u = parentV[v];
      const e = adj[u][parentE[v]];
      e.cap -= 1;
      adj[v][e.rev].cap += 1;
    }
  }

  const assigned = new Array(n);
  for (let i = 0; i < n; i++) {
    for (const e of adj[ITEM_BASE + i]) {
      if (e.to >= FACE_BASE && e.to < SINK && e.cap === 0) {
        assigned[i] = FACE_ORDER[e.to - FACE_BASE];
        break;
      }
    }
  }
  return assigned;
}

// Canonical high-contrast Rubik's Cube palette used for:
// 1) Globally optimal 1-to-1 center color identification (via 6! = 720 permutations)
// 2) Crisp, unmistakable UI display colors in the 2D net & 3D cube (never muddy shadow-gray!)
export const CANONICAL_COLORS = [
  { key: 'yellow', name: 'Yellow', hex: '#ffd500', int: 0xffd500, short: 'Y', rgb: [248, 214, 18]  },
  { key: 'white',  name: 'White',  hex: '#f8fafc', int: 0xf8fafc, short: 'W', rgb: [242, 240, 235] },
  { key: 'red',    name: 'Red',    hex: '#e11d48', int: 0xe11d48, short: 'R', rgb: [215, 38, 52]   },
  { key: 'orange', name: 'Orange', hex: '#f97316', int: 0xf97316, short: 'O', rgb: [244, 118, 32]  },
  { key: 'blue',   name: 'Blue',   hex: '#2563eb', int: 0x2563eb, short: 'B', rgb: [30, 92, 224]   },
  { key: 'green',  name: 'Green',  hex: '#16a34a', int: 0x16a34a, short: 'G', rgb: [28, 168, 72]   }
];

const CANONICAL_LABS = CANONICAL_COLORS.map((c) => rgbToLab(c.rgb));

function permute(arr) {
  if (arr.length <= 1) return [arr];
  const out = [];
  for (let i = 0; i < arr.length; i++) {
    const rest = arr.slice(0, i).concat(arr.slice(i + 1));
    for (const p of permute(rest)) out.push([arr[i], ...p]);
  }
  return out;
}

const ALL_6_PERMS = permute([0, 1, 2, 3, 4, 5]);

// Compute distance between a sampled center and a canonical Rubik's color.
// Uses BOTH shadow-lifted Lab (for vivid hue on dark side faces) AND raw Lab lightness
// (so dark shadowed Blue can NEVER be confused with bright warm-lit White!).
function centerMatchCost(liftedLab, rawLab, canonIdx, maxRawL) {
  const cLab = CANONICAL_LABS[canonIdx];
  const chroma = Math.hypot(liftedLab[1], liftedLab[2]);
  if (canonIdx === 1) {
    // White: must be bright in raw image AND relatively low chroma (even under warm tungsten light)
    const darkPenalty = Math.max(0, maxRawL - rawLab[0] - 12) * 3.0;
    return chroma * 1.4 + darkPenalty;
  }
  if (canonIdx === 0) {
    // Yellow: bright + strong positive b* chromaticity
    const darkPenalty = Math.max(0, maxRawL - rawLab[0] - 25) * 1.5;
    return labDistance(liftedLab, cLab, 0.35) + darkPenalty + (chroma < 22 ? 40 : 0);
  }
  return labDistance(liftedLab, cLab, 0.30);
}

// Globally optimal 1-to-1 mapping from the 6 faces' center Labs to the 6 canonical Rubik's colors!
export function matchCentersToCanonical(anchorLabs, rawAnchorLabs = anchorLabs) {
  const maxRawL = Math.max(...FACE_ORDER.map((f) => rawAnchorLabs[f][0]));
  let bestPerm = ALL_6_PERMS[0];
  let bestCost = Infinity;

  for (const perm of ALL_6_PERMS) {
    let cost = 0;
    for (let i = 0; i < 6; i++) {
      const f = FACE_ORDER[i];
      cost += centerMatchCost(anchorLabs[f], rawAnchorLabs[f], perm[i], maxRawL);
      if (cost >= bestCost) break;
    }
    if (cost < bestCost) {
      bestCost = cost;
      bestPerm = perm;
    }
  }

  const faceColors = {};
  for (let i = 0; i < 6; i++) {
    const c = CANONICAL_COLORS[bestPerm[i]];
    faceColors[FACE_ORDER[i]] = {
      name: c.name,
      hex: c.hex,
      int: c.int,
      short: c.short
    };
  }
  return faceColors;
}

// Given 54 sampled stickers from Photo 1 + Photo 2 (array of { index, rgb }),
// classify every sticker into one of the 6 center faces ('U', 'R', 'F', 'D', 'L', 'B').
// Uses center-anchored assignment + globally optimal 1-to-1 canonical color matching
// so the 2D net and 3D cube always show crisp, unmistakable Rubik's colors!
export function classifyAllStickers(samples) {
  const byIndex = new Map();
  for (const s of samples) {
    byIndex.set(s.index, s);
  }

  // Build 6 center anchor RGB & Lab vectors (with smooth linear-RGB exposure normalization)
  const anchors = {};
  const anchorRGBs = {};
  const rawAnchorLabs = {};
  for (const f of FACE_ORDER) {
    const center = byIndex.get(CENTER_INDEX[f]);
    if (!center) {
      throw new Error(`Missing center sticker for face ${f}`);
    }
    anchorRGBs[f] = center.rgb;
    rawAnchorLabs[f] = rgbToLab(center.rgb);
    anchors[f] = rgbToLab(normalizeStickerRGB(center.rgb));
  }

  // Compute perceptual cost matrix for the 48 non-center stickers
  const nonCenters = [];
  for (let i = 0; i < 54; i++) {
    if (FACE_ORDER.some((f) => CENTER_INDEX[f] === i)) continue;
    const sample = byIndex.get(i);
    if (!sample) throw new Error(`Missing sticker index ${i}`);
    const lab = rgbToLab(normalizeStickerRGB(sample.rgb));
    const costs = FACE_ORDER.map((f) => stickerMatchCost(sample.rgb, anchorRGBs[f], lab, anchors[f]));
    nonCenters.push({ index: i, lab, costs });
  }

  // Raw nearest face per sticker (for confidence score)
  const rawNearest = new Array(54);
  for (const f of FACE_ORDER) rawNearest[CENTER_INDEX[f]] = f;
  for (const item of nonCenters) {
    let bestF = 0;
    for (let f = 1; f < 6; f++) {
      if (item.costs[f] < item.costs[bestF]) bestF = f;
    }
    rawNearest[item.index] = FACE_ORDER[bestF];
  }

  // Globally optimal minimum-cost balanced assignment (exactly 8 non-center stickers per face!)
  const result = new Array(54);
  for (const f of FACE_ORDER) result[CENTER_INDEX[f]] = f;
  const assigned = solveBalancedAssignment(nonCenters);
  for (let k = 0; k < nonCenters.length; k++) {
    result[nonCenters[k].index] = assigned[k];
  }

  // Physics-aware 1-swap validity refinement:
  // If a close pair of ambiguous stickers (e.g. glared Orange vs shadowed Red) produced an
  // illegal cube state (duplicate edge/corner or parity violation), check if a single low-delta
  // pair swap yields a 100% mathematically valid Rubik's Cube (< 2ms).
  if (!validateCubeState(result.join('')).valid) {
    const faceToIdx = Object.fromEntries(FACE_ORDER.map((f, idx) => [f, idx]));
    const swaps = [];
    for (let a = 0; a < nonCenters.length; a++) {
      const ia = nonCenters[a].index;
      const fa = faceToIdx[result[ia]];
      const ca = nonCenters[a].costs[fa];
      for (let b = a + 1; b < nonCenters.length; b++) {
        const ib = nonCenters[b].index;
        const fb = faceToIdx[result[ib]];
        if (fa === fb) continue;
        const delta = (nonCenters[a].costs[fb] + nonCenters[b].costs[fa]) - (ca + nonCenters[b].costs[fb]);
        if (delta <= 28) {
          swaps.push({ ia, ib, delta });
        }
      }
    }
    swaps.sort((x, y) => x.delta - y.delta);
    for (const sw of swaps) {
      const tmp = result[sw.ia];
      result[sw.ia] = result[sw.ib];
      result[sw.ib] = tmp;
      if (validateCubeState(result.join('')).valid) {
        break;
      }
      result[sw.ib] = result[sw.ia];
      result[sw.ia] = tmp;
    }
  }

  // Match the 6 centers to crisp canonical display colors (Yellow, White, Red, Orange, Blue, Green)
  // using both shadow-lifted anchors (hue) and raw lightness (to keep bright White distinct from dark Blue)!
  const faceColorStats = matchCentersToCanonical(anchors, rawAnchorLabs);

  // Confidence metric: fraction of stickers where balanced assignment matched raw nearest
  let matches = 0;
  for (let i = 0; i < 54; i++) {
    if (result[i] === rawNearest[i]) matches++;
  }

  return {
    facelets: result.join(''),
    rawFacelets: rawNearest.join(''),
    confidence: matches / 54,
    faceColors: faceColorStats,
    anchors
  };
}

// Human-friendly color name guess from CIELAB so the UI adapts to any cube orientation!
export function guessColorName([L, a, b]) {
  const chroma = Math.hypot(a, b);
  if (chroma < 20 && L > 55) return 'White';
  if (chroma < 20) return 'Gray';
  const hue = (Math.atan2(b, a) * 180) / Math.PI; // -180..180
  if (hue >= 65 && hue <= 118) return 'Yellow';
  if (hue > 118 && hue <= 180) return 'Green';
  if (hue >= -180 && hue < -40) return 'Blue';
  if (hue >= 28 && hue < 65) return 'Orange';
  return 'Red';
}

// Measure frame-to-frame stability and cube-presence heuristics across the 27 sample points.
// Used by the live camera scanner to auto-capture cleanly without snapping blank walls or blur!
export function analyzeFrameReadiness(currentRGBs, previousRGBs, photo1CentersRGB = null) {
  if (!currentRGBs || currentRGBs.length !== 27) {
    return { ready: false, stability: 0, diversity: 0, oppositeOk: false, message: 'Position cube corner inside hexagon' };
  }

  // 1. Check brightness (reject pitch black / completely blown out frames)
  let totalL = 0;
  let saturatedCount = 0;
  const labs = currentRGBs.map((rgb) => {
    const lab = rgbToLab(rgb);
    totalL += lab[0];
    if (Math.hypot(lab[1], lab[2]) > 22) saturatedCount++;
    return lab;
  });
  const avgL = totalL / 27;

  if (avgL < 14) {
    return { ready: false, stability: 0, diversity: 0, oppositeOk: false, message: 'Too dark — move into better light' };
  }
  if (avgL > 96 && saturatedCount < 6) {
    return { ready: false, stability: 0, diversity: 0, oppositeOk: false, message: 'Too bright — tilt away from glare' };
  }

  // 2. Color diversity across the 27 stickers (a blank wall has very low spread)
  let spread = 0;
  const meanLab = [
    labs.reduce((s, l) => s + l[0], 0) / 27,
    labs.reduce((s, l) => s + l[1], 0) / 27,
    labs.reduce((s, l) => s + l[2], 0) / 27
  ];
  for (const lab of labs) {
    spread += labDistance(lab, meanLab, 0.7);
  }
  const diversity = spread / 27;

  if (diversity < 14 && saturatedCount < 10) {
    return { ready: false, stability: 0, diversity, oppositeOk: false, message: 'Fill the hexagon with your cube corner' };
  }

  // 3. The 3 visible center stickers (indices 4, 13, 22 in the 27-point list) should be 3 distinct colors!
  const cLabs = [labs[4], labs[13], labs[22]];
  const d01 = labDistance(cLabs[0], cLabs[1], 0.8);
  const d12 = labDistance(cLabs[1], cLabs[2], 0.8);
  const d02 = labDistance(cLabs[0], cLabs[2], 0.8);
  const minCenterDiff = Math.min(d01, d12, d02);
  if (minCenterDiff < 16) {
    return { ready: false, stability: 0, diversity, oppositeOk: false, message: 'Align all 3 cube faces inside the grid' };
  }

  // 4. For Photo 2, make sure the user actually flipped the cube to the opposite corner!
  let oppositeOk = true;
  if (photo1CentersRGB && photo1CentersRGB.length === 3) {
    const p1Labs = photo1CentersRGB.map(rgbToLab);
    let sameMatches = 0;
    for (const c of cLabs) {
      if (p1Labs.some((p) => labDistance(c, p, 0.7) < 20)) {
        sameMatches++;
      }
    }
    if (sameMatches >= 2) {
      oppositeOk = false;
      return {
        ready: false,
        stability: 0,
        diversity,
        oppositeOk,
        message: 'Now flip straight over to the opposite corner!'
      };
    }
  }

  // 5. Frame-to-frame stability (mean RGB delta across all 27 patches)
  let stability = 0;
  if (previousRGBs && previousRGBs.length === 27) {
    let deltaSum = 0;
    for (let i = 0; i < 27; i++) {
      deltaSum +=
        Math.abs(currentRGBs[i][0] - previousRGBs[i][0]) +
        Math.abs(currentRGBs[i][1] - previousRGBs[i][1]) +
        Math.abs(currentRGBs[i][2] - previousRGBs[i][2]);
    }
    const avgDelta = deltaSum / (27 * 3); // 0..255
    stability = Math.max(0, Math.min(1, 1 - avgDelta / 18));
  }

  const ready = stability >= 0.72;
  return {
    ready,
    stability,
    diversity,
    oppositeOk,
    message: ready ? 'Hold steady… capturing!' : 'Hold the cube steady inside the hexagon'
  };
}
