// Perceptual CIELAB color classification anchored on the 6 visible center stickers!
// Using the 6 centers from Photo 1 + Photo 2 as exact ground-truth anchors handles
// warm indoor lamps, cool daylight, and phone auto-exposure dramatically better than
// hard-coded RGB thresholds.

import { CENTER_INDEX, FACE_ORDER } from './model.js';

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

// Weighted Lab distance emphasizing chromaticity (a*, b*) over brightness (L*)
// so a shadowed Red/Blue still matches its brightly-lit counterpart across faces,
// while White vs Yellow still separates cleanly via b* chromaticity.
export function labDistance(a, b, lightnessWeight = 0.30) {
  const dL = (a[0] - b[0]) * lightnessWeight;
  const da = a[1] - b[1];
  const db = a[2] - b[2];
  return Math.sqrt(dL * dL + da * da + db * db);
}

// Per-face lighting normalization: brightens deeply shadowed stickers gently in linear RGB
// before Lab conversion so side faces away from a window stay distinguishable.
function normalizeStickerRGB(rgb) {
  const maxC = Math.max(rgb[0], rgb[1], rgb[2], 1);
  if (maxC >= 120) return rgb;
  const gain = Math.min(2.2, 145 / maxC);
  return [
    Math.min(255, rgb[0] * gain),
    Math.min(255, rgb[1] * gain),
    Math.min(255, rgb[2] * gain)
  ];
}

// Given 54 sampled stickers from Photo 1 + Photo 2 (array of { index, rgb }),
// classify every sticker into one of the 6 center faces ('U', 'R', 'F', 'D', 'L', 'B').
// Uses center-anchored assignment followed by a balanced min-cost refinement so each
// color naturally leans toward 9 stickers when lighting makes two shades borderline (e.g. red vs orange).
export function classifyAllStickers(samples) {
  const byIndex = new Map();
  for (const s of samples) {
    byIndex.set(s.index, s);
  }

  // Build 6 center anchor Lab vectors
  const anchors = {};
  const anchorHex = {};
  for (const f of FACE_ORDER) {
    const center = byIndex.get(CENTER_INDEX[f]);
    if (!center) {
      throw new Error(`Missing center sticker for face ${f}`);
    }
    anchors[f] = rgbToLab(normalizeStickerRGB(center.rgb));
    anchorHex[f] = rgbToHex(center.rgb);
  }

  // Compute distance matrix for the 48 non-center stickers
  const nonCenters = [];
  for (let i = 0; i < 54; i++) {
    if (FACE_ORDER.some((f) => CENTER_INDEX[f] === i)) continue;
    const sample = byIndex.get(i);
    if (!sample) throw new Error(`Missing sticker index ${i}`);
    const lab = rgbToLab(normalizeStickerRGB(sample.rgb));
    const dists = {};
    for (const f of FACE_ORDER) {
      dists[f] = labDistance(lab, anchors[f]);
    }
    nonCenters.push({ index: i, lab, dists });
  }

  // Greedy balanced assignment by confidence margin (2nd closest - closest).
  // Assigns the most unambiguous stickers first, filling each face up to 8 non-center slots!
  // This automatically fixes borderline Red/Orange or White/Yellow shadows without hiding genuine errors.
  const result = new Array(54);
  const used = {};
  for (const f of FACE_ORDER) {
    result[CENTER_INDEX[f]] = f;
    used[f] = 0;
  }

  const remaining = nonCenters.slice();
  const rawNearest = new Array(54);
  for (const f of FACE_ORDER) rawNearest[CENTER_INDEX[f]] = f;
  for (const item of nonCenters) {
    const sorted = FACE_ORDER.slice().sort((a, b) => item.dists[a] - item.dists[b]);
    rawNearest[item.index] = sorted[0];
  }

  while (remaining.length > 0) {
    let bestPick = -1;
    let bestMargin = -1;
    let bestFace = null;

    for (let k = 0; k < remaining.length; k++) {
      const item = remaining[k];
      const avail = FACE_ORDER.filter((f) => used[f] < 8);
      avail.sort((a, b) => item.dists[a] - item.dists[b]);
      const margin = avail.length > 1 ? item.dists[avail[1]] - item.dists[avail[0]] : Infinity;
      if (margin > bestMargin) {
        bestMargin = margin;
        bestPick = k;
        bestFace = avail[0];
      }
    }

    const picked = remaining.splice(bestPick, 1)[0];
    result[picked.index] = bestFace;
    used[bestFace]++;
  }

  // Compute average color per assigned face for realistic preview swatches
  const faceColorStats = {};
  for (const f of FACE_ORDER) {
    faceColorStats[f] = {
      name: guessColorName(anchors[f]),
      hex: anchorHex[f],
      int: parseInt(anchorHex[f].slice(1), 16)
    };
  }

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
