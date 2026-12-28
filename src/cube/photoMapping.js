// Exact mathematical mapping between 2 opposite isometric corner photos and
// the 54 URFDLB facelet indices.
//
// Standard Three.js right-handed axes: +X = R, -X = L, +Y = U, -Y = D, +Z = F, -Z = B
//
// Hexagon vertices in screen space (Y down):
//   C  = center corner nearest the camera
//   T  = 12 o'clock (top)
//   TR = 2 o'clock (top-right)
//   BR = 4 o'clock (bottom-right)
//   B  = 6 o'clock (bottom)
//   BL = 8 o'clock (bottom-left)
//   TL = 10 o'clock (top-left)
//
// Photo 1 looks at corner (+1, +1, +1):
//   Top diamond = U, Bottom-Left diamond = F, Bottom-Right diamond = R
//
// Photo 2 is obtained by flipping the cube straight top-over-bottom (180° around
// the horizontal screen axis k = (1, 0, -1)/sqrt(2), so R(x,y,z) = (-z, -y, -x)):
//   Top diamond = D, Bottom-Left diamond = L, Bottom-Right diamond = B
//
// Together, Photo 1 (27 stickers) and Photo 2 (27 stickers) cover all 54 stickers uniquely!

import { FACE_OFFSET } from './model.js';

export const VERTEX_KEYS = ['C', 'T', 'TR', 'BR', 'B', 'BL', 'TL'];

// Each face defines the 4 quad corners corresponding to URFDLB sticker reading order:
//   p00 = (row 0, col 0), p10 = (row 0, col 2), p11 = (row 2, col 2), p01 = (row 2, col 0)
export const PHOTO_FACE_QUADS = {
  1: [
    { face: 'U', label: 'Top (U)',          quad: ['T',  'TR', 'C',  'TL'] },
    { face: 'F', label: 'Front-Left (F)',   quad: ['TL', 'C',  'B',  'BL'] },
    { face: 'R', label: 'Front-Right (R)',  quad: ['C',  'TR', 'BR', 'B']  }
  ],
  2: [
    { face: 'D', label: 'Top (D)',          quad: ['TL', 'T',  'TR', 'C']  },
    { face: 'L', label: 'Front-Left (L)',   quad: ['B',  'BL', 'TL', 'C']  },
    { face: 'B', label: 'Front-Right (B)',  quad: ['BR', 'B',  'C',  'TR'] }
  ]
};

// Default normalized regular hexagon vertices centered in a canvas of size (width, height).
export function createDefaultHexVertices(width, height, scale = 0.34) {
  const cx = width / 2;
  const cy = height / 2;
  const r = Math.min(width, height) * scale;
  const cos30 = Math.sqrt(3) / 2;
  const sin30 = 0.5;

  return {
    C:  { x: cx,             y: cy },
    T:  { x: cx,             y: cy - r },
    TR: { x: cx + r * cos30, y: cy - r * sin30 },
    BR: { x: cx + r * cos30, y: cy + r * sin30 },
    B:  { x: cx,             y: cy + r },
    BL: { x: cx - r * cos30, y: cy + r * sin30 },
    TL: { x: cx - r * cos30, y: cy - r * sin30 }
  };
}

// Bilinear interpolation inside a quad (p00, p10, p11, p01) for (u, v) in [0, 1]^2.
// u runs from left (col 0) to right (col 2); v runs from top (row 0) to bottom (row 2).
export function bilerpQuad(p00, p10, p11, p01, u, v) {
  const topX = p00.x + (p10.x - p00.x) * u;
  const topY = p00.y + (p10.y - p00.y) * u;
  const botX = p01.x + (p11.x - p01.x) * u;
  const botY = p01.y + (p11.y - p01.y) * u;
  return {
    x: topX + (botX - topX) * v,
    y: topY + (botY - topY) * v
  };
}

// Returns all 27 sample points for Photo 1 or Photo 2:
// [{ face, row, col, index, x, y, radius, isCenter }, ...]
export function getPhotoSamplePoints(photoNumber, vertices) {
  const defs = PHOTO_FACE_QUADS[photoNumber];
  if (!defs) throw new Error(`Invalid photoNumber: ${photoNumber}`);

  // Estimate average edge length for sample patch radius
  const edgeLen = Math.hypot(vertices.T.x - vertices.C.x, vertices.T.y - vertices.C.y);
  const radius = Math.max(4, edgeLen * 0.085);

  const points = [];
  for (const def of defs) {
    const [k00, k10, k11, k01] = def.quad;
    const p00 = vertices[k00];
    const p10 = vertices[k10];
    const p11 = vertices[k11];
    const p01 = vertices[k01];
    const base = FACE_OFFSET[def.face];

    for (let row = 0; row < 3; row++) {
      for (let col = 0; col < 3; col++) {
        const u = (col + 0.5) / 3;
        const v = (row + 0.5) / 3;
        const pt = bilerpQuad(p00, p10, p11, p01, u, v);
        points.push({
          face: def.face,
          row,
          col,
          index: base + row * 3 + col,
          x: pt.x,
          y: pt.y,
          radius,
          isCenter: row === 1 && col === 1
        });
      }
    }
  }
  return points;
}

// Sample clean sticker RGB inside a circular patch centered at (x, y) on ImageData.
// Discards the darkest 25% of pixels (removes black gaps, shadows, and printed center logos like GAN!)
// and the brightest 10% (removes glossy window glare), then takes the median of the clean pixels.
export function samplePatchMedianRGB(imageData, x, y, radius = 6, { isCenter = false } = {}) {
  const { data, width, height } = imageData;
  const rInt = Math.max(3, Math.round(isCenter ? radius * 1.4 : radius));
  const cx = Math.round(x);
  const cy = Math.round(y);

  const pixels = [];
  const rSq = rInt * rInt;
  const yMin = Math.max(0, cy - rInt);
  const yMax = Math.min(height - 1, cy + rInt);
  const xMin = Math.max(0, cx - rInt);
  const xMax = Math.min(width - 1, cx + rInt);

  const step = rInt > 10 ? 2 : 1;
  for (let py = yMin; py <= yMax; py += step) {
    const dy = py - cy;
    for (let px = xMin; px <= xMax; px += step) {
      const dx = px - cx;
      if (dx * dx + dy * dy > rSq) continue;
      const idx = (py * width + px) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      pixels.push({ r, g, b, lum });
    }
  }

  if (pixels.length === 0) return [128, 128, 128];

  pixels.sort((a, b) => a.lum - b.lum);
  const lo = Math.floor(pixels.length * (isCenter ? 0.38 : 0.22));
  const hi = Math.max(lo + 1, Math.ceil(pixels.length * 0.9));
  const clean = pixels.slice(lo, hi);

  const rs = clean.map((p) => p.r).sort((a, b) => a - b);
  const gs = clean.map((p) => p.g).sort((a, b) => a - b);
  const bs = clean.map((p) => p.b).sort((a, b) => a - b);
  const mid = rs.length >> 1;
  return [rs[mid], gs[mid], bs[mid]];
}

// Extract all 27 sampled stickers from a canvas ImageData for Photo 1 or Photo 2.
export function samplePhotoStickers(imageData, photoNumber, vertices) {
  const points = getPhotoSamplePoints(photoNumber, vertices);
  return points.map((pt) => ({
    index: pt.index,
    face: pt.face,
    row: pt.row,
    col: pt.col,
    isCenter: pt.isCenter,
    rgb: samplePatchMedianRGB(imageData, pt.x, pt.y, pt.radius, { isCenter: pt.isCenter })
  }));
}

// Helper for verifying 3D projection: returns the exact 3D unit-cube point for URFDLB (face, row, col).
export function faceletTo3DPoint(face, row, col) {
  const u = -1 + ((col + 0.5) * 2) / 3;
  const v = -1 + ((row + 0.5) * 2) / 3;
  switch (face) {
    case 'U': return { x:  u, y:  1, z:  v };
    case 'D': return { x:  u, y: -1, z: -v };
    case 'F': return { x:  u, y: -v, z:  1 };
    case 'B': return { x: -u, y: -v, z: -1 };
    case 'R': return { x:  1, y: -v, z: -u };
    case 'L': return { x: -1, y: -v, z:  u };
    default: throw new Error(`Unknown face: ${face}`);
  }
}

// Isometric projection matching Photo 1 / Photo 2 camera viewpoints.
// Returns normalized screen coordinates (x right, y down).
export function projectIsoCorner(photoNumber, pt) {
  // Apply Photo 2 flip rotation R(x,y,z) = (-z, -y, -x) so the camera stays fixed at (+1,+1,+1).
  const p = photoNumber === 2
    ? { x: -pt.z, y: -pt.y, z: -pt.x }
    : pt;

  const invSqrt2 = 1 / Math.SQRT2;
  const invSqrt6 = 1 / Math.sqrt(6);

  // Camera right = (+1, 0, -1)/sqrt(2), camera up = (-1, +2, -1)/sqrt(6)
  const sx = (p.x - p.z) * invSqrt2;
  const sy = (-p.x + 2 * p.y - p.z) * invSqrt6;
  return { x: sx, y: -sy }; // screen Y down
}
