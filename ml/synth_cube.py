"""
Photorealistic procedural 3D Rubik's Cube synthetic data generator for CubeNet-DSNT.

Generates realistic training/validation images (96x96 letterboxed RGB) with exact
perspective-projected ground-truth coordinates for the 7 visible corner vertices:
  [C, T, TR, BR, B, BL, TL]
matching src/cube/photoMapping.js identically.
"""

import math
import numpy as np
import cv2


# 3D coordinates of the 7 visible vertices for the standard (+1, +1, +1) corner view:
# +X = Right, +Y = Up, +Z = Front
VERTICES_3D = np.array([
    [ 1.0,  1.0,  1.0],  # 0: C  (frontmost interior corner)
    [-1.0,  1.0, -1.0],  # 1: T  (12 o'clock top/back corner)
    [ 1.0,  1.0, -1.0],  # 2: TR (2 o'clock)
    [ 1.0, -1.0, -1.0],  # 3: BR (4 o'clock)
    [ 1.0, -1.0,  1.0],  # 4: B  (6 o'clock bottom corner)
    [-1.0, -1.0,  1.0],  # 5: BL (8 o'clock)
    [-1.0,  1.0,  1.0],  # 6: TL (10 o'clock)
], dtype=np.float32)

# Face definitions in 3D: (origin corner p00, u-axis dir, v-axis dir, outward normal)
FACE_SPECS_3D = [
    # U (+Y): p00 = T (-1,1,-1), u -> +X (TR), v -> +Z (TL)
    (np.array([-1.,  1., -1.]), np.array([ 2.,  0.,  0.]), np.array([ 0.,  0.,  2.]), np.array([ 0.,  1.,  0.])),
    # F (+Z): p00 = TL (-1,1,1), u -> +X (C), v -> -Y (BL)
    (np.array([-1.,  1.,  1.]), np.array([ 2.,  0.,  0.]), np.array([ 0., -2.,  0.]), np.array([ 0.,  0.,  1.])),
    # R (+X): p00 = C (1,1,1), u -> -Z (TR), v -> -Y (B)
    (np.array([ 1.,  1.,  1.]), np.array([ 0.,  0., -2.]), np.array([ 0., -2.,  0.]), np.array([ 1.,  0.,  0.])),
]

# Base Rubik's palettes (RGB 0..255): bright speedcube, classic Rubik's, pastel GAN-like
BASE_PALETTES = [
    # Vivid speedcube / GAN stickerless
    np.array([
        [248, 224,  48],  # Yellow
        [242, 240, 236],  # White
        [232,  48,  68],  # Red
        [248, 118,  34],  # Orange
        [ 38, 102, 222],  # Blue
        [ 52, 186,  72],  # Green
    ], dtype=np.float32),
    # Classic deeper Rubik's
    np.array([
        [240, 206,  14],
        [235, 235, 232],
        [192,  26,  38],
        [236,  98,  20],
        [ 22,  68, 186],
        [ 18, 142,  60],
    ], dtype=np.float32),
    # Soft matte / warm stickerless
    np.array([
        [238, 218,  76],
        [236, 224, 206],
        [212,  64,  80],
        [234, 118,  54],
        [ 52,  96, 178],
        [ 92, 172,  82],
    ], dtype=np.float32),
]


def _make_camera_matrix(rng, img_w, img_h):
    """Build a realistic pinhole camera looking near the (+1,+1,+1) corner."""
    # Yaw around +Y: 45 deg = symmetric corner view; allow 20..70 deg
    yaw = math.radians(rng.uniform(22.0, 68.0))
    # Pitch (elevation): 16..52 deg (covers tabletop & hand-held phone angles)
    pitch = math.radians(rng.uniform(16.0, 52.0))
    # Camera roll: -18..+18 deg
    roll = math.radians(rng.uniform(-18.0, 18.0))
    # Phone FOV: 34..74 deg
    fov_deg = rng.uniform(34.0, 74.0)
    # Distance controls cube size in frame (35%..85% of min dimension)
    dist = rng.uniform(3.2, 6.8)

    cam_pos = np.array([
        dist * math.cos(pitch) * math.sin(yaw),
        dist * math.sin(pitch),
        dist * math.cos(pitch) * math.cos(yaw),
    ], dtype=np.float32)

    # Slight off-center target shift so cube isn't always dead center
    max_shift = dist * math.tan(math.radians(fov_deg * 0.5)) * 0.34
    target = np.array([
        rng.uniform(-max_shift, max_shift) * 0.7,
        rng.uniform(-max_shift, max_shift) * 0.7,
        rng.uniform(-max_shift, max_shift) * 0.5,
    ], dtype=np.float32)

    forward = target - cam_pos
    forward /= np.linalg.norm(forward) + 1e-8

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right) + 1e-8
    up = np.cross(right, forward)

    # Apply camera roll around forward axis
    cr, sr = math.cos(roll), math.sin(roll)
    right_r = right * cr + up * sr
    up_r = -right * sr + up * cr

    # Camera rotation matrix (world -> cam: x right, y down, z forward)
    R = np.stack([right_r, -up_r, forward], axis=0)
    f = (min(img_w, img_h) * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    cx = img_w * 0.5 + rng.uniform(-0.14, 0.14) * img_w
    cy = img_h * 0.5 + rng.uniform(-0.14, 0.14) * img_h
    return cam_pos, R, f, cx, cy


def _project_points(pts3d, cam_pos, R, f, cx, cy):
    rel = (pts3d - cam_pos[None, :]) @ R.T
    z = np.maximum(rel[:, 2], 0.1)
    u = cx + f * (rel[:, 0] / z)
    v = cy + f * (rel[:, 1] / z)
    return np.stack([u, v], axis=-1), z


def _generate_background(rng, w, h):
    """Generate diverse indoor tabletop / wall / window-blinds / cluttered backgrounds."""
    bg = np.zeros((h, w, 3), dtype=np.float32)

    # Base vertical gradient (room wall + table surface)
    horizon = int(h * rng.uniform(0.22, 0.62))
    wall_col1 = rng.uniform(45, 225, size=3)
    wall_col2 = np.clip(wall_col1 + rng.uniform(-45, 45, size=3), 15, 245)
    # Table tends to be darker wood, white desk, gray, or textured surface
    table_style = rng.integers(0, 4)
    if table_style == 0:  # Dark wood table (like user's photo!)
        table_col1 = np.array([rng.uniform(25, 75), rng.uniform(20, 58), rng.uniform(15, 48)])
        table_col2 = np.clip(table_col1 * rng.uniform(0.55, 1.35), 8, 120)
    elif table_style == 1:  # Light oak / beige desk
        table_col1 = np.array([rng.uniform(150, 215), rng.uniform(125, 190), rng.uniform(95, 160)])
        table_col2 = np.clip(table_col1 * rng.uniform(0.8, 1.15), 40, 245)
    elif table_style == 2:  # Neutral gray / white
        v = rng.uniform(110, 230)
        table_col1 = np.array([v, v, v]) + rng.uniform(-12, 12, size=3)
        table_col2 = np.clip(table_col1 + rng.uniform(-25, 25, size=3), 30, 250)
    else:  # Random indoor surface / hand-held background
        table_col1 = rng.uniform(30, 200, size=3)
        table_col2 = rng.uniform(30, 200, size=3)

    # Fill wall
    if horizon > 0:
        t = np.linspace(0.0, 1.0, horizon)[:, None, None]
        bg[:horizon] = wall_col1 * (1 - t) + wall_col2 * t
    # Fill table
    if horizon < h:
        t = np.linspace(0.0, 1.0, h - horizon)[:, None, None]
        bg[horizon:] = table_col1 * (1 - t) + table_col2 * t

    # Add optional bright window + horizontal blinds in upper background
    if rng.random() < 0.45 and horizon > 20:
        wx0 = int(rng.uniform(0.1, 0.55) * w)
        wx1 = int(min(w, wx0 + rng.uniform(0.25, 0.55) * w))
        wy0 = 0
        wy1 = int(min(horizon, rng.uniform(0.5, 1.0) * horizon))
        win_col = np.array([rng.uniform(180, 248)] * 3) + rng.uniform(-10, 10, size=3)
        bg[wy0:wy1, wx0:wx1] = np.clip(win_col, 0, 255)
        # Blinds slats
        slat_step = max(4, int(rng.uniform(5, 12)))
        for sy in range(wy0, wy1, slat_step):
            bg[sy:min(wy1, sy + 2), wx0:wx1] *= rng.uniform(0.55, 0.85)

    # Add random background clutter / bokeh / curtains / shelves / distractors
    # Keep 65% of rooms realistically neutral/muted so real indoor rooms match in-distribution!
    neutral_room = rng.random() < 0.65
    n_shapes = int(rng.integers(2, 9))
    img_u8 = np.clip(bg, 0, 255).astype(np.uint8)
    for _ in range(n_shapes):
        if neutral_room:
            base_v = rng.uniform(30, 225)
            col = tuple(int(np.clip(base_v + rng.uniform(-22, 22), 10, 248)) for _ in range(3))
        else:
            col = tuple(int(c) for c in rng.uniform(15, 240, size=3))
        kind = rng.integers(0, 3)
        if kind == 0:
            p1 = (int(rng.integers(-20, w)), int(rng.integers(-20, h)))
            p2 = (int(p1[0] + rng.integers(15, w // 2)), int(p1[1] + rng.integers(15, h // 2)))
            cv2.rectangle(img_u8, p1, p2, col, -1)
        elif kind == 1:
            center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            rad = int(rng.integers(8, max(12, min(w, h) // 3)))
            cv2.circle(img_u8, center, rad, col, -1)
        else:
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.line(img_u8, p1, p2, col, int(rng.integers(2, 9)))

    # Soften background to simulate natural depth-of-field
    k = int(rng.choice([3, 5, 7, 9, 11]))
    img_u8 = cv2.GaussianBlur(img_u8, (k, k), 0)

    # Subtle wood/surface grain
    grain = rng.normal(0, rng.uniform(2.0, 9.0), size=(h, w, 3))
    return np.clip(img_u8.astype(np.float32) + grain, 0, 255).astype(np.uint8)


def _draw_cube_on_image(rng, img, cam_pos, R, f, cx, cy):
    """Render a realistic 3D Rubik's cube (stickerless or stickered) onto img."""
    h, w = img.shape[:2]

    # Pick palette + per-scene warm/cool white balance tint
    palette = BASE_PALETTES[int(rng.integers(0, len(BASE_PALETTES)))].copy()
    wb = np.array([rng.uniform(0.86, 1.15), rng.uniform(0.92, 1.08), rng.uniform(0.82, 1.14)], dtype=np.float32)
    palette = np.clip(palette * wb[None, :] + rng.uniform(-10, 10, size=(6, 3)), 10, 252)

    # Choose 3 distinct center colors (one per visible face)
    center_ids = rng.choice(6, size=3, replace=False)

    # Decide scramble mode: heavily scrambled, mostly solved (like Yellow Cross / F2L), or solved
    scramble_mode = rng.random()
    face_grids = []
    for fi in range(3):
        if scramble_mode < 0.14:
            grid = np.full((3, 3), center_ids[fi], dtype=np.int32)
        elif scramble_mode < 0.45:
            # Partially solved (like F2L/last layer)
            grid = np.full((3, 3), center_ids[fi], dtype=np.int32)
            for r in range(3):
                for c in range(3):
                    if (r, c) != (1, 1) and rng.random() < 0.42:
                        grid[r, c] = int(rng.integers(0, 6))
        else:
            grid = rng.integers(0, 6, size=(3, 3))
            grid[1, 1] = center_ids[fi]
        face_grids.append(grid)

    # Realistic directional lighting (e.g. bright window on top, heavily shadowed right or left side!)
    light_dir = np.array([
        rng.uniform(-0.85, 0.85),
        rng.uniform(0.45, 1.35),
        rng.uniform(-0.35, 1.0),
    ], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir) + 1e-8

    # Per-face brightness factors (allow deep shadow down to 0.28 on one side!)
    ambient = rng.uniform(0.24, 0.56)
    face_shades = []
    for _, _, _, normal in FACE_SPECS_3D:
        ndotl = max(0.0, float(np.dot(normal, light_dir)))
        shade = ambient + (1.0 - ambient) * (0.25 + 0.75 * ndotl)
        shade *= rng.uniform(0.84, 1.12)
        face_shades.append(float(np.clip(shade, 0.24, 1.15)))

    # Project all 7 cube corners
    verts_2d, _ = _project_points(VERTICES_3D, cam_pos, R, f, cx, cy)

    # Check cube stays reasonably inside image
    if (
        verts_2d[:, 0].min() < -0.05 * w or verts_2d[:, 0].max() > 1.05 * w or
        verts_2d[:, 1].min() < -0.05 * h or verts_2d[:, 1].max() > 1.05 * h
    ):
        return None

    span = max(verts_2d[:, 0].max() - verts_2d[:, 0].min(), verts_2d[:, 1].max() - verts_2d[:, 1].min())
    if span < 0.24 * min(w, h) or span > 0.94 * min(w, h):
        return None

    # 1. Draw soft dark contact shadow under bottom corners (BL, B, BR)
    shadow_layer = img.copy()
    shadow_poly = np.array([
        verts_2d[5] + np.array([-0.08 * span,  0.04 * span]),
        verts_2d[4] + np.array([ 0.00 * span,  0.09 * span]),
        verts_2d[3] + np.array([ 0.09 * span,  0.04 * span]),
        verts_2d[0] + np.array([ 0.00 * span,  0.14 * span]),
    ], dtype=np.int32)
    cv2.fillConvexPoly(shadow_layer, shadow_poly, (8, 8, 10))
    shadow_alpha = rng.uniform(0.25, 0.55)
    img[:] = cv2.addWeighted(shadow_layer, shadow_alpha, img, 1.0 - shadow_alpha, 0)

    # 2. Decide stickerless speedcube vs classic stickered cube
    is_stickerless = rng.random() < 0.60
    if is_stickerless:
        body_col = (int(rng.integers(12, 34)),) * 3
        gap = rng.uniform(0.015, 0.045)
        corner_cut = rng.uniform(0.06, 0.14)  # Florian rounded corner-cutting holes!
    else:
        # Black or white plastic body
        if rng.random() < 0.88:
            body_col = (int(rng.integers(10, 32)),) * 3
        else:
            body_col = (int(rng.integers(215, 242)),) * 3
        gap = rng.uniform(0.055, 0.11)
        corner_cut = rng.uniform(0.02, 0.06)

    # Fill solid cube silhouette (outer hexagon: T, TR, BR, B, BL, TL)
    hex_poly = verts_2d[[1, 2, 3, 4, 5, 6]].astype(np.int32)
    cv2.fillConvexPoly(img, hex_poly, body_col, lineType=cv2.LINE_AA)

    # 3. Render each of the 3 faces' 3x3 stickers in true 3D perspective!
    for fi, (p00, du, dv, _) in enumerate(FACE_SPECS_3D):
        shade = face_shades[fi]
        grid = face_grids[fi]
        for r in range(3):
            for c in range(3):
                col_rgb = palette[grid[r, c]] * shade
                # Slight per-sticker shading gradient across the face
                grad = 1.0 + rng.uniform(-0.04, 0.04)
                col = tuple(int(np.clip(v * grad, 0, 255)) for v in col_rgb)

                u0 = (c + gap) / 3.0
                u1 = (c + 1.0 - gap) / 3.0
                v0 = (r + gap) / 3.0
                v1 = (r + 1.0 - gap) / 3.0

                # Build 8-point chamfered/rounded sticker polygon in 3D for realistic Florian holes
                cc = corner_cut / 3.0
                uvs = [
                    (u0 + cc, v0), (u1 - cc, v0),
                    (u1, v0 + cc), (u1, v1 - cc),
                    (u1 - cc, v1), (u0 + cc, v1),
                    (u0, v1 - cc), (u0, v0 + cc),
                ]
                pts3 = np.array([p00 + u * du + v * dv for (u, v) in uvs], dtype=np.float32)
                pts2, _ = _project_points(pts3, cam_pos, R, f, cx, cy)
                cv2.fillConvexPoly(img, np.round(pts2).astype(np.int32), col, lineType=cv2.LINE_AA)

                # Optional dark GAN/brand center logo on White center!
                if r == 1 and c == 1 and grid[r, c] == 1 and rng.random() < 0.55:
                    center3 = np.array([p00 + 0.5 * du + 0.5 * dv], dtype=np.float32)
                    c2, _ = _project_points(center3, cam_pos, R, f, cx, cy)
                    logo_r = max(2, int(span * rng.uniform(0.035, 0.06)))
                    logo_col = (int(rng.integers(35, 95)),) * 3
                    cv2.circle(img, (int(c2[0, 0]), int(c2[0, 1])), logo_r, logo_col, max(1, logo_r // 3), lineType=cv2.LINE_AA)

        # Optional subtle specular sheen on top face
        if fi == 0 and rng.random() < 0.35:
            sheen = img.copy()
            s_pts3 = np.array([
                p00 + 0.1 * du + 0.1 * dv,
                p00 + 0.9 * du + 0.1 * dv,
                p00 + 0.6 * du + 0.5 * dv,
                p00 + 0.2 * du + 0.4 * dv,
            ], dtype=np.float32)
            s_pts2, _ = _project_points(s_pts3, cam_pos, R, f, cx, cy)
            cv2.fillConvexPoly(sheen, np.round(s_pts2).astype(np.int32), (255, 255, 255), lineType=cv2.LINE_AA)
            alpha = rng.uniform(0.04, 0.14)
            img[:] = cv2.addWeighted(sheen, alpha, img, 1.0 - alpha, 0)

    # 4. Optional partial hand/finger holding the bottom edge (12% probability)
    if rng.random() < 0.12:
        skin_tone = np.array([rng.uniform(110, 220), rng.uniform(80, 175), rng.uniform(60, 145)])
        side_v = verts_2d[5] if rng.random() < 0.5 else verts_2d[3]
        finger_end = (int(side_v[0] + rng.uniform(-12, 12)), int(side_v[1] + rng.uniform(-6, 10)))
        finger_base = (int(side_v[0] + rng.uniform(-60, 60)), h + 15)
        cv2.line(img, finger_base, finger_end, tuple(int(c) for c in skin_tone), int(span * rng.uniform(0.11, 0.18)), lineType=cv2.LINE_AA)

    return verts_2d


def letterbox_image_and_kpts(img, kpts, out_size=96):
    """Letterbox (h, w, 3) image into (out_size, out_size, 3) with exact coordinate transform."""
    h, w = img.shape[:2]
    scale = out_size / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    pad_x = (out_size - nw) // 2
    pad_y = (out_size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

    if kpts is None:
        return canvas, np.zeros((7, 2), dtype=np.float32)

    out_kpts = np.empty((7, 2), dtype=np.float32)
    out_kpts[:, 0] = (kpts[:, 0] * scale + pad_x) / out_size
    out_kpts[:, 1] = (kpts[:, 1] * scale + pad_y) / out_size
    return canvas, out_kpts


def _apply_camera_effects(rng, img):
    """Simulate real smartphone lens blur, ISO noise, exposure, and JPEG compression."""
    out = img.astype(np.float32)

    # Exposure & contrast jitter
    gain = rng.uniform(0.80, 1.18)
    bias = rng.uniform(-14.0, 14.0)
    out = np.clip(out * gain + bias, 0, 255)

    # Occasional slight focus/motion blur
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 1.1))

    # Sensor noise
    noise_std = rng.uniform(1.0, 8.0)
    out = np.clip(out + rng.normal(0, noise_std, size=out.shape), 0, 255).astype(np.uint8)

    # Occasional JPEG compression artifacts
    if rng.random() < 0.45:
        q = int(rng.integers(55, 92))
        ok, enc = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def generate_sample(seed, out_size=96, neg_prob=0.14):
    """Generate a single (image_rgb_u8 [out_size, out_size, 3], presence float32, kpts [7, 2])."""
    rng = np.random.default_rng(seed)

    # Random source aspect ratio matching iPhone portrait (3:4, 9:16), landscape (4:3), and square (1:1)
    aspect_choices = [(240, 320), (320, 240), (260, 260), (216, 320), (320, 216)]
    w, h = aspect_choices[int(rng.integers(0, len(aspect_choices)))]

    bg = _generate_background(rng, w, h)

    if rng.random() < neg_prob:
        img = _apply_camera_effects(rng, bg)
        canvas, kpts = letterbox_image_and_kpts(img, None, out_size=out_size)
        return canvas, np.float32(0.0), kpts

    # Retry camera placement up to 10 times until cube fits cleanly inside frame
    verts_2d = None
    img = None
    for _ in range(10):
        cand = bg.copy()
        cam_pos, R, f, cx, cy = _make_camera_matrix(rng, w, h)
        verts_2d = _draw_cube_on_image(rng, cand, cam_pos, R, f, cx, cy)
        if verts_2d is not None:
            img = cand
            break

    if verts_2d is None:
        img = _apply_camera_effects(rng, bg)
        canvas, kpts = letterbox_image_and_kpts(img, None, out_size=out_size)
        return canvas, np.float32(0.0), kpts

    img = _apply_camera_effects(rng, img)
    canvas, kpts = letterbox_image_and_kpts(img, verts_2d, out_size=out_size)
    return canvas, np.float32(1.0), kpts


if __name__ == '__main__':
    # Quick smoke test: save a 4x4 grid of synthetic samples to /tmp
    tiles = []
    for i in range(16):
        im, pres, kp = generate_sample(1000 + i, out_size=160)
        vis = im.copy()
        if pres > 0.5:
            pts = (kp * 160).astype(np.int32)
            outer = pts[[1, 2, 3, 4, 5, 6]]
            cv2.polylines(vis, [outer], True, (255, 210, 40), 2)
            for idx in [2, 4, 6]:
                cv2.line(vis, tuple(pts[0]), tuple(pts[idx]), (255, 210, 40), 2)
            for j, p in enumerate(pts):
                cv2.circle(vis, tuple(p), 3, (40, 220, 255) if j == 0 else (50, 255, 120), -1)
        tiles.append(vis)
    grid = np.vstack([np.hstack(tiles[r*4:(r+1)*4]) for r in range(4)])
    cv2.imwrite('/tmp/synth_preview.png', cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print('Saved /tmp/synth_preview.png', grid.shape)
