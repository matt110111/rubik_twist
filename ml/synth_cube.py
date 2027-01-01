"""
Photorealistic procedural 3D Rubik's Cube synthetic data generator (v2) for CubeNet-DSNT.

Key v2 Sim2Real upgrades motivated by real mobile testing:
- High-frequency UNBLURRED realistic backgrounds: marbled stone / granite countertops
  with dark veins & speckles, wood grain planks, tiles, fabric, and cluttered rooms.
- Wide cube scale range (18%..88% of frame) so BOTH full-frame detection of small
  countertop cubes AND tight zoomed crop-refinement (Pass 2) work with sub-pixel precision.
- Wider camera pitch (14..64 deg) covering steep downward countertop angles.
- Both glossy black/white stickered cubes AND stickerless GAN-style speedcubes.
- Realistic hard negatives (empty marble countertops, wood desks, colorful clutter).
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
    (np.array([-1.,  1., -1.]), np.array([ 2.,  0.,  0.]), np.array([ 0.,  0.,  2.]), np.array([ 0.,  1.,  0.])),
    (np.array([-1.,  1.,  1.]), np.array([ 2.,  0.,  0.]), np.array([ 0., -2.,  0.]), np.array([ 0.,  0.,  1.])),
    (np.array([ 1.,  1.,  1.]), np.array([ 0.,  0., -2.]), np.array([ 0., -2.,  0.]), np.array([ 1.,  0.,  0.])),
]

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
    # Classic bright glossy stickered Rubik's (like the countertop video!)
    np.array([
        [250, 226,  10],
        [244, 245, 242],
        [218,  26,  34],
        [252, 112,  16],
        [ 16,  78, 212],
        [ 18, 168,  62],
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


def _fractal_noise(rng, h, w, scales=(4, 10, 24, 56)):
    """Fast multi-octave value noise in [0, 1] for realistic stone, marble, and wood textures."""
    acc = np.zeros((h, w), dtype=np.float32)
    weight = 1.0
    w_sum = 0.0
    for s in scales:
        gh = max(2, h // s)
        gw = max(2, w // s)
        small = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += up * weight
        w_sum += weight
        weight *= 0.55
    acc /= max(w_sum, 1e-6)
    return np.clip(acc, 0.0, 1.0)


def _generate_marble_countertop(rng, w, h):
    """Procedural sharp marbled stone / bright white quartz / granite countertop."""
    # Include bright overexposed white kitchen granite/quartz counters (up to 255!)
    bright_white = rng.random() < 0.45
    base_l = rng.uniform(225, 255) if bright_white else rng.uniform(115, 225)
    base_tint = np.array([
        base_l + rng.uniform(-8, 12),
        base_l + rng.uniform(-8, 10),
        base_l + rng.uniform(-12, 10),
    ], dtype=np.float32)
    vein_l = base_l * rng.uniform(0.22, 0.58)
    vein_tint = np.array([
        vein_l + rng.uniform(-12, 12),
        vein_l + rng.uniform(-10, 10),
        vein_l + rng.uniform(-10, 10),
    ], dtype=np.float32)

    turb = _fractal_noise(rng, h, w, scales=(6, 14, 32, 64))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, math.pi)
    freq = rng.uniform(0.015, 0.055)
    coord = (xx * math.cos(angle) + yy * math.sin(angle)) * freq
    marble = np.abs(np.sin(coord + turb * rng.uniform(4.5, 9.5)))
    vein_sharp = np.power(marble, rng.uniform(0.32, 1.4))

    img = base_tint[None, None, :] * vein_sharp[:, :, None] + vein_tint[None, None, :] * (1.0 - vein_sharp[:, :, None])

    speck = _fractal_noise(rng, h, w, scales=(2, 5, 12))
    blotch = _fractal_noise(rng, h, w, scales=(10, 26, 52))
    img *= (0.80 + 0.36 * speck[:, :, None])
    dark_mask = np.clip((blotch - 0.56) * 3.2, 0.0, 1.0)[:, :, None]
    img = img * (1.0 - 0.48 * dark_mask) + vein_tint[None, None, :] * (0.48 * dark_mask)
    return np.clip(img, 0, 255).astype(np.uint8)


def _generate_wood_or_tile_surface(rng, w, h):
    """Sharp wood grain or tiled kitchen/desk surface."""
    if rng.random() < 0.55:
        # Wood grain
        base = np.array([rng.uniform(40, 195), rng.uniform(30, 160), rng.uniform(20, 125)], dtype=np.float32)
        grain = _fractal_noise(rng, h, w, scales=(3, 8, 22))
        yy = np.linspace(0, rng.uniform(12, 36), h, dtype=np.float32)[:, None]
        stripes = 0.5 + 0.5 * np.sin(yy + grain * 6.0)
        img = base[None, None, :] * (0.72 + 0.42 * stripes[:, :, None])
        return np.clip(img, 0, 255).astype(np.uint8)
    else:
        # Tile / grid countertop or desk mat
        base_v = rng.uniform(70, 225)
        img = np.full((h, w, 3), base_v, dtype=np.float32) + rng.uniform(-14, 14, size=3)
        tex = _fractal_noise(rng, h, w, scales=(4, 12))
        img *= (0.88 + 0.24 * tex[:, :, None])
        u8 = np.clip(img, 0, 255).astype(np.uint8)
        step = int(rng.integers(28, 70))
        grout = tuple(int(np.clip(base_v * rng.uniform(0.55, 0.8), 15, 220)) for _ in range(3))
        for x in range(int(rng.integers(0, step)), w, step):
            cv2.line(u8, (x, 0), (x, h), grout, int(rng.integers(1, 3)))
        for y in range(int(rng.integers(0, step)), h, step):
            cv2.line(u8, (0, y), (w, y), grout, int(rng.integers(1, 3)))
        return u8


def _generate_background(rng, w, h):
    """Diverse real-world backgrounds: marble/granite countertops, wood, tiles, rooms."""
    style = rng.random()
    if style < 0.34:
        # Sharp marbled / granite countertop (matches kitchen/bath stone counters!)
        img_u8 = _generate_marble_countertop(rng, w, h)
        # Keep 75% completely sharp, 25% very slightly softened
        if rng.random() < 0.25:
            img_u8 = cv2.GaussianBlur(img_u8, (3, 3), 0)
        return img_u8
    elif style < 0.56:
        # Sharp wood table or tiled surface
        img_u8 = _generate_wood_or_tile_surface(rng, w, h)
        if rng.random() < 0.3:
            img_u8 = cv2.GaussianBlur(img_u8, (3, 3), 0)
        return img_u8

    # Indoor room with table horizon, wall, window blinds, and clutter
    bg = np.zeros((h, w, 3), dtype=np.float32)
    horizon = int(h * rng.uniform(0.18, 0.62))
    wall_col1 = rng.uniform(45, 225, size=3)
    wall_col2 = np.clip(wall_col1 + rng.uniform(-45, 45, size=3), 15, 245)

    table_style = rng.integers(0, 4)
    if table_style == 0:
        table_col1 = np.array([rng.uniform(22, 75), rng.uniform(18, 58), rng.uniform(14, 48)])
        table_col2 = np.clip(table_col1 * rng.uniform(0.55, 1.35), 8, 120)
    elif table_style == 1:
        table_col1 = np.array([rng.uniform(145, 215), rng.uniform(120, 190), rng.uniform(90, 160)])
        table_col2 = np.clip(table_col1 * rng.uniform(0.8, 1.15), 40, 245)
    elif table_style == 2:
        v = rng.uniform(100, 230)
        table_col1 = np.array([v, v, v]) + rng.uniform(-12, 12, size=3)
        table_col2 = np.clip(table_col1 + rng.uniform(-25, 25, size=3), 30, 250)
    else:
        table_col1 = rng.uniform(30, 200, size=3)
        table_col2 = rng.uniform(30, 200, size=3)

    if horizon > 0:
        t = np.linspace(0.0, 1.0, horizon)[:, None, None]
        bg[:horizon] = wall_col1 * (1 - t) + wall_col2 * t
    if horizon < h:
        t = np.linspace(0.0, 1.0, h - horizon)[:, None, None]
        bg[horizon:] = table_col1 * (1 - t) + table_col2 * t

    if rng.random() < 0.45 and horizon > 20:
        wx0 = int(rng.uniform(0.1, 0.55) * w)
        wx1 = int(min(w, wx0 + rng.uniform(0.25, 0.55) * w))
        wy1 = int(min(horizon, rng.uniform(0.5, 1.0) * horizon))
        win_col = np.array([rng.uniform(180, 248)] * 3) + rng.uniform(-10, 10, size=3)
        bg[:wy1, wx0:wx1] = np.clip(win_col, 0, 255)
        slat_step = max(4, int(rng.uniform(5, 12)))
        for sy in range(0, wy1, slat_step):
            bg[sy:min(wy1, sy + 2), wx0:wx1] *= rng.uniform(0.55, 0.85)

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

    # Keep 35% sharp, 65% softened
    if rng.random() < 0.65:
        k = int(rng.choice([3, 5, 7, 9]))
        img_u8 = cv2.GaussianBlur(img_u8, (k, k), 0)

    grain = rng.normal(0, rng.uniform(2.0, 9.0), size=(h, w, 3))
    return np.clip(img_u8.astype(np.float32) + grain, 0, 255).astype(np.uint8)


def _make_camera_matrix(rng, img_w, img_h, zoomed_crop=False, yaw_override_deg=None):
    """Build a realistic pinhole camera looking near the (+1,+1,+1) corner."""
    if yaw_override_deg is not None:
        yaw = math.radians(yaw_override_deg)
    else:
        # Wider 14..76 deg yaw covers oblique 3-face views where one side face is narrow!
        yaw = math.radians(rng.uniform(14.0, 76.0))
    # Pitch up to 64 deg covers steep downward countertop shots!
    pitch = math.radians(rng.uniform(15.0, 64.0))
    roll = math.radians(rng.uniform(-20.0, 20.0))
    fov_deg = rng.uniform(34.0, 74.0)

    if zoomed_crop:
        # Tight zoomed crop (Pass 2 refinement: cube fills 52%..88% of frame)
        dist = rng.uniform(3.0, 5.2)
    else:
        # Full-frame range: covers small countertop cubes (~22% width) up to close-ups (~80%)!
        dist = rng.uniform(3.3, 10.5)

    cam_pos = np.array([
        dist * math.cos(pitch) * math.sin(yaw),
        dist * math.sin(pitch),
        dist * math.cos(pitch) * math.cos(yaw),
    ], dtype=np.float32)

    shift_frac = 0.16 if zoomed_crop else 0.36
    max_shift = dist * math.tan(math.radians(fov_deg * 0.5)) * shift_frac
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

    cr, sr = math.cos(roll), math.sin(roll)
    right_r = right * cr + up * sr
    up_r = -right * sr + up * cr

    R = np.stack([right_r, -up_r, forward], axis=0)
    f = (min(img_w, img_h) * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    c_jitter = 0.08 if zoomed_crop else 0.18
    cx = img_w * 0.5 + rng.uniform(-c_jitter, c_jitter) * img_w
    cy = img_h * 0.5 + rng.uniform(-c_jitter, c_jitter) * img_h
    return cam_pos, R, f, cx, cy


def _project_points(pts3d, cam_pos, R, f, cx, cy):
    rel = (pts3d - cam_pos[None, :]) @ R.T
    z = np.maximum(rel[:, 2], 0.1)
    u = cx + f * (rel[:, 0] / z)
    v = cy + f * (rel[:, 1] / z)
    return np.stack([u, v], axis=-1), z


def _draw_hand_near_cube(rng, img, verts_2d, span, occlude_heavy=False):
    """Draw realistic multi-finger skin-tone hand/thumb near or gripping the cube."""
    h, w = img.shape[:2]
    skin_base = np.array([
        rng.uniform(135, 228),
        rng.uniform(95, 182),
        rng.uniform(72, 152),
    ], dtype=np.float32)
    skin_dark = np.clip(skin_base * rng.uniform(0.68, 0.84), 25, 235)
    col_main = tuple(int(c) for c in skin_base)
    col_shadow = tuple(int(c) for c in skin_dark)

    from_right = rng.random() < 0.72
    cx = float(verts_2d[0, 0])
    cy = float(verts_2d[0, 1])

    if occlude_heavy:
        # Mid-flip grab: palm + 2-3 thick fingers covering a large chunk of the cube
        anchor_x = int(w + 20) if from_right else int(-20)
        anchor_y = int(cy + rng.uniform(-0.3, 0.6) * span)
        thick = max(8, int(span * rng.uniform(0.24, 0.36)))
        for fi in range(int(rng.integers(2, 4))):
            tx = int(cx + rng.uniform(-0.35, 0.35) * span)
            ty = int(cy + rng.uniform(-0.35, 0.35) * span)
            cv2.line(img, (anchor_x, anchor_y + fi * thick), (tx, ty), col_shadow, thick + 3, lineType=cv2.LINE_AA)
            cv2.line(img, (anchor_x, anchor_y + fi * thick), (tx, ty), col_main, thick, lineType=cv2.LINE_AA)
        return

    # Realistic fingertips approaching or lightly resting next to BR/TR/B (like real countertop videos!)
    n_fingers = int(rng.integers(1, 4))
    side_v = verts_2d[3] if from_right else verts_2d[5]
    top_v = verts_2d[2] if from_right else verts_2d[6]
    thick = max(5, int(span * rng.uniform(0.11, 0.21)))
    dir_x = 1.0 if from_right else -1.0

    for fi in range(n_fingers):
        if rng.random() < 0.55:
            # Fingers resting on countertop next to the cube
            fx = int(side_v[0] + dir_x * rng.uniform(0.12, 0.55) * span + fi * dir_x * thick * 0.9)
            fy = int(side_v[1] + rng.uniform(-0.15, 0.45) * span)
            bx = int(fx + dir_x * rng.uniform(0.2, 0.7) * span)
            by = int(h + 25)
        else:
            # Thumb/index lightly touching TR/BR edge while positioning cube
            t = rng.uniform(0.0, 1.0)
            ex = side_v[0] * (1 - t) + top_v[0] * t
            ey = side_v[1] * (1 - t) + top_v[1] * t
            fx = int(ex + dir_x * rng.uniform(-0.04, 0.14) * span)
            fy = int(ey + rng.uniform(-0.08, 0.18) * span)
            bx = int(w + 25) if from_right else int(-25)
            by = int(fy + rng.uniform(0.1, 0.7) * span)
        cv2.line(img, (bx, by), (fx, fy), col_shadow, thick + 2, lineType=cv2.LINE_AA)
        cv2.line(img, (bx, by), (fx, fy), col_main, thick, lineType=cv2.LINE_AA)
        cv2.circle(img, (fx, fy), max(3, thick // 2), col_main, -1, lineType=cv2.LINE_AA)


def _draw_cube_on_image(rng, img, cam_pos, R, f, cx, cy, force_hand_occlude=False):
    """Render a realistic 3D Rubik's cube (stickerless or black-bordered stickered) onto img."""
    h, w = img.shape[:2]

    palette = BASE_PALETTES[int(rng.integers(0, len(BASE_PALETTES)))].copy()
    wb = np.array([rng.uniform(0.86, 1.15), rng.uniform(0.92, 1.08), rng.uniform(0.82, 1.14)], dtype=np.float32)
    palette = np.clip(palette * wb[None, :] + rng.uniform(-10, 10, size=(6, 3)), 10, 252)

    center_ids = rng.choice(6, size=3, replace=False)

    # Ensure strong coverage of real-world Photo 2 cases (solid White top face on bright white countertops!)
    # alongside F2L/Yellow Cross and general random scrambles.
    scramble_mode = rng.random()
    if scramble_mode < 0.24:
        # Solid White top face (Photo 2!) + partially solved / scrambled side faces
        other_ids = rng.choice([2, 3, 4, 5], size=2, replace=False)
        center_ids = np.array([1, other_ids[0], other_ids[1]], dtype=np.int32)
        face_grids = [np.full((3, 3), 1, dtype=np.int32)]
        for fi in (1, 2):
            grid = np.full((3, 3), center_ids[fi], dtype=np.int32)
            # Bottom row (closest to table, row 2) often has scrambled last-layer stickers!
            for c in range(3):
                if rng.random() < 0.75:
                    grid[2, c] = int(rng.integers(0, 6))
            if rng.random() < 0.35:
                for r in range(2):
                    for c in range(3):
                        if (r, c) != (1, 1) and rng.random() < 0.4:
                            grid[r, c] = int(rng.integers(0, 6))
            face_grids.append(grid)
    elif scramble_mode < 0.48:
        # Partially solved / Yellow Cross / F2L
        face_grids = []
        for fi in range(3):
            grid = np.full((3, 3), center_ids[fi], dtype=np.int32)
            for r in range(3):
                for c in range(3):
                    if (r, c) != (1, 1) and rng.random() < 0.48:
                        grid[r, c] = int(rng.integers(0, 6))
            face_grids.append(grid)
    else:
        face_grids = []
        for fi in range(3):
            grid = rng.integers(0, 6, size=(3, 3))
            grid[1, 1] = center_ids[fi]
            face_grids.append(grid)

    light_dir = np.array([
        rng.uniform(-0.85, 0.85),
        rng.uniform(0.45, 1.35),
        rng.uniform(-0.35, 1.0),
    ], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir) + 1e-8

    ambient = rng.uniform(0.24, 0.58)
    face_shades = []
    for _, _, _, normal in FACE_SPECS_3D:
        ndotl = max(0.0, float(np.dot(normal, light_dir)))
        shade = ambient + (1.0 - ambient) * (0.25 + 0.75 * ndotl)
        shade *= rng.uniform(0.84, 1.12)
        face_shades.append(float(np.clip(shade, 0.24, 1.15)))

    verts_2d, _ = _project_points(VERTICES_3D, cam_pos, R, f, cx, cy)

    if (
        verts_2d[:, 0].min() < 0.01 * w or verts_2d[:, 0].max() > 0.99 * w or
        verts_2d[:, 1].min() < 0.01 * h or verts_2d[:, 1].max() > 0.99 * h
    ):
        return None

    span = max(verts_2d[:, 0].max() - verts_2d[:, 0].min(), verts_2d[:, 1].max() - verts_2d[:, 1].min())
    if span < 0.18 * min(w, h) or span > 0.92 * min(w, h):
        return None

    # Realistic directional cast shadow on the table/countertop beneath the cube
    shadow_layer = img.copy()
    sx = rng.uniform(-0.18, 0.18) * span
    sy = rng.uniform(0.04, 0.16) * span
    shadow_poly = np.array([
        verts_2d[5] + np.array([sx - 0.07 * span, sy]),
        verts_2d[4] + np.array([sx,               sy + 0.05 * span]),
        verts_2d[3] + np.array([sx + 0.07 * span, sy]),
        verts_2d[0] + np.array([sx * 0.5,         sy + 0.08 * span]),
    ], dtype=np.int32)
    cv2.fillConvexPoly(shadow_layer, shadow_poly, (8, 8, 10))
    shadow_layer = cv2.GaussianBlur(shadow_layer, (7, 7), 0)
    shadow_alpha = rng.uniform(0.22, 0.52)
    img[:] = cv2.addWeighted(shadow_layer, shadow_alpha, img, 1.0 - shadow_alpha, 0)

    # 50% stickerless speedcube (GAN), 50% classic black/white stickered cube
    is_stickerless = rng.random() < 0.50
    if is_stickerless:
        body_col = (int(rng.integers(12, 34)),) * 3
        gap = rng.uniform(0.015, 0.045)
        corner_cut = rng.uniform(0.06, 0.14)
    else:
        body_col = (int(rng.integers(8, 28)),) * 3 if rng.random() < 0.92 else (int(rng.integers(215, 242)),) * 3
        gap = rng.uniform(0.055, 0.115)
        corner_cut = rng.uniform(0.02, 0.065)

    hex_poly = cv2.convexHull(np.round(verts_2d).astype(np.int32))
    cv2.fillConvexPoly(img, hex_poly, body_col, lineType=cv2.LINE_AA)

    for fi, (p00, du, dv, normal) in enumerate(FACE_SPECS_3D):
        face_center = p00 + 0.5 * du + 0.5 * dv
        if float(np.dot(normal, cam_pos - face_center)) <= 0.02:
            continue
        shade = face_shades[fi]
        grid = face_grids[fi]
        for r in range(3):
            for c in range(3):
                col_rgb = palette[grid[r, c]] * shade
                grad = 1.0 + rng.uniform(-0.04, 0.04)
                col = tuple(int(np.clip(v * grad, 0, 255)) for v in col_rgb)

                u0 = (c + gap) / 3.0
                u1 = (c + 1.0 - gap) / 3.0
                v0 = (r + gap) / 3.0
                v1 = (r + 1.0 - gap) / 3.0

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

                if r == 1 and c == 1 and grid[r, c] == 1 and rng.random() < 0.65:
                    center3 = np.array([p00 + 0.5 * du + 0.5 * dv], dtype=np.float32)
                    c2, _ = _project_points(center3, cam_pos, R, f, cx, cy)
                    logo_r = max(2, int(span * rng.uniform(0.035, 0.062)))
                    # Realistic GAN blue logo (50%) or classic dark gray/black brand logo (50%)
                    if rng.random() < 0.50:
                        logo_col = (int(rng.integers(10, 45)), int(rng.integers(95, 165)), int(rng.integers(190, 245)))
                    else:
                        logo_col = (int(rng.integers(30, 90)),) * 3
                    cv2.circle(img, (int(c2[0, 0]), int(c2[0, 1])), logo_r, logo_col, max(1, logo_r // 3), lineType=cv2.LINE_AA)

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

    if force_hand_occlude:
        _draw_hand_near_cube(rng, img, verts_2d, span, occlude_heavy=True)
    elif rng.random() < 0.28:
        _draw_hand_near_cube(rng, img, verts_2d, span, occlude_heavy=False)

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
    out = img.astype(np.float32)
    gain = rng.uniform(0.80, 1.18)
    bias = rng.uniform(-14.0, 14.0)
    out = np.clip(out * gain + bias, 0, 255)

    if rng.random() < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 1.0))

    noise_std = rng.uniform(1.0, 7.5)
    out = np.clip(out + rng.normal(0, noise_std, size=out.shape), 0, 255).astype(np.uint8)

    if rng.random() < 0.45:
        q = int(rng.integers(58, 94))
        ok, enc = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def generate_sample(seed, out_size=96, neg_prob=0.22):
    """Generate a single (image_rgb_u8 [out_size, out_size, 3], presence float32, kpts [7, 2])."""
    rng = np.random.default_rng(seed)

    # 35% square zoomed crops (matching Pass 2 crop-zoom!), 65% phone portrait/landscape frames
    zoomed_crop = rng.random() < 0.35
    if zoomed_crop:
        w, h = 256, 256
    else:
        aspect_choices = [(240, 320), (220, 320), (240, 320), (320, 240), (260, 260)]
        w, h = aspect_choices[int(rng.integers(0, len(aspect_choices)))]

    bg = _generate_background(rng, w, h)

    if not zoomed_crop and rng.random() < neg_prob:
        neg_kind = rng.random()
        if neg_kind < 0.45:
            # Empty tabletop / marble / room clutter
            img = _apply_camera_effects(rng, bg)
            canvas, kpts = letterbox_image_and_kpts(img, None, out_size=out_size)
            return canvas, np.float32(0.0), kpts
        elif neg_kind < 0.80:
            # Hard negative: straight-on 2-face cube (not a 3-face scannable corner!)
            cand = bg.copy()
            yaw_deg = float(rng.uniform(-6.0, 6.0) if rng.random() < 0.5 else rng.uniform(84.0, 96.0))
            cam_pos, R, f, cx, cy = _make_camera_matrix(rng, w, h, zoomed_crop=False, yaw_override_deg=yaw_deg)
            _draw_cube_on_image(rng, cand, cam_pos, R, f, cx, cy)
            img = _apply_camera_effects(rng, cand)
            canvas, kpts = letterbox_image_and_kpts(img, None, out_size=out_size)
            return canvas, np.float32(0.0), kpts
        else:
            # Hard negative: hand gripping/flipping cube mid-turn
            cand = bg.copy()
            cam_pos, R, f, cx, cy = _make_camera_matrix(rng, w, h, zoomed_crop=False)
            _draw_cube_on_image(rng, cand, cam_pos, R, f, cx, cy, force_hand_occlude=True)
            img = _apply_camera_effects(rng, cand)
            canvas, kpts = letterbox_image_and_kpts(img, None, out_size=out_size)
            return canvas, np.float32(0.0), kpts

    verts_2d = None
    img = None
    for _ in range(12):
        cand = bg.copy()
        cam_pos, R, f, cx, cy = _make_camera_matrix(rng, w, h, zoomed_crop=zoomed_crop)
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
    tiles = []
    for i in range(16):
        im, pres, kp = generate_sample(5000 + i, out_size=160)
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
    cv2.imwrite('/tmp/synth_preview_v2.png', cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print('Saved /tmp/synth_preview_v2.png', grid.shape)
