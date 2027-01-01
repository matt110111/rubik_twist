"""
Zero-dependency ISO/IEC 18004 QR Code generator (Byte mode, ECC Level L, Versions 1-6).
Used by `ml/collector_server.py` to render scannable terminal QR codes and inline SVG QR codes
for connecting an iPhone on the same LAN.
"""

# Version specs for ECC Level L (single block for versions 1-5, 2 blocks for version 6):
# (version, size, data_codewords, ec_per_block, alignment_centers)
_VERSION_SPECS = [
    (1, 21, 19, 7, []),
    (2, 25, 34, 10, [6, 18]),
    (3, 29, 55, 15, [6, 22]),
    (4, 33, 80, 20, [6, 26]),
    (5, 37, 108, 26, [6, 30]),
]

# GF(256) with primitive polynomial 0x11D
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator(degree):
    poly = [1]
    for i in range(degree):
        root = _GF_EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, coef in enumerate(poly):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        poly = nxt
    return poly


def _rs_remainder(data, ec_len):
    gen = _rs_generator(ec_len)
    rem = list(data) + [0] * ec_len
    for i in range(len(data)):
        factor = rem[i]
        if factor != 0:
            for j in range(len(gen)):
                rem[i + j] ^= _gf_mul(gen[j], factor)
    return rem[len(data):]


def _format_bits(mask_id):
    # ECC Level L = 01 (binary) -> 5-bit data = (0b01 << 3) | mask_id
    data = (0b01 << 3) | mask_id
    rem = data << 10
    gen = 0b10100110111
    for i in range(14, 9, -1):
        if rem & (1 << i):
            rem ^= gen << (i - 10)
    return ((data << 10) | rem) ^ 0b101010000010010


def _mask_fn(mask_id, r, c):
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return ((r * c) % 2 + (r * c) % 3) == 0
    if mask_id == 6:
        return (((r * c) % 2 + (r * c) % 3) % 2) == 0
    return (((r + c) % 2 + (r * c) % 3) % 2) == 0


def _penalty(mat):
    n = len(mat)
    score = 0
    # Horizontal & vertical runs
    for r in range(n):
        run = 1
        for c in range(1, n):
            if mat[r][c] == mat[r][c - 1]:
                run += 1
            else:
                if run >= 5:
                    score += run - 2
                run = 1
        if run >= 5:
            score += run - 2
    for c in range(n):
        run = 1
        for r in range(1, n):
            if mat[r][c] == mat[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += run - 2
                run = 1
        if run >= 5:
            score += run - 2
    # 2x2 blocks
    for r in range(n - 1):
        for c in range(n - 1):
            v = mat[r][c]
            if v == mat[r][c + 1] == mat[r + 1][c] == mat[r + 1][c + 1]:
                score += 3
    return score


def make_qr_matrix(text: str):
    """Return a 2D list[list[bool]] QR matrix (True = dark module) for `text` (<= 106 UTF-8 bytes)."""
    raw = text.encode('utf-8')
    spec = None
    for s in _VERSION_SPECS:
        # 4-bit mode + 8-bit length + 8*len(raw) bits <= data_codewords*8
        if len(raw) + 2 <= s[2]:
            spec = s
            break
    if spec is None:
        raise ValueError(f'Text too long for QR versions 1-5 ({len(raw)} bytes)')

    ver, size, data_cw, ec_cw, align_centers = spec

    # Build bit stream: Byte mode (0100), 8-bit length, raw bytes, terminator, pad bytes
    bits = [0, 1, 0, 0]
    for b in range(7, -1, -1):
        bits.append((len(raw) >> b) & 1)
    for byte in raw:
        for b in range(7, -1, -1):
            bits.append((byte >> b) & 1)
    max_bits = data_cw * 8
    for _ in range(min(4, max_bits - len(bits))):
        bits.append(0)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_bytes = []
    for i in range(0, len(bits), 8):
        val = 0
        for b in bits[i:i + 8]:
            val = (val << 1) | b
        data_bytes.append(val)

    pad_cycle = (0xEC, 0x11)
    pi = 0
    while len(data_bytes) < data_cw:
        data_bytes.append(pad_cycle[pi % 2])
        pi += 1

    codewords = data_bytes + _rs_remainder(data_bytes, ec_cw)

    # Place function patterns
    mat = [[False] * size for _ in range(size)]
    is_func = [[False] * size for _ in range(size)]

    def set_func(r, c, val):
        if 0 <= r < size and 0 <= c < size:
            mat[r][c] = bool(val)
            is_func[r][c] = True

    # Finder patterns + separators
    for fr, fc in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = fr + dr, fc + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_core = 2 <= dr <= 4 and 2 <= dc <= 4
                    set_func(r, c, in_outer and (on_border or in_core))

    # Alignment patterns
    for ar in align_centers:
        for ac in align_centers:
            if (ar == 6 and ac == 6) or (ar == 6 and ac == size - 7) or (ar == size - 7 and ac == 6):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    val = max(abs(dr), abs(dc)) != 1
                    set_func(ar + dr, ac + dc, val)

    # Timing patterns
    for i in range(8, size - 8):
        set_func(6, i, i % 2 == 0)
        set_func(i, 6, i % 2 == 0)

    # Reserve format info cells + dark module
    for i in range(9):
        if not is_func[8][i]:
            set_func(8, i, False)
        if not is_func[i][8]:
            set_func(i, 8, False)
    for i in range(size - 8, size):
        set_func(8, i, False)
        set_func(i, 8, False)
    set_func(size - 8, 8, True)

    # Place data + ECC bits in standard upward/downward zigzag
    all_bits = []
    for cw in codewords:
        for b in range(7, -1, -1):
            all_bits.append((cw >> b) & 1)

    bit_idx = 0
    upward = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func[r][c]:
                    val = bool(all_bits[bit_idx]) if bit_idx < len(all_bits) else False
                    mat[r][c] = val
                    bit_idx += 1
        upward = not upward
        col -= 2

    def apply_format(grid, mask_id):
        fb = _format_bits(mask_id)
        for i in range(6):
            grid[8][i] = bool((fb >> (14 - i)) & 1)
        grid[8][7] = bool((fb >> 8) & 1)
        grid[8][8] = bool((fb >> 7) & 1)
        grid[7][8] = bool((fb >> 6) & 1)
        for i in range(6):
            grid[5 - i][8] = bool((fb >> (5 - i)) & 1)
        for i in range(8):
            grid[8][size - 1 - i] = bool((fb >> i) & 1)
        for i in range(7):
            grid[size - 1 - i][8] = bool((fb >> (14 - i)) & 1)
        grid[size - 8][8] = True

    best_mat = None
    best_pen = 10**9
    for mask_id in range(8):
        cand = [row[:] for row in mat]
        for r in range(size):
            for c in range(size):
                if not is_func[r][c] and _mask_fn(mask_id, r, c):
                    cand[r][c] = not cand[r][c]
        apply_format(cand, mask_id)
        p = _penalty(cand)
        if p < best_pen:
            best_pen = p
            best_mat = cand

    return best_mat


def qr_to_svg(text: str, border: int = 3) -> str:
    mat = make_qr_matrix(text)
    n = len(mat)
    total = n + border * 2
    rects = []
    for r in range(n):
        for c in range(n):
            if mat[r][c]:
                rects.append(f'<rect x="{c + border}" y="{r + border}" width="1" height="1"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" '
        f'shape-rendering="crispEdges">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<g fill="#0f172a">{"".join(rects)}</g></svg>'
    )


def qr_to_terminal(text: str, border: int = 2) -> str:
    """Compact half-block Unicode QR code that scans reliably off a Mac terminal screen."""
    mat = make_qr_matrix(text)
    n = len(mat)
    # Add quiet zone (False = light background, True = dark module)
    # On dark terminals we invert (white quiet zone, dark modules using spaces/blocks)
    padded = [[False] * (n + border * 2) for _ in range(border)]
    for row in mat:
        padded.append([False] * border + row + [False] * border)
    padded.extend([[False] * (n + border * 2) for _ in range(border)])

    lines = []
    h = len(padded)
    w = len(padded[0])
    # Draw white background with dark modules using ANSI white-on-black inversion
    for r in range(0, h, 2):
        chars = []
        for c in range(w):
            top = padded[r][c]
            bot = padded[r + 1][c] if r + 1 < h else False
            # True = dark module -> space; False = light quiet zone -> block
            if top and bot:
                chars.append(' ')
            elif top and not bot:
                chars.append('▄')
            elif not top and bot:
                chars.append('▀')
            else:
                chars.append('█')
        lines.append('  ' + ''.join(chars))
    return '\n'.join(lines)
