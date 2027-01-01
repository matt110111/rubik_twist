#!/usr/bin/env python3
"""
Local LAN Data Collector & 7-Corner Labeler Server for CubeNet-DSNT (Rubik's Twist).

Starts BOTH:
  - HTTP  on port 8080 (default): instant zero-warning access on your Mac (http://localhost:8080)
  - HTTPS on port 8443 (default): auto-generated local self-signed TLS cert with your Mac's LAN IP
    so your iPhone on the same Wi-Fi unlocks live rear-camera `getUserMedia` + live CubeNet overlay!

All captured images & labels are saved locally under `ml/real_dataset/` (gitignored) and are
automatically picked up by `ml/train_cubenet.py --resume`.

Usage:
    python3 ml/collector_server.py
    python3 ml/collector_server.py --http-port 8080 --https-port 8443
"""

import argparse
import base64
import datetime
import io
import json
import math
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

# Ensure ml/ directory is importable regardless of cwd
ML_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(ML_DIR)
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from synth_cube import letterbox_image_and_kpts
from train_cubenet import CubeNetDSNT, IMG_SIZE
from qr_util import qr_to_svg, qr_to_terminal

VERTEX_ORDER = ['C', 'T', 'TR', 'BR', 'B', 'BL', 'TL']
MAX_SAVED_DIM = 1080


def detect_lan_ip():
    """Find this Mac's primary Wi-Fi / Ethernet RFC1918 LAN IP (avoiding loopback & VPN/Tailscale)."""
    # 1. macOS ipconfig on Wi-Fi / Ethernet interfaces
    for iface in ('en0', 'en1', 'en2'):
        try:
            out = subprocess.check_output(
                ['ipconfig', 'getifaddr', iface],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            ).strip()
            if out and not out.startswith('127.'):
                return out
        except Exception:
            pass

    # 2. Parse ifconfig for RFC1918 addresses
    try:
        out = subprocess.check_output(['ifconfig'], stderr=subprocess.DEVNULL, text=True, timeout=2.0)
        candidates = re.findall(r'\binet\s+(\d+\.\d+\.\d+\.\d+)\b', out)
        for prefix in ('192.168.', '10.', '172.'):
            for ip in candidates:
                if ip.startswith(prefix):
                    return ip
        for ip in candidates:
            if not ip.startswith('127.'):
                return ip
    except Exception:
        pass

    # 3. UDP routing table fallback (no packets sent)
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('192.168.1.1', 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith('127.'):
            return ip
    except Exception:
        pass

    return '127.0.0.1'


def ensure_tls_cert(cert_dir, lan_ip, hostname):
    """Generate a self-signed TLS certificate with SANs for localhost, .local hostname, and LAN IP."""
    os.makedirs(cert_dir, exist_ok=True)
    cert_path = os.path.join(cert_dir, 'server.pem')
    key_path = os.path.join(cert_dir, 'key.pem')
    meta_path = os.path.join(cert_dir, 'meta.json')

    if os.path.exists(cert_path) and os.path.exists(key_path) and os.path.exists(meta_path):
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            if meta.get('lan_ip') == lan_ip and meta.get('hostname') == hostname:
                return cert_path, key_path
        except Exception:
            pass

    openssl_bin = shutil.which('openssl') or '/opt/homebrew/bin/openssl'
    if not os.path.exists(openssl_bin):
        return None, None

    san_entries = ['IP:127.0.0.1', 'DNS:localhost']
    if lan_ip and lan_ip != '127.0.0.1':
        san_entries.insert(0, f'IP:{lan_ip}')
    if hostname:
        clean_host = hostname.strip()
        if clean_host:
            san_entries.append(f'DNS:{clean_host}')
            if not clean_host.endswith('.local'):
                san_entries.append(f'DNS:{clean_host}.local')

    san_str = ','.join(san_entries)
    cmd = [
        openssl_bin, 'req', '-x509', '-newkey', 'rsa:2048', '-nodes',
        '-keyout', key_path,
        '-out', cert_path,
        '-days', '365',
        '-subj', f'/CN={lan_ip or "localhost"}/O=RubiksTwistCollector',
        '-addext', f'subjectAltName={san_str}',
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(f"[warn] openssl cert generation failed: {res.stderr.strip()}")
        return None, None

    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump({'lan_ip': lan_ip, 'hostname': hostname, 'san': san_str}, f, indent=2)
    return cert_path, key_path


def is_valid_cube_geometry(verts, src_w, src_h):
    """Python mirror of `isValidCubeGeometry` in src/ml/cubeNetInference.js."""
    min_dim = min(src_w, src_h)
    xs = [verts[k]['x'] for k in VERTEX_ORDER]
    ys = [verts[k]['y'] for k in VERTEX_ORDER]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    if span_x < min_dim * 0.14 or span_y < min_dim * 0.14:
        return False
    if span_x > src_w * 1.12 or span_y > src_h * 1.12:
        return False

    if verts['T']['y'] >= verts['C']['y'] or verts['C']['y'] >= verts['B']['y']:
        return False
    if verts['TL']['x'] >= verts['TR']['x'] or verts['BL']['x'] >= verts['BR']['x']:
        return False
    if verts['TL']['x'] >= verts['C']['x'] or verts['C']['x'] >= verts['TR']['x']:
        return False

    def dist(a, b):
        return math.hypot(verts[a]['x'] - verts[b]['x'], verts[a]['y'] - verts[b]['y'])

    e_cb = dist('C', 'B')
    e_tlbl = dist('TL', 'BL')
    e_trbr = dist('TR', 'BR')
    if e_cb < min_dim * 0.05:
        return False
    if e_tlbl > e_cb * 1.52 or e_trbr > e_cb * 1.52:
        return False
    if e_tlbl < e_cb * 0.35 or e_trbr < e_cb * 0.35:
        return False

    e_ctl = dist('C', 'TL')
    e_ctr = dist('C', 'TR')
    e_ttl = dist('T', 'TL')
    e_ttr = dist('T', 'TR')
    if e_ttl > e_ctr * 1.45 or e_ttr > e_ctl * 1.45:
        return False
    return True


class ServerPredictor:
    """Thread-safe two-stage coarse-to-fine PyTorch CubeNet-DSNT predictor for auto pre-labeling."""

    def __init__(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path
        self.lock = threading.Lock()
        self.model = None
        self.loaded_mtime = 0.0
        self.reload()

    def reload(self):
        with self.lock:
            if not os.path.exists(self.checkpoint_path):
                self.model = None
                return False
            model = CubeNetDSNT()
            state = torch.load(self.checkpoint_path, map_location='cpu')
            model.load_state_dict(state)
            model.eval()
            self.model = model
            self.loaded_mtime = os.path.getmtime(self.checkpoint_path)
            return True

    def _run_96(self, rgb96):
        x = torch.from_numpy((rgb96.astype(np.float32) / 255.0 * 2.0 - 1.0).transpose(2, 0, 1)).unsqueeze(0)
        with torch.no_grad():
            pres_logit, coords, _ = self.model(x)
            pres = float(torch.sigmoid(pres_logit)[0].item())
            kp = coords[0].numpy()  # (7, 2) in [0, 1]
        return pres, kp

    def _detect_zoomed(self, rgb, seed_verts, pad_factor=1.55):
        h, w = rgb.shape[:2]
        xs = [seed_verts[k]['x'] for k in VERTEX_ORDER]
        ys = [seed_verts[k]['y'] for k in VERTEX_ORDER]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        side = min(max(span * pad_factor, 64.0), max(w, h) * 1.15)
        crop_x = cx - side * 0.5
        crop_y = cy - side * 0.5

        sx0 = max(0, int(math.floor(crop_x)))
        sy0 = max(0, int(math.floor(crop_y)))
        sx1 = min(w, int(math.ceil(crop_x + side)))
        sy1 = min(h, int(math.ceil(crop_y + side)))
        if sx1 - sx0 < 8 or sy1 - sy0 < 8:
            return None

        canvas = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        scale = IMG_SIZE / side
        dx0 = max(0, int(round((sx0 - crop_x) * scale)))
        dy0 = max(0, int(round((sy0 - crop_y) * scale)))
        dw = max(1, min(IMG_SIZE - dx0, int(round((sx1 - sx0) * scale))))
        dh = max(1, min(IMG_SIZE - dy0, int(round((sy1 - sy0) * scale))))
        patch = cv2.resize(rgb[sy0:sy1, sx0:sx1], (dw, dh), interpolation=cv2.INTER_AREA)
        canvas[dy0:dy0 + dh, dx0:dx0 + dw] = patch

        pres, kp = self._run_96(canvas)
        verts = {}
        for i, k in enumerate(VERTEX_ORDER):
            verts[k] = {
                'x': round(float(crop_x + kp[i, 0] * side), 2),
                'y': round(float(crop_y + kp[i, 1] * side), 2),
            }
        geom_ok = is_valid_cube_geometry(verts, w, h)
        return {
            'presence': round(pres, 4),
            'vertices': verts,
            'geom_ok': geom_ok,
            'detected': pres >= 0.65 and geom_ok,
            'zoomed': True,
        }

    def predict_rgb(self, rgb):
        with self.lock:
            if self.model is None:
                return None
            h, w = rgb.shape[:2]
            canvas, _ = letterbox_image_and_kpts(rgb, None, out_size=IMG_SIZE)
            pres, kp = self._run_96(canvas)

            scale = IMG_SIZE / max(w, h)
            nw = int(round(w * scale))
            nh = int(round(h * scale))
            pad_x = (IMG_SIZE - nw) // 2
            pad_y = (IMG_SIZE - nh) // 2

            verts = {}
            for i, k in enumerate(VERTEX_ORDER):
                verts[k] = {
                    'x': round(float((kp[i, 0] * IMG_SIZE - pad_x) / scale), 2),
                    'y': round(float((kp[i, 1] * IMG_SIZE - pad_y) / scale), 2),
                }
            geom_ok = is_valid_cube_geometry(verts, w, h)
            coarse = {
                'presence': round(pres, 4),
                'vertices': verts,
                'geom_ok': geom_ok,
                'detected': pres >= 0.65 and geom_ok,
                'zoomed': False,
            }

            if coarse['detected']:
                xs = [verts[k]['x'] for k in VERTEX_ORDER]
                ys = [verts[k]['y'] for k in VERTEX_ORDER]
                span = max(max(xs) - min(xs), max(ys) - min(ys))
                if span < min(w, h) * 0.72:
                    refined = self._detect_zoomed(rgb, verts)
                    if refined and refined['detected']:
                        return refined
            return coarse


class DatasetStore:
    """Thread-safe local JSON + JPEG dataset manager under `ml/real_dataset/`."""

    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir
        self.images_dir = os.path.join(dataset_dir, 'images')
        self.labels_path = os.path.join(dataset_dir, 'labels.json')
        os.makedirs(self.images_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.items = self._load()

    def _load(self):
        if not os.path.exists(self.labels_path):
            return []
        try:
            with open(self.labels_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get('items', []) if isinstance(data, dict) else list(data)
        except Exception as e:
            print(f"[warn] Failed to read {self.labels_path}: {e}")
            return []

    def _save_locked(self):
        tmp_path = self.labels_path + '.tmp'
        payload = {
            'version': 1,
            'vertexOrder': VERTEX_ORDER,
            'updated_at': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
            'items': self.items,
        }
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, self.labels_path)

    def stats(self):
        with self.lock:
            total = len(self.items)
            labeled_pos = sum(1 for it in self.items if it.get('status') == 'labeled' and it.get('presence', 0) >= 0.5)
            labeled_neg = sum(1 for it in self.items if it.get('status') == 'labeled' and it.get('presence', 0) < 0.5)
            unlabeled = sum(1 for it in self.items if it.get('status') != 'labeled')
            glitches = sum(1 for it in self.items if it.get('glitch'))
            return {
                'total': total,
                'labeled': labeled_pos + labeled_neg,
                'labeled_pos': labeled_pos,
                'labeled_neg': labeled_neg,
                'unlabeled': unlabeled,
                'glitches': glitches,
            }

    def list_items(self, flt='all'):
        with self.lock:
            items = list(self.items)
        if flt == 'unlabeled':
            items = [it for it in items if it.get('status') != 'labeled']
        elif flt == 'labeled':
            items = [it for it in items if it.get('status') == 'labeled']
        elif flt == 'glitch':
            items = [it for it in items if it.get('glitch')]
        elif flt == 'negative':
            items = [it for it in items if it.get('status') == 'labeled' and it.get('presence', 1) < 0.5]
        # Newest first
        items.sort(key=lambda x: x.get('created_at', ''), reverse=True)
        return items

    def get_item(self, item_id):
        with self.lock:
            for it in self.items:
                if it['id'] == item_id:
                    return dict(it)
        return None

    def save_image_and_create(self, rgb_img, *, source='capture', is_negative=False,
                              glitch=False, tags=None, notes='', ai_pred=None, predictor=None):
        """Save RGB numpy image as upright JPEG, run AI pre-prediction if needed, and store metadata."""
        h, w = rgb_img.shape[:2]
        if max(h, w) > MAX_SAVED_DIM:
            scale = MAX_SAVED_DIM / max(h, w)
            w = max(1, int(round(w * scale)))
            h = max(1, int(round(h * scale)))
            rgb_img = cv2.resize(rgb_img, (w, h), interpolation=cv2.INTER_AREA)

        now = datetime.datetime.now().astimezone()
        item_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        filename = f"{item_id}.jpg"
        out_path = os.path.join(self.images_dir, filename)
        bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        if ai_pred is None and predictor is not None:
            ai_pred = predictor.predict_rgb(rgb_img)

        ai_verts = ai_pred.get('vertices') if isinstance(ai_pred, dict) else None
        ai_pres = float(ai_pred.get('presence', 0.0)) if isinstance(ai_pred, dict) else 0.0
        ai_geom_ok = bool(ai_pred.get('geom_ok', False)) if isinstance(ai_pred, dict) else False

        item = {
            'id': item_id,
            'filename': filename,
            'width': int(w),
            'height': int(h),
            'created_at': now.isoformat(timespec='milliseconds'),
            'source': source,
            'status': 'labeled' if is_negative else 'unlabeled',
            'presence': 0 if is_negative else 1,
            'vertices': None if is_negative else ai_verts,
            'ai_presence': round(ai_pres, 4),
            'ai_vertices': ai_verts,
            'ai_geom_ok': ai_geom_ok,
            'glitch': bool(glitch),
            'tags': sorted(set(str(t).strip() for t in (tags or []) if str(t).strip())),
            'notes': str(notes or '').strip(),
        }

        with self.lock:
            self.items.append(item)
            self._save_locked()
        return item

    def update_item(self, item_id, patch):
        with self.lock:
            for it in self.items:
                if it['id'] == item_id:
                    if 'status' in patch:
                        it['status'] = patch['status']
                    if 'presence' in patch:
                        it['presence'] = 1 if float(patch['presence']) >= 0.5 else 0
                    if 'vertices' in patch:
                        it['vertices'] = patch['vertices']
                    if 'glitch' in patch:
                        it['glitch'] = bool(patch['glitch'])
                    if 'tags' in patch and isinstance(patch['tags'], list):
                        it['tags'] = sorted(set(str(t).strip() for t in patch['tags'] if str(t).strip()))
                    if 'notes' in patch:
                        it['notes'] = str(patch['notes'] or '').strip()
                    if 'ai_vertices' in patch:
                        it['ai_vertices'] = patch['ai_vertices']
                    if 'ai_presence' in patch:
                        it['ai_presence'] = round(float(patch['ai_presence']), 4)
                    if 'ai_geom_ok' in patch:
                        it['ai_geom_ok'] = bool(patch['ai_geom_ok'])
                    it['updated_at'] = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
                    self._save_locked()
                    return dict(it)
        return None

    def delete_item(self, item_id):
        with self.lock:
            idx = next((i for i, it in enumerate(self.items) if it['id'] == item_id), None)
            if idx is None:
                return False
            item = self.items.pop(idx)
            self._save_locked()
        img_path = os.path.join(self.images_dir, item['filename'])
        if os.path.exists(img_path):
            try:
                os.remove(img_path)
            except OSError:
                pass
        return True


def decode_uploaded_image_bytes(raw_bytes):
    """Decode JPEG/PNG/WebP bytes with automatic EXIF orientation correction -> RGB numpy array."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert('RGB')
        return np.array(im, dtype=np.uint8)


def extract_video_frames(video_bytes, suffix='.mov', max_frames=12):
    """Extract evenly spaced RGB frames from a video upload via OpenCV."""
    frames = []
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(video_bytes)
        tmp_path = tf.name
    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return frames
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total > 0:
            n = max(1, min(max_frames, total))
            indices = np.linspace(0, max(total - 1, 0), n, dtype=int).tolist()
            seen = set()
            for idx in indices:
                if idx in seen:
                    continue
                seen.add(idx)
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            # Stream fallback when frame count metadata is absent
            all_bgr = []
            while len(all_bgr) < 600:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                all_bgr.append(bgr)
            if all_bgr:
                n = max(1, min(max_frames, len(all_bgr)))
                for idx in np.linspace(0, len(all_bgr) - 1, n, dtype=int):
                    frames.append(cv2.cvtColor(all_bgr[int(idx)], cv2.COLOR_BGR2RGB))
        cap.release()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return frames


def make_handler(store: DatasetStore, predictor: ServerPredictor, server_info: dict):
    ui_path = os.path.join(ML_DIR, 'collector_ui.html')
    js_inf_path = os.path.join(REPO_ROOT, 'src', 'ml', 'cubeNetInference.js')
    model_json_path = os.path.join(REPO_ROOT, 'public', 'models', 'cubenet-v1.json')
    model_bin_path = os.path.join(REPO_ROOT, 'public', 'models', 'cubenet-v1.bin')

    class CollectorHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            # Compact request log
            sys.stdout.write(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {self.client_address[0]} {fmt % args}\n")
            sys.stdout.flush()

        def _send_bytes(self, body: bytes, content_type: str, status=HTTPStatus.OK, cache_control='no-store'):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', cache_control)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj).encode('utf-8')
            self._send_bytes(body, 'application/json; charset=utf-8', status=status)

        def _send_file(self, path, content_type, cache_control='no-cache'):
            if not os.path.exists(path):
                self._send_json({'error': f'Not found: {os.path.basename(path)}'}, status=HTTPStatus.NOT_FOUND)
                return
            with open(path, 'rb') as f:
                data = f.read()
            self._send_bytes(data, content_type, cache_control=cache_control)

        def _read_body(self, max_bytes=120 * 1024 * 1024):
            length = int(self.headers.get('Content-Length', '0') or '0')
            if length < 0 or length > max_bytes:
                raise ValueError(f'Payload size {length} exceeds limit')
            return self.rfile.read(length) if length > 0 else b''

        def do_OPTIONS(self):
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ('/', '/capture', '/label'):
                self._send_file(ui_path, 'text/html; charset=utf-8', cache_control='no-store')
                return

            if path == '/js/cubeNetInference.js':
                self._send_file(js_inf_path, 'application/javascript; charset=utf-8', cache_control='no-cache')
                return

            if path == '/models/cubenet-v1.json':
                self._send_file(model_json_path, 'application/json; charset=utf-8', cache_control='no-cache')
                return

            if path == '/models/cubenet-v1.bin':
                self._send_file(model_bin_path, 'application/octet-stream', cache_control='no-cache')
                return

            if path == '/api/info':
                self._send_json({
                    **server_info,
                    'stats': store.stats(),
                    'model_loaded': predictor.model is not None,
                    'model_mtime': predictor.loaded_mtime,
                })
                return

            if path == '/api/qr.svg':
                text = (qs.get('text') or [server_info.get('iphone_https_url') or server_info['iphone_http_url']])[0]
                try:
                    svg = qr_to_svg(text)
                    self._send_bytes(svg.encode('utf-8'), 'image/svg+xml; charset=utf-8', cache_control='no-cache')
                except Exception as exc:
                    self._send_json({'error': str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == '/api/items':
                flt = (qs.get('filter') or ['all'])[0]
                self._send_json({
                    'items': store.list_items(flt),
                    'stats': store.stats(),
                })
                return

            if path.startswith('/images/'):
                fname = os.path.basename(path[len('/images/'):])
                if not re.match(r'^[A-Za-z0-9_.-]+\.(jpg|jpeg|png)$', fname):
                    self._send_json({'error': 'Invalid filename'}, status=HTTPStatus.BAD_REQUEST)
                    return
                img_path = os.path.join(store.images_dir, fname)
                self._send_file(img_path, 'image/jpeg', cache_control='public, max-age=3600')
                return

            self._send_json({'error': 'Not found'}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path == '/api/capture':
                    raw = self._read_body(max_bytes=30 * 1024 * 1024)
                    ctype = (self.headers.get('Content-Type') or '').lower()

                    if 'application/json' in ctype:
                        payload = json.loads(raw.decode('utf-8'))
                        img_b64 = payload.get('image') or ''
                        if ',' in img_b64:
                            img_b64 = img_b64.split(',', 1)[1]
                        img_bytes = base64.b64decode(img_b64)
                        rgb = decode_uploaded_image_bytes(img_bytes)

                        ai_pred = None
                        if payload.get('ai_vertices') and isinstance(payload.get('ai_vertices'), dict):
                            # Rescale incoming client vertices if image was resized
                            h0, w0 = rgb.shape[:2]
                            scale = min(1.0, MAX_SAVED_DIM / max(h0, w0))
                            verts = {}
                            for k in VERTEX_ORDER:
                                v = payload['ai_vertices'].get(k)
                                if v is None:
                                    verts = None
                                    break
                                verts[k] = {
                                    'x': round(float(v['x']) * scale, 2),
                                    'y': round(float(v['y']) * scale, 2),
                                }
                            if verts is not None:
                                ai_pred = {
                                    'presence': float(payload.get('ai_presence', 0.0)),
                                    'vertices': verts,
                                    'geom_ok': bool(payload.get('ai_geom_ok', is_valid_cube_geometry(verts, int(round(w0 * scale)), int(round(h0 * scale))))),
                                }

                        item = store.save_image_and_create(
                            rgb,
                            source=str(payload.get('source') or 'iphone-live'),
                            is_negative=bool(payload.get('is_negative', False)),
                            glitch=bool(payload.get('glitch', False)),
                            tags=payload.get('tags') or [],
                            notes=payload.get('notes') or '',
                            ai_pred=ai_pred,
                            predictor=predictor,
                        )
                    else:
                        # Raw binary image upload with query parameters
                        rgb = decode_uploaded_image_bytes(raw)
                        tags_raw = (qs.get('tags') or [''])[0]
                        tags = [t.strip() for t in tags_raw.split(',') if t.strip()]
                        item = store.save_image_and_create(
                            rgb,
                            source=(qs.get('source') or ['upload'])[0],
                            is_negative=(qs.get('negative') or ['0'])[0] in ('1', 'true', 'yes'),
                            glitch=(qs.get('glitch') or ['0'])[0] in ('1', 'true', 'yes'),
                            tags=tags,
                            predictor=predictor,
                        )

                    self._send_json({'item': item, 'stats': store.stats()}, status=HTTPStatus.CREATED)
                    return

                if path == '/api/upload-video':
                    raw = self._read_body(max_bytes=120 * 1024 * 1024)
                    count = max(1, min(30, int((qs.get('count') or ['10'])[0])))
                    tags_raw = (qs.get('tags') or [''])[0]
                    tags = [t.strip() for t in tags_raw.split(',') if t.strip()]
                    glitch = (qs.get('glitch') or ['0'])[0] in ('1', 'true', 'yes')
                    ext = (qs.get('ext') or ['.mov'])[0]
                    if not ext.startswith('.'):
                        ext = '.' + ext

                    frames = extract_video_frames(raw, suffix=ext, max_frames=count)
                    if not frames:
                        self._send_json({'error': 'Could not decode video frames'}, status=HTTPStatus.BAD_REQUEST)
                        return

                    created = []
                    for rgb in frames:
                        item = store.save_image_and_create(
                            rgb,
                            source='video-frame',
                            is_negative=False,
                            glitch=glitch,
                            tags=tags,
                            predictor=predictor,
                        )
                        created.append(item)

                    self._send_json({'items': created, 'count': len(created), 'stats': store.stats()}, status=HTTPStatus.CREATED)
                    return

                m = re.match(r'^/api/items/([A-Za-z0-9_-]+)/predict$', path)
                if m:
                    item_id = m.group(1)
                    item = store.get_item(item_id)
                    if not item:
                        self._send_json({'error': 'Item not found'}, status=HTTPStatus.NOT_FOUND)
                        return
                    img_path = os.path.join(store.images_dir, item['filename'])
                    bgr = cv2.imread(img_path)
                    if bgr is None:
                        self._send_json({'error': 'Image file missing'}, status=HTTPStatus.NOT_FOUND)
                        return
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    pred = predictor.predict_rgb(rgb)
                    if pred is None:
                        self._send_json({'error': 'Model checkpoint ml/cubenet_v1.pt not loaded'}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    updated = store.update_item(item_id, {
                        'ai_vertices': pred['vertices'],
                        'ai_presence': pred['presence'],
                        'ai_geom_ok': pred['geom_ok'],
                    })
                    self._send_json({'prediction': pred, 'item': updated})
                    return

                if path == '/api/reload-model':
                    ok = predictor.reload()
                    self._send_json({'reloaded': ok, 'model_mtime': predictor.loaded_mtime})
                    return

                self._send_json({'error': 'Not found'}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({'error': str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_PUT(self):
            parsed = urlparse(self.path)
            m = re.match(r'^/api/items/([A-Za-z0-9_-]+)$', parsed.path)
            if not m:
                self._send_json({'error': 'Not found'}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                raw = self._read_body(max_bytes=2 * 1024 * 1024)
                patch = json.loads(raw.decode('utf-8'))
                updated = store.update_item(m.group(1), patch)
                if not updated:
                    self._send_json({'error': 'Item not found'}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({'item': updated, 'stats': store.stats()})
            except Exception as exc:
                self._send_json({'error': str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_DELETE(self):
            parsed = urlparse(self.path)
            m = re.match(r'^/api/items/([A-Za-z0-9_-]+)$', parsed.path)
            if not m:
                self._send_json({'error': 'Not found'}, status=HTTPStatus.NOT_FOUND)
                return
            ok = store.delete_item(m.group(1))
            if not ok:
                self._send_json({'error': 'Item not found'}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({'deleted': True, 'stats': store.stats()})

    return CollectorHandler


def _port_has_listener(port):
    """Return True if anything is already listening on 127.0.0.1:port or ::1:port."""
    for family, addr in ((socket.AF_INET, '127.0.0.1'), (socket.AF_INET6, '::1')):
        try:
            s = socket.socket(family, socket.SOCK_STREAM)
            s.settimeout(0.15)
            if s.connect_ex((addr, port)) == 0:
                s.close()
                return True
            s.close()
        except OSError:
            pass
    return False


def pick_free_port(preferred, bind_host='0.0.0.0', exclude=()):
    """Return `preferred` if completely free (including 127.0.0.1), else next free port."""
    if preferred == 0:
        return 0
    for port in range(preferred, preferred + 50):
        if port in exclude or _port_has_listener(port):
            continue
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind((bind_host, port))
            s.close()
            return port
        except OSError:
            continue
    return preferred


def create_servers(dataset_dir, http_port=9080, https_port=9443, bind_host='0.0.0.0', enable_https=True):
    lan_ip = detect_lan_ip()
    hostname = socket.gethostname()
    store = DatasetStore(dataset_dir)
    predictor = ServerPredictor(os.path.join(ML_DIR, 'cubenet_v1.pt'))

    http_port = pick_free_port(http_port, bind_host=bind_host)
    if enable_https:
        https_port = pick_free_port(https_port, bind_host=bind_host, exclude=(http_port,))

    cert_path = key_path = None
    if enable_https:
        cert_dir = os.path.join(dataset_dir, '.cert')
        cert_path, key_path = ensure_tls_cert(cert_dir, lan_ip, hostname)

    server_info = {
        'lan_ip': lan_ip,
        'hostname': hostname,
        'http_port': http_port,
        'https_port': https_port if (cert_path and key_path) else None,
        'mac_url': f'http://localhost:{http_port}/label',
        'iphone_https_url': f'https://{lan_ip}:{https_port}/capture' if (cert_path and key_path) else None,
        'iphone_http_url': f'http://{lan_ip}:{http_port}/capture',
        'dataset_dir': os.path.abspath(dataset_dir),
    }

    handler_cls = make_handler(store, predictor, server_info)

    http_server = ThreadingHTTPServer((bind_host, http_port), handler_cls)
    http_server.daemon_threads = True

    https_server = None
    if cert_path and key_path:
        https_server = ThreadingHTTPServer((bind_host, https_port), handler_cls)
        https_server.daemon_threads = True
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
        https_server.socket = ctx.wrap_socket(https_server.socket, server_side=True)

    return http_server, https_server, server_info, store


def main():
    parser = argparse.ArgumentParser(description="Rubik's Twist LAN Data Collector & 7-Corner Labeler")
    parser.add_argument('--http-port', type=int, default=9080, help='HTTP port for Mac labeler & fallback upload (default: 9080)')
    parser.add_argument('--https-port', type=int, default=9443, help='HTTPS port for iPhone live rear camera (default: 9443)')
    parser.add_argument('--dataset-dir', default=os.path.join(ML_DIR, 'real_dataset'), help='Local dataset directory')
    parser.add_argument('--no-https', action='store_true', help='Disable HTTPS listener')
    args = parser.parse_args()

    http_server, https_server, info, store = create_servers(
        args.dataset_dir,
        http_port=args.http_port,
        https_port=args.https_port,
        enable_https=not args.no_https,
    )

    stats = store.stats()
    print('=' * 68)
    print("  Rubik's Twist — Local CubeNet Data Collector & 7-Corner Labeler")
    print('=' * 68)
    print(f"  Mac Labeler (open here):    {info['mac_url']}")
    if info['iphone_https_url']:
        print(f"  iPhone Live Camera (HTTPS): {info['iphone_https_url']}")
        print("    (First visit on iPhone Safari: tap 'Show Details' -> 'visit this website')")
    print(f"  iPhone Upload Fallback:     {info['iphone_http_url']}")
    print(f"  Dataset folder:             {info['dataset_dir']}")
    print(f"  Current dataset:            {stats['total']} total "
          f"({stats['labeled_pos']} cubes, {stats['labeled_neg']} negatives, "
          f"{stats['unlabeled']} unlabeled, {stats['glitches']} glitches)")
    print('=' * 68)
    qr_target = info['iphone_https_url'] or info['iphone_http_url']
    try:
        print(f"  Scan on iPhone Camera -> {qr_target}\n")
        print(qr_to_terminal(qr_target))
        print()
    except Exception:
        pass
    print("  Press Ctrl+C to stop.")

    threads = []
    t_http = threading.Thread(target=http_server.serve_forever, daemon=True)
    t_http.start()
    threads.append(t_http)

    if https_server is not None:
        t_https = threading.Thread(target=https_server.serve_forever, daemon=True)
        t_https.start()
        threads.append(t_https)

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print('\nShutting down collector server...')
        http_server.shutdown()
        if https_server is not None:
            https_server.shutdown()


if __name__ == '__main__':
    main()
