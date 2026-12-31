// Live two-photo Rubik's Cube scanner with:
// - Isometric hexagon + 27-sticker overlay guide (matched to object-fit: cover video crop)
// - Auto-capture when aligned, well-lit, distinct centers, opposite corner (for Photo 2), and steady
// - Haptic + soft beep feedback on capture
// - Manual shutter, camera switch, and native camera / gallery photo upload fallback
// - Interactive 7-vertex corner calibration overlay for fixing imperfectly framed photos

import {
  VERTEX_KEYS,
  PHOTO_FACE_QUADS,
  createDefaultHexVertices,
  bilerpQuad,
  getPhotoSamplePoints,
  samplePhotoStickers
} from '../cube/photoMapping.js';
import { analyzeFrameReadiness, rgbToHex } from '../cube/colorClassifier.js';
import { CubeDetectorClient } from '../ml/detectorClient.js';

const AUTO_HOLD_MS = 880;      // Stay steady this long to auto-snap
const POST_P1_COOLDOWN = 1400; // Wait after Photo 1 before auto-watching for Photo 2
const RING_CIRCUMFERENCE = 2 * Math.PI * 39;

function scaleVertices(normVerts, width, height) {
  const out = {};
  for (const k of VERTEX_KEYS) {
    out[k] = { x: normVerts[k].x * width, y: normVerts[k].y * height };
  }
  return out;
}

function normalizeVertices(verts, width, height) {
  const out = {};
  for (const k of VERTEX_KEYS) {
    out[k] = { x: verts[k].x / Math.max(width, 1), y: verts[k].y / Math.max(height, 1) };
  }
  return out;
}

function meanVertexDelta(a, b) {
  if (!a || !b) return 1;
  let sum = 0;
  for (const k of VERTEX_KEYS) {
    sum += Math.hypot(a[k].x - b[k].x, a[k].y - b[k].y);
  }
  return sum / VERTEX_KEYS.length;
}

function smoothVertices(prev, next, alpha = 0.42) {
  if (!prev) return next;
  // Snap immediately on large jumps (cube moved fast or re-entered frame)
  if (meanVertexDelta(prev, next) > 0.14) return next;
  const out = {};
  for (const k of VERTEX_KEYS) {
    out[k] = {
      x: prev[k].x * (1 - alpha) + next[k].x * alpha,
      y: prev[k].y * (1 - alpha) + next[k].y * alpha
    };
  }
  return out;
}

function playCaptureChime(photoNumber) {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    const base = photoNumber === 1 ? 660 : 880;
    osc.frequency.setValueAtTime(base, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(base * 1.25, ctx.currentTime + 0.09);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.16);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.18);
  } catch {
    // Ignore audio errors on muted/locked browsers
  }
  if (navigator.vibrate) {
    navigator.vibrate(photoNumber === 2 ? [30, 40, 50] : 30);
  }
}

// Compute the exact source rectangle drawn into a (dstW x dstH) container under CSS `object-fit: cover`.
function getCoverCrop(srcW, srcH, dstW, dstH) {
  const srcRatio = srcW / Math.max(srcH, 1);
  const dstRatio = dstW / Math.max(dstH, 1);
  let sx = 0, sy = 0, sw = srcW, sh = srcH;
  if (srcRatio > dstRatio) {
    sw = srcH * dstRatio;
    sx = (srcW - sw) / 2;
  } else {
    sh = srcW / dstRatio;
    sy = (srcH - sh) / 2;
  }
  return { sx, sy, sw, sh };
}

export class CameraScanner {
  constructor({ onPhotosChanged, onBothCaptured }) {
    this.onPhotosChanged = onPhotosChanged;
    this.onBothCaptured = onBothCaptured;

    this.video = document.getElementById('camera-video');
    this.overlay = document.getElementById('camera-overlay');
    this.overlayCtx = this.overlay.getContext('2d');
    this.stage = document.getElementById('camera-stage');

    this.fallbackEl = document.getElementById('camera-fallback');
    this.fallbackTitle = document.getElementById('fallback-title');
    this.fallbackMsg = document.getElementById('fallback-message');

    this.shotNumEl = document.getElementById('shot-num');
    this.shotFacesEl = document.getElementById('shot-faces');
    this.statusPill = document.getElementById('scan-status-pill');
    this.statusText = document.getElementById('scan-status-text');
    this.alignBarFill = document.getElementById('align-bar-fill');
    this.shutterRingFg = document.getElementById('shutter-ring-fg');
    this.flashEl = document.getElementById('shutter-flash');
    this.autoToggleBtn = document.getElementById('btn-auto-toggle');
    this.aiToggleBtn = document.getElementById('btn-ai-toggle');
    this.aiToggleLabel = document.getElementById('ai-toggle-label');
    this.gridSizeBar = document.getElementById('grid-size-bar');

    // Calibration UI
    this.calOverlay = document.getElementById('calibrate-overlay');
    this.calCanvas = document.getElementById('calibrate-canvas');
    this.calCtx = this.calCanvas.getContext('2d');
    this.calTitle = document.getElementById('calibrate-title');
    this.btnCalCancel = document.getElementById('btn-cal-cancel');
    this.btnCalReset = document.getElementById('btn-cal-reset');
    this.btnCalDone = document.getElementById('btn-cal-done');

    // Offscreen sampling canvas
    this.workCanvas = document.createElement('canvas');
    this.workCtx = this.workCanvas.getContext('2d', { willReadFrequently: true });

    this.stream = null;
    this.facingMode = 'environment';
    this.active = false;
    this.rafId = null;

    this.autoCapture = true;
    this.aiTrack = true;
    this.activePhoto = 1; // 1 or 2
    this.hexScale = 0.28; // Adjustable fallback hexagon radius when AI Track is off
    this.photos = { 1: null, 2: null }; // { dataUrl, annotatedUrl, canvas, width, height, vertices, samples }
    this.prevRGBs = null;
    this.lastSampleTime = 0;
    this.holdStartTime = null;
    this.cooldownUntil = 0;
    this.latestDots = null;
    this.pinchDist = null;
    this.readyBanner = document.getElementById('ready-banner');
    this.gridSizeSlider = document.getElementById('grid-size-slider');

    // Live CubeNet-DSNT AI tracker state
    this.detector = new CubeDetectorClient();
    this.aiDetected = false;
    this.aiConfidence = 0;
    this.aiLastSeenAt = 0;
    this.trackedNormVerts = null;
    this.prevTrackedNormVerts = null;
    this.vertexMotion = 1;

    this.detector.warmup().then(() => {
      if (this.aiToggleLabel) this.aiToggleLabel.textContent = 'AI Track';
    }).catch(() => {
      // Gracefully fall back to manual resizable hexagon if model fails to load
      this.aiTrack = false;
      this._syncAiUI();
    });

    // Calibration editing state
    this.calState = null;

    this._bindEvents();
    this._syncAiUI();
  }

  _bindEvents() {
    document.getElementById('btn-shutter').addEventListener('click', () => this.captureFromVideo());
    document.getElementById('btn-flip-cam').addEventListener('click', () => this.flipCamera());
    document.getElementById('btn-retry-cam').addEventListener('click', () => this.start());

    this.aiToggleBtn?.addEventListener('click', () => {
      this.aiTrack = !this.aiTrack;
      this.prevRGBs = null;
      this.holdStartTime = null;
      this._setProgress(0);
      this._syncAiUI();
    });

    this.autoToggleBtn.addEventListener('click', () => {
      this.autoCapture = !this.autoCapture;
      this.autoToggleBtn.classList.toggle('is-on', this.autoCapture);
      this.autoToggleBtn.setAttribute('aria-pressed', String(this.autoCapture));
      this.holdStartTime = null;
      this._setProgress(0);
      this._setStatus(
        this.autoCapture ? 'Auto-capture enabled — align cube corner' : 'Auto off — tap shutter to capture',
        false
      );
    });

    const handleUpload = (e) => {
      const file = e.target.files?.[0];
      e.target.value = '';
      if (!file) return;
      this.loadImageFile(file, this.activePhoto);
    };
    document.getElementById('input-photo-upload').addEventListener('change', handleUpload);
    document.getElementById('input-photo-fallback').addEventListener('change', handleUpload);

    // Grid size slider + buttons
    const setScale = (val) => {
      const clamped = Math.max(18, Math.min(42, Math.round(val)));
      this.hexScale = clamped / 100;
      if (this.gridSizeSlider) this.gridSizeSlider.value = String(clamped);
      this.prevRGBs = null;
      this.holdStartTime = null;
      this._setProgress(0);
    };
    this.gridSizeSlider?.addEventListener('input', (e) => setScale(Number(e.target.value)));
    document.getElementById('btn-grid-smaller')?.addEventListener('click', () => setScale(this.hexScale * 100 - 2));
    document.getElementById('btn-grid-larger')?.addEventListener('click', () => setScale(this.hexScale * 100 + 2));

    // Pinch-to-resize the hexagon guide directly on the viewfinder
    this.stage.addEventListener('touchstart', (e) => {
      if (this.calState || e.touches.length !== 2) return;
      this.pinchDist = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
    }, { passive: true });
    this.stage.addEventListener('touchmove', (e) => {
      if (this.calState || e.touches.length !== 2 || !this.pinchDist) return;
      const dist = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
      const ratio = dist / this.pinchDist;
      this.pinchDist = dist;
      setScale(this.hexScale * 100 * ratio);
    }, { passive: true });
    this.stage.addEventListener('touchend', () => { this.pinchDist = null; }, { passive: true });

    // Calibration controls
    this.btnCalCancel.addEventListener('click', () => {
      const targetNum = this.calState?.photoNumber;
      this.closeCalibration(false);
      if (targetNum === 1 || targetNum === 2) {
        this.photos[targetNum] = null;
        this.setTargetPhoto(targetNum);
      }
    });
    this.btnCalReset.addEventListener('click', () => {
      if (!this.calState) return;
      this.calState.vertices = createDefaultHexVertices(this.calState.canvasW, this.calState.canvasH, this.hexScale);
      this._drawCalibration();
    });
    this.btnCalDone.addEventListener('click', () => this.closeCalibration(true));

    // Dragging corner vertices on calibration canvas with exact object-fit: contain coordinate mapping
    const getPos = (e) => {
      const rect = this.calCanvas.getBoundingClientRect();
      const cw = this.calCanvas.width;
      const ch = this.calCanvas.height;
      const canvasRatio = cw / Math.max(ch, 1);
      const boxRatio = rect.width / Math.max(rect.height, 1);

      let drawW = rect.width;
      let drawH = rect.height;
      let offsetX = 0;
      let offsetY = 0;
      if (canvasRatio > boxRatio) {
        drawH = rect.width / canvasRatio;
        offsetY = (rect.height - drawH) / 2;
      } else {
        drawW = rect.height * canvasRatio;
        offsetX = (rect.width - drawW) / 2;
      }

      return {
        x: ((e.clientX - rect.left - offsetX) / Math.max(drawW, 1)) * cw,
        y: ((e.clientY - rect.top - offsetY) / Math.max(drawH, 1)) * ch
      };
    };

    this.calCanvas.addEventListener('pointerdown', (e) => {
      if (!this.calState) return;
      const p = getPos(e);
      const hitRadius = Math.max(24, this.calCanvas.width * 0.055);
      let closest = null;
      let bestDist = hitRadius;
      for (const k of VERTEX_KEYS) {
        const v = this.calState.vertices[k];
        const d = Math.hypot(v.x - p.x, v.y - p.y);
        if (d < bestDist) {
          bestDist = d;
          closest = k;
        }
      }
      if (closest) {
        this.calState.dragKey = closest;
        this.calCanvas.setPointerCapture(e.pointerId);
      }
    });

    this.calCanvas.addEventListener('pointermove', (e) => {
      if (!this.calState || !this.calState.dragKey) return;
      const p = getPos(e);
      const pad = 10;
      this.calState.vertices[this.calState.dragKey] = {
        x: Math.max(pad, Math.min(this.calCanvas.width - pad, p.x)),
        y: Math.max(pad, Math.min(this.calCanvas.height - pad, p.y))
      };
      this._drawCalibration();
    });

    const endDrag = () => {
      if (this.calState) this.calState.dragKey = null;
    };
    this.calCanvas.addEventListener('pointerup', endDrag);
    this.calCanvas.addEventListener('pointercancel', endDrag);
  }

  async start() {
    this.active = true;
    this._updateShotHud();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this._showFallback(
        'Live camera needs HTTPS',
        'Open this site over HTTPS (or localhost) for automatic live scanning. You can also take/upload two corner photos right here!'
      );
      return;
    }

    try {
      this.stopStream();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: this.facingMode },
          width: { ideal: 1280 },
          height: { ideal: 960 }
        },
        audio: false
      });
      this.stream = stream;
      this.video.srcObject = stream;
      await this.video.play();
      this.fallbackEl.classList.add('hidden');
      this._setStatus('Align the cube corner inside the hexagon', false);
      this._startLoop();
    } catch (err) {
      const denied = err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError';
      this._showFallback(
        denied ? 'Camera permission denied' : 'Camera unavailable',
        denied
          ? 'Allow camera access in your browser settings, then tap Try Camera — or upload 2 photos below.'
          : 'No live camera detected. Use the Take / Upload Photo button to pick or snap 2 corner photos.'
      );
    }
  }

  stop() {
    this.active = false;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.stopStream();
  }

  stopStream() {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.video.srcObject = null;
  }

  async flipCamera() {
    this.facingMode = this.facingMode === 'environment' ? 'user' : 'environment';
    await this.start();
  }

  resetAll() {
    this.photos = { 1: null, 2: null };
    this.activePhoto = 1;
    this.prevRGBs = null;
    this.holdStartTime = null;
    this.latestDots = null;
    this.aiDetected = false;
    this.trackedNormVerts = null;
    this._setProgress(0);
    this._updateShotHud();
    this.onPhotosChanged(this.photos, this.activePhoto);
  }

  setTargetPhoto(photoNumber) {
    this.activePhoto = photoNumber;
    this.prevRGBs = null;
    this.holdStartTime = null;
    this.aiDetected = false;
    this.trackedNormVerts = null;
    this.cooldownUntil = performance.now() + 500;
    this._setProgress(0);
    this._updateShotHud();
    this.onPhotosChanged(this.photos, this.activePhoto);
  }

  _showFallback(title, msg) {
    this.fallbackTitle.textContent = title;
    this.fallbackMsg.textContent = msg;
    this.fallbackEl.classList.remove('hidden');
  }

  _syncAiUI() {
    this.aiToggleBtn?.classList.toggle('is-on', this.aiTrack);
    this.aiToggleBtn?.setAttribute('aria-pressed', String(this.aiTrack));
    this.gridSizeBar?.classList.toggle('hidden', this.aiTrack);
  }

  _updateShotHud() {
    const bothDone = Boolean(this.photos[1] && this.photos[2]);
    this.readyBanner?.classList.toggle('hidden', !bothDone);

    if (this.activePhoto === 1) {
      this.shotNumEl.textContent = 'Photo 1 / 2';
      this.shotFacesEl.textContent = 'Top (U) • Front-Left (F) • Front-Right (R)';
    } else {
      this.shotNumEl.textContent = 'Photo 2 / 2';
      this.shotFacesEl.textContent = 'Flip top → bottom: Bottom (D) • Left (L) • Back (B)';
    }
  }

  _setStatus(text, steady) {
    this.statusText.textContent = text;
    this.statusPill.classList.toggle('is-steady', Boolean(steady));
  }

  _setProgress(fraction) {
    const clamped = Math.max(0, Math.min(1, fraction));
    this.alignBarFill.style.width = `${Math.round(clamped * 100)}%`;
    this.shutterRingFg.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - clamped));
  }

  _triggerFlash() {
    this.flashEl.classList.add('is-flashing');
    setTimeout(() => this.flashEl.classList.remove('is-flashing'), 90);
  }

  _startLoop() {
    if (this.rafId) cancelAnimationFrame(this.rafId);
    const tick = (now) => {
      if (!this.active) return;
      this.rafId = requestAnimationFrame(tick);
      if (this.calState) return; // paused while calibrating
      this._renderOverlayAndAnalyze(now);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  _syncOverlaySize() {
    const rect = this.stage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (this.overlay.width !== w || this.overlay.height !== h) {
      this.overlay.width = w;
      this.overlay.height = h;
    }
    return { w, h, dpr };
  }

  _renderOverlayAndAnalyze(now) {
    const { w, h } = this._syncOverlaySize();
    const ctx = this.overlayCtx;
    ctx.clearRect(0, 0, w, h);

    // Expire stale AI lock if cube hasn't been detected for >450ms
    if (this.aiDetected && now - this.aiLastSeenAt > 450) {
      this.aiDetected = false;
      this.trackedNormVerts = null;
      this.prevTrackedNormVerts = null;
    }

    const useAiVerts = this.aiTrack && this.aiDetected && Boolean(this.trackedNormVerts);
    const vertices = useAiVerts
      ? scaleVertices(this.trackedNormVerts, w, h)
      : createDefaultHexVertices(w, h, this.hexScale);

    // Sample video frame at ~10 fps for AI tracking, auto-capture readiness & live dot previews
    if (
      this.video.readyState >= 2 &&
      this.video.videoWidth > 0 &&
      now - this.lastSampleTime >= 90
    ) {
      this.lastSampleTime = now;
      const vw = this.video.videoWidth;
      const vh = this.video.videoHeight;
      const crop = getCoverCrop(vw, vh, w, h);

      const sampleW = 360;
      const sampleH = Math.max(1, Math.round((h / Math.max(w, 1)) * sampleW));
      this.workCanvas.width = sampleW;
      this.workCanvas.height = sampleH;
      this.workCtx.drawImage(this.video, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, sampleW, sampleH);

      // Dispatch async AI cube detection in Web Worker (two-stage crop-zoom when locked!)
      if (this.aiTrack && !this.detector.busy) {
        const prevPxVerts = this.aiDetected && this.trackedNormVerts
          ? scaleVertices(this.trackedNormVerts, sampleW, sampleH)
          : null;
        this.detector.detectOnCanvas(this.workCanvas, prevPxVerts).then((res) => {
          if (!res || !this.active) return;
          this.aiConfidence = res.presence;
          if (res.detected) {
            const norm = normalizeVertices(res.vertices, sampleW, sampleH);
            this.vertexMotion = meanVertexDelta(this.trackedNormVerts, norm);
            this.prevTrackedNormVerts = this.trackedNormVerts;
            this.trackedNormVerts = smoothVertices(this.trackedNormVerts, norm, 0.44);
            this.aiDetected = true;
            this.aiLastSeenAt = performance.now();
          } else {
            this.aiDetected = false;
          }
        }).catch(() => {});
      }

      const imageData = this.workCtx.getImageData(0, 0, sampleW, sampleH);
      const scaledVerts = useAiVerts
        ? scaleVertices(this.trackedNormVerts, sampleW, sampleH)
        : createDefaultHexVertices(sampleW, sampleH, this.hexScale);
      const samples = samplePhotoStickers(imageData, this.activePhoto, scaledVerts);
      const rgbs = samples.map((s) => s.rgb);
      this.latestDots = rgbs;

      if (this.autoCapture && !(this.photos[1] && this.photos[2])) {
        if (now < this.cooldownUntil) {
          this.holdStartTime = null;
          this._setProgress(0);
          this._setStatus('Flip cube straight over to the opposite corner!', false);
        } else if (this.aiTrack && !useAiVerts) {
          this.holdStartTime = null;
          this._setProgress(0);
          this.prevRGBs = null;
          this._setStatus(
            this.activePhoto === 1
              ? 'Point camera at a Rubik’s Cube corner'
              : 'Flip to opposite corner — searching for cube…',
            false
          );
        } else {
          const p1Centers =
            this.activePhoto === 2 && this.photos[1]
              ? [
                  this.photos[1].samples[4].rgb,
                  this.photos[1].samples[13].rgb,
                  this.photos[1].samples[22].rgb
                ]
              : null;

          const check = analyzeFrameReadiness(rgbs, this.prevRGBs, p1Centers);
          this.prevRGBs = rgbs;

          const aiSteady = !useAiVerts || (this.aiConfidence >= 0.70 && this.vertexMotion < 0.032);
          if (check.ready && aiSteady) {
            if (!this.holdStartTime) this.holdStartTime = now;
            const progress = (now - this.holdStartTime) / AUTO_HOLD_MS;
            this._setProgress(progress);
            this._setStatus(useAiVerts ? 'Cube locked — hold steady…' : check.message, true);
            if (progress >= 1) {
              this.holdStartTime = null;
              this._setProgress(0);
              this.captureFromVideo(true);
              return;
            }
          } else {
            this.holdStartTime = null;
            this._setProgress(0);
            this._setStatus(
              !aiSteady ? 'Cube found — hold camera steady' : check.message,
              false
            );
          }
        }
      }
    }

    // In AI Track mode when searching, show a subtle dashed guide instead of dimming the screen
    if (this.aiTrack && !useAiVerts) {
      this._drawSearchingGuide(ctx, vertices);
      return;
    }

    // Dim outside the detected/manual hexagon subtly
    ctx.save();
    ctx.fillStyle = 'rgba(2, 6, 23, 0.36)';
    ctx.beginPath();
    ctx.rect(0, 0, w, h);
    const outer = ['T', 'TR', 'BR', 'B', 'BL', 'TL'];
    ctx.moveTo(vertices[outer[0]].x, vertices[outer[0]].y);
    for (let i = 1; i < outer.length; i++) {
      ctx.lineTo(vertices[outer[i]].x, vertices[outer[i]].y);
    }
    ctx.closePath();
    ctx.fill('evenodd');
    ctx.restore();

    this._drawHexGuide(
      ctx,
      this.activePhoto,
      vertices,
      this.latestDots,
      Boolean(this.holdStartTime) || useAiVerts
    );
  }

  _drawSearchingGuide(ctx, vertices) {
    ctx.save();
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
    ctx.lineWidth = 2.5;
    ctx.setLineDash([10, 8]);
    const outer = ['T', 'TR', 'BR', 'B', 'BL', 'TL'];
    ctx.beginPath();
    ctx.moveTo(vertices[outer[0]].x, vertices[outer[0]].y);
    for (let i = 1; i < outer.length; i++) ctx.lineTo(vertices[outer[i]].x, vertices[outer[i]].y);
    ctx.closePath();
    ctx.stroke();

    for (const rib of ['TR', 'TL', 'B']) {
      ctx.beginPath();
      ctx.moveTo(vertices.C.x, vertices.C.y);
      ctx.lineTo(vertices[rib].x, vertices[rib].y);
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawHexGuide(ctx, photoNumber, vertices, dotRGBs = null, highlightSteady = false) {
    const defs = PHOTO_FACE_QUADS[photoNumber];
    const strokeMain = highlightSteady ? '#34d399' : '#fbbf24';

    // Draw 3x3 grid lines per face
    ctx.save();
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.55)';
    ctx.lineWidth = 1.6;
    for (const def of defs) {
      const [k00, k10, k11, k01] = def.quad;
      const p00 = vertices[k00];
      const p10 = vertices[k10];
      const p11 = vertices[k11];
      const p01 = vertices[k01];
      for (const t of [1 / 3, 2 / 3]) {
        const a = bilerpQuad(p00, p10, p11, p01, t, 0);
        const b = bilerpQuad(p00, p10, p11, p01, t, 1);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        const c = bilerpQuad(p00, p10, p11, p01, 0, t);
        const d = bilerpQuad(p00, p10, p11, p01, 1, t);
        ctx.beginPath();
        ctx.moveTo(c.x, c.y);
        ctx.lineTo(d.x, d.y);
        ctx.stroke();
      }
    }

    // Outer hexagon + center Y-ribs
    ctx.strokeStyle = strokeMain;
    ctx.lineWidth = highlightSteady ? 4 : 3;
    ctx.lineJoin = 'round';
    const outer = ['T', 'TR', 'BR', 'B', 'BL', 'TL'];
    ctx.beginPath();
    ctx.moveTo(vertices[outer[0]].x, vertices[outer[0]].y);
    for (let i = 1; i < outer.length; i++) ctx.lineTo(vertices[outer[i]].x, vertices[outer[i]].y);
    ctx.closePath();
    ctx.stroke();

    for (const rib of ['TR', 'TL', 'B']) {
      ctx.beginPath();
      ctx.moveTo(vertices.C.x, vertices.C.y);
      ctx.lineTo(vertices[rib].x, vertices[rib].y);
      ctx.stroke();
    }

    // Sample dots (tinted with live detected RGB so alignment is instantly obvious!)
    const points = getPhotoSamplePoints(photoNumber, vertices);
    points.forEach((pt, idx) => {
      const r = Math.max(4, pt.radius * (pt.isCenter ? 1.0 : 0.78));
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      if (dotRGBs && dotRGBs[idx]) {
        ctx.fillStyle = rgbToHex(dotRGBs[idx]);
        ctx.fill();
        ctx.strokeStyle = pt.isCenter ? '#fff' : 'rgba(15, 23, 42, 0.9)';
        ctx.lineWidth = pt.isCenter ? 2.4 : 1.5;
        ctx.stroke();
      } else {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    });

    // Subtle face labels on the 3 centers
    ctx.font = '700 12px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const labels = photoNumber === 1
      ? [
          { idx: 4, text: 'TOP' },
          { idx: 13, text: 'FRONT' },
          { idx: 22, text: 'RIGHT' }
        ]
      : [
          { idx: 4, text: 'BOT' },
          { idx: 13, text: 'LEFT' },
          { idx: 22, text: 'BACK' }
        ];
    for (const lb of labels) {
      const pt = points[lb.idx];
      ctx.fillStyle = 'rgba(2, 6, 23, 0.72)';
      const tw = 44;
      const th = 18;
      ctx.beginPath();
      ctx.roundRect(pt.x - tw / 2, pt.y - pt.radius * 2.1 - th / 2, tw, th, 6);
      ctx.fill();
      ctx.fillStyle = '#fde68a';
      ctx.fillText(lb.text, pt.x, pt.y - pt.radius * 2.1);
    }

    ctx.restore();
  }

  captureFromVideo(isAuto = false) {
    if (!this.video || this.video.readyState < 2 || this.video.videoWidth === 0) {
      return;
    }

    const { w, h } = this._syncOverlaySize();
    const vw = this.video.videoWidth;
    const vh = this.video.videoHeight;
    const crop = getCoverCrop(vw, vh, w, h);

    // Save high-res cropped snapshot matching the exact screen framing
    const snapW = 720;
    const snapH = Math.max(1, Math.round((h / Math.max(w, 1)) * snapW));
    const canvas = document.createElement('canvas');
    canvas.width = snapW;
    canvas.height = snapH;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(this.video, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, snapW, snapH);

    const useAiVerts = this.aiTrack && this.aiDetected && Boolean(this.trackedNormVerts);
    const vertices = useAiVerts
      ? scaleVertices(this.trackedNormVerts, snapW, snapH)
      : createDefaultHexVertices(snapW, snapH, this.hexScale);
    const photoNumber = this.activePhoto;
    const imageData = ctx.getImageData(0, 0, snapW, snapH);
    const samples = samplePhotoStickers(imageData, photoNumber, vertices);

    this.photos[photoNumber] = {
      dataUrl: canvas.toDataURL('image/jpeg', 0.86),
      annotatedUrl: this.buildAnnotatedUrl(canvas, photoNumber, vertices, samples),
      canvas,
      width: snapW,
      height: snapH,
      vertices,
      samples
    };

    playCaptureChime(photoNumber);
    this._triggerFlash();

    if (photoNumber === 1) {
      this.activePhoto = 2;
      this.prevRGBs = null;
      this.holdStartTime = null;
      this.aiDetected = false;
      this.trackedNormVerts = null;
      this.cooldownUntil = performance.now() + POST_P1_COOLDOWN;
      this._updateShotHud();
      this._setStatus(
        isAuto ? 'Got Photo 1! Flip top → bottom for Photo 2' : 'Photo 1 saved — flip cube for Photo 2',
        false
      );
      this.onPhotosChanged(this.photos, this.activePhoto);
    } else {
      this._updateShotHud();
      this._setStatus('Both photos captured!', true);
      this.onPhotosChanged(this.photos, this.activePhoto);
      this.onBothCaptured();
    }
  }

  // Fallback / native camera upload path: runs AI auto-detect on the uploaded image
  // so all 7 corners pre-snap onto the cube before opening the calibration overlay!
  loadImageFile(file, photoNumber = this.activePhoto) {
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = async () => {
        const maxDim = 960;
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const cw = Math.max(1, Math.round(img.width * scale));
        const ch = Math.max(1, Math.round(img.height * scale));
        const canvas = document.createElement('canvas');
        canvas.width = cw;
        canvas.height = ch;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        ctx.drawImage(img, 0, 0, cw, ch);

        let vertices = createDefaultHexVertices(cw, ch, this.hexScale);
        try {
          const det = await this.detector.detectOnCanvas(canvas);
          if (det?.detected && det.vertices) {
            vertices = det.vertices;
          }
        } catch {
          // Fall back to default hex if detector busy/unavailable
        }
        this.openCalibrationForBuffer(photoNumber, canvas, vertices, true);
      };
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
  }

  openCalibration(photoNumber) {
    const photo = this.photos[photoNumber];
    if (!photo) return;
    const vertsCopy = {};
    for (const k of VERTEX_KEYS) {
      vertsCopy[k] = { x: photo.vertices[k].x, y: photo.vertices[k].y };
    }
    this.openCalibrationForBuffer(photoNumber, photo.canvas, vertsCopy, false);
  }

  openCalibrationForBuffer(photoNumber, canvas, vertices, isNewUpload) {
    this.calState = {
      photoNumber,
      canvas,
      canvasW: canvas.width,
      canvasH: canvas.height,
      vertices,
      dragKey: null,
      isNewUpload
    };
    this.calCanvas.width = canvas.width;
    this.calCanvas.height = canvas.height;
    this.calTitle.textContent = `Drag corners to match Photo ${photoNumber} (${photoNumber === 1 ? 'U•F•R' : 'D•L•B'})`;
    this.calOverlay.classList.remove('hidden');
    this._drawCalibration();
  }

  _drawCalibration() {
    if (!this.calState) return;
    const { canvas, photoNumber, vertices } = this.calState;
    const ctx = this.calCtx;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(canvas, 0, 0);

    // Sample live at current vertex positions
    const imgData = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, canvas.width, canvas.height);
    const samples = samplePhotoStickers(imgData, photoNumber, vertices);
    this._drawHexGuide(ctx, photoNumber, vertices, samples.map((s) => s.rgb), false);

    // Draw draggable vertex handles
    const handleR = Math.max(12, canvas.width * 0.024);
    for (const k of VERTEX_KEYS) {
      const v = vertices[k];
      ctx.beginPath();
      ctx.arc(v.x, v.y, handleR, 0, Math.PI * 2);
      ctx.fillStyle = k === 'C' ? '#38bdf8' : '#fbbf24';
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = '#0f172a';
      ctx.stroke();
    }
  }

  buildAnnotatedUrl(srcCanvas, photoNumber, vertices, samples) {
    const out = document.createElement('canvas');
    out.width = srcCanvas.width;
    out.height = srcCanvas.height;
    const ctx = out.getContext('2d');
    ctx.drawImage(srcCanvas, 0, 0);
    this._drawHexGuide(ctx, photoNumber, vertices, samples.map((s) => s.rgb), false);
    return out.toDataURL('image/jpeg', 0.82);
  }

  closeCalibration(commit) {
    if (!this.calState) return;
    const state = this.calState;
    this.calOverlay.classList.add('hidden');
    this.calState = null;

    if (!commit) return;

    const imgData = state.canvas
      .getContext('2d', { willReadFrequently: true })
      .getImageData(0, 0, state.canvasW, state.canvasH);
    const samples = samplePhotoStickers(imgData, state.photoNumber, state.vertices);

    this.photos[state.photoNumber] = {
      dataUrl: state.canvas.toDataURL('image/jpeg', 0.86),
      annotatedUrl: this.buildAnnotatedUrl(state.canvas, state.photoNumber, state.vertices, samples),
      canvas: state.canvas,
      width: state.canvasW,
      height: state.canvasH,
      vertices: state.vertices,
      samples
    };

    if (state.photoNumber === 1 && !this.photos[2]) {
      this.activePhoto = 2;
      this._updateShotHud();
    }
    this._updateShotHud();
    this.onPhotosChanged(this.photos, this.activePhoto);
    if (this.photos[1] && this.photos[2]) {
      this.onBothCaptured();
    }
  }
}
