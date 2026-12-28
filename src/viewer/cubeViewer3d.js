// Interactive Three.js 3D Rubik's Cube viewer & mini preview.
// Reuses the polished look, rounded stickers, floating labels, studio lighting,
// and curved 3D turn arrow from the original Yellow Cross HTML viewer, upgraded
// to render ANY arbitrary 54-sticker URFDLB starting state and ANY move sequence!

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  FACE_COLOR_META,
  INVERSE_MOVE,
  MOVE_DESCRIPTIONS
} from '../cube/model.js';
import { faceletTo3DPoint } from '../cube/photoMapping.js';

const MOVE_CONFIG = {
  R:      { axis: 'x', layers: [1],         angle: -Math.PI / 2 },
  "R'":   { axis: 'x', layers: [1],         angle:  Math.PI / 2 },
  R2:     { axis: 'x', layers: [1],         angle: -Math.PI },
  R2_REV: { axis: 'x', layers: [1],         angle:  Math.PI },
  L:      { axis: 'x', layers: [-1],        angle:  Math.PI / 2 },
  "L'":   { axis: 'x', layers: [-1],        angle: -Math.PI / 2 },
  L2:     { axis: 'x', layers: [-1],        angle:  Math.PI },
  L2_REV: { axis: 'x', layers: [-1],        angle: -Math.PI },
  U:      { axis: 'y', layers: [1],         angle: -Math.PI / 2 },
  "U'":   { axis: 'y', layers: [1],         angle:  Math.PI / 2 },
  U2:     { axis: 'y', layers: [1],         angle: -Math.PI },
  U2_REV: { axis: 'y', layers: [1],         angle:  Math.PI },
  D:      { axis: 'y', layers: [-1],        angle:  Math.PI / 2 },
  "D'":   { axis: 'y', layers: [-1],        angle: -Math.PI / 2 },
  D2:     { axis: 'y', layers: [-1],        angle:  Math.PI },
  D2_REV: { axis: 'y', layers: [-1],        angle: -Math.PI },
  F:      { axis: 'z', layers: [1],         angle: -Math.PI / 2 },
  "F'":   { axis: 'z', layers: [1],         angle:  Math.PI / 2 },
  F2:     { axis: 'z', layers: [1],         angle: -Math.PI },
  F2_REV: { axis: 'z', layers: [1],         angle:  Math.PI },
  B:      { axis: 'z', layers: [-1],        angle:  Math.PI / 2 },
  "B'":   { axis: 'z', layers: [-1],        angle: -Math.PI / 2 },
  B2:     { axis: 'z', layers: [-1],        angle:  Math.PI },
  B2_REV: { axis: 'z', layers: [-1],        angle: -Math.PI },
  y:      { axis: 'y', layers: [-1, 0, 1],  angle: -Math.PI / 2 },
  "y'":   { axis: 'y', layers: [-1, 0, 1],  angle:  Math.PI / 2 }
};

const CAM_PRESETS = {
  default: new THREE.Vector3(4.3, 3.6, 4.7),
  top:     new THREE.Vector3(0.01, 6.9, 1.35),
  photo1:  new THREE.Vector3(4.4, 3.8, 4.4),
  photo2:  new THREE.Vector3(-4.4, -3.5, -4.4)
};

function createRoundedRectShape(size, radius) {
  const s = size / 2;
  const r = radius;
  const shape = new THREE.Shape();
  shape.moveTo(-s + r, -s);
  shape.lineTo(s - r, -s);
  shape.quadraticCurveTo(s, -s, s, -s + r);
  shape.lineTo(s, s - r);
  shape.quadraticCurveTo(s, s, s - r, s);
  shape.lineTo(-s + r, s);
  shape.quadraticCurveTo(-s, s, -s, s - r);
  shape.lineTo(-s, -s + r);
  shape.quadraticCurveTo(-s, -s, -s + r, -s);
  return shape;
}

function createFaceLabelSprite(text, textHex) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 72;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = 'rgba(15,23,42,0.78)';
  ctx.beginPath();
  ctx.roundRect(12, 10, 232, 52, 26);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.22)';
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.fillStyle = textHex;
  ctx.font = '700 28px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 128, 37);
  const tex = new THREE.CanvasTexture(canvas);
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(1.12, 0.31, 1);
  return sprite;
}

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export class CubeViewer3D {
  constructor(container, { interactive = true, showLabels = true, onStepChange } = {}) {
    this.container = container;
    this.showLabels = showLabels;
    this.onStepChange = onStepChange || (() => {});

    this.scene = new THREE.Scene();
    const w = container.clientWidth || 320;
    const h = container.clientHeight || 260;

    this.camera = new THREE.PerspectiveCamera(38, w / Math.max(h, 1), 0.1, 100);
    this.camera.position.copy(CAM_PRESETS.default);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.enableZoom = interactive;
    this.controls.minDistance = 4.4;
    this.controls.maxDistance = 12.0;
    this.controls.target.set(0, 0, 0);
    this.controls.update();

    // Studio lighting
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.85));
    const keyLight = new THREE.DirectionalLight(0xffffff, 0.92);
    keyLight.position.set(6, 10, 7);
    this.scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.48);
    fillLight.position.set(-7, -4, -6);
    this.scene.add(fillLight);
    const rimLight = new THREE.DirectionalLight(0xfef3c7, 0.35);
    rimLight.position.set(-4, 7, -5);
    this.scene.add(rimLight);

    this.cubeGroup = new THREE.Group();
    this.scene.add(this.cubeGroup);
    this.pivot = new THREE.Group();
    this.cubeGroup.add(this.pivot);

    if (showLabels) {
      const fLabel = createFaceLabelSprite('FRONT', '#f8fafc');
      fLabel.position.set(0, -1.88, 2.05);
      this.scene.add(fLabel);

      const rLabel = createFaceLabelSprite('RIGHT', '#93c5fd');
      rLabel.position.set(2.05, -1.88, 0);
      this.scene.add(rLabel);

      const tLabel = createFaceLabelSprite('TOP (U)', '#fde047');
      tLabel.position.set(0, 2.25, 0);
      this.scene.add(tLabel);
    }

    // Shared geometries & materials
    this.bodyGeo = new THREE.BoxGeometry(0.94, 0.94, 0.94);
    this.bodyMat = new THREE.MeshStandardMaterial({ color: 0x14171f, roughness: 0.56, metalness: 0.08 });
    this.stickerGeo = new THREE.ShapeGeometry(createRoundedRectShape(0.81, 0.11));

    // Turn arrow
    this.arrowGroup = new THREE.Group();
    this.arrowGroup.visible = false;
    this.scene.add(this.arrowGroup);
    this.arrowMat = new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide
    });

    this.cubies = [];
    this.initialFacelets = null;
    this.colorMeta = FACE_COLOR_META;
    this.moves = [];
    this.stages = [];
    this.currentStep = 0;
    this.isPlaying = false;
    this.playTimer = null;
    this.activeAnim = null;
    this.speedLevel = 2;

    this._rotMatrix = new THREE.Matrix4();
    this._disposed = false;
    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(container);

    this._animate = this._animate.bind(this);
    requestAnimationFrame(this._animate);
  }

  resize() {
    if (this._disposed) return;
    const w = this.container.clientWidth;
    const h = Math.max(this.container.clientHeight, 1);
    if (w === 0 || h === 0) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setCameraPreset(name) {
    const pos = CAM_PRESETS[name];
    if (!pos) return;
    this.camera.position.copy(pos);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  setSpeed(level) {
    this.speedLevel = level;
  }

  _getSpeed() {
    if (this.speedLevel === 1) return { duration: 680, pause: 340 };
    if (this.speedLevel === 3) return { duration: 200, pause: 95 };
    return { duration: 380, pause: 190 };
  }

  // Build cubies directly from ANY 54-char URFDLB facelet string.
  // Uses faceletTo3DPoint(face, row, col) so placement is mathematically identical to photoMapping.js!
  loadState(facelets, { colorMeta = FACE_COLOR_META, moves = [], stages = [] } = {}) {
    this.stopPlayback();
    this.activeAnim = null;
    this._hideTurnArrow();
    this.pivot.rotation.set(0, 0, 0);

    this.initialFacelets = facelets;
    this.colorMeta = colorMeta;
    this.moves = moves;
    this.stages = stages;
    this.currentStep = 0;

    this._buildCubiesFromFacelets(facelets, colorMeta);
    this.onStepChange(this._getStepInfo());
  }

  _buildCubiesFromFacelets(facelets, colorMeta) {
    for (const c of this.cubies) {
      if (c.parent) c.parent.remove(c);
    }
    this.cubies = [];

    // Index stickers by their cubie coordinate (x, y, z) and face direction
    const stickerMap = new Map();
    const faces = ['U', 'R', 'F', 'D', 'L', 'B'];
    let idx = 0;
    for (const face of faces) {
      for (let row = 0; row < 3; row++) {
        for (let col = 0; col < 3; col++) {
          const ch = facelets[idx++];
          const p = faceletTo3DPoint(face, row, col);
          const cx = Math.round(p.x === -1 || p.x === 1 ? p.x : p.x * 1.5);
          const cy = Math.round(p.y === -1 || p.y === 1 ? p.y : p.y * 1.5);
          const cz = Math.round(p.z === -1 || p.z === 1 ? p.z : p.z * 1.5);
          const key = `${cx},${cy},${cz}`;
          if (!stickerMap.has(key)) stickerMap.set(key, []);
          const colHex = colorMeta[ch]?.int ?? FACE_COLOR_META[ch]?.int ?? 0x888888;
          stickerMap.get(key).push({ face, color: colHex });
        }
      }
    }

    const offset = 0.474;
    for (let x = -1; x <= 1; x++) {
      for (let y = -1; y <= 1; y++) {
        for (let z = -1; z <= 1; z++) {
          const cubie = new THREE.Group();
          cubie.position.set(x, y, z);
          cubie.add(new THREE.Mesh(this.bodyGeo, this.bodyMat));

          const stickers = stickerMap.get(`${x},${y},${z}`) || [];
          for (const st of stickers) {
            const mat = new THREE.MeshStandardMaterial({
              color: st.color,
              roughness: 0.25,
              metalness: 0.04
            });
            const mesh = new THREE.Mesh(this.stickerGeo, mat);
            if (st.face === 'F') { mesh.position.z = offset; }
            else if (st.face === 'B') { mesh.position.z = -offset; mesh.rotation.y = Math.PI; }
            else if (st.face === 'R') { mesh.position.x = offset; mesh.rotation.y = Math.PI / 2; }
            else if (st.face === 'L') { mesh.position.x = -offset; mesh.rotation.y = -Math.PI / 2; }
            else if (st.face === 'U') { mesh.position.y = offset; mesh.rotation.x = -Math.PI / 2; }
            else if (st.face === 'D') { mesh.position.y = -offset; mesh.rotation.x = Math.PI / 2; }
            cubie.add(mesh);
          }

          this.cubeGroup.add(cubie);
          this.cubies.push(cubie);
        }
      }
    }
  }

  _snapCubie(cubie) {
    cubie.position.set(
      Math.round(cubie.position.x),
      Math.round(cubie.position.y),
      Math.round(cubie.position.z)
    );
    this._rotMatrix.makeRotationFromQuaternion(cubie.quaternion);
    const e = this._rotMatrix.elements;
    e[0] = Math.round(e[0]); e[1] = Math.round(e[1]); e[2] = Math.round(e[2]);
    e[4] = Math.round(e[4]); e[5] = Math.round(e[5]); e[6] = Math.round(e[6]);
    e[8] = Math.round(e[8]); e[9] = Math.round(e[9]); e[10] = Math.round(e[10]);
    cubie.quaternion.setFromRotationMatrix(this._rotMatrix);
  }

  _applyInstant(moveName) {
    const cfg = MOVE_CONFIG[moveName];
    if (!cfg) return;
    this.pivot.rotation.set(0, 0, 0);
    this.pivot.updateMatrixWorld();

    const layer = this.cubies.filter((c) => cfg.layers.includes(Math.round(c.position[cfg.axis])));
    layer.forEach((c) => this.pivot.attach(c));
    this.pivot.rotation[cfg.axis] = cfg.angle;
    this.pivot.updateMatrixWorld();
    layer.forEach((c) => {
      this.cubeGroup.attach(c);
      this._snapCubie(c);
    });
    this.pivot.rotation.set(0, 0, 0);
  }

  _showTurnArrow(moveName) {
    while (this.arrowGroup.children.length > 0) {
      const child = this.arrowGroup.children[0];
      if (child.geometry) child.geometry.dispose();
      this.arrowGroup.remove(child);
    }
    const cfg = MOVE_CONFIG[moveName];
    if (!cfg) {
      this.arrowGroup.visible = false;
      return;
    }

    const radius = cfg.layers.length === 3 ? 2.15 : 1.88;
    const arcSpan = Math.abs(cfg.angle) > Math.PI * 0.75 ? Math.PI * 0.78 : Math.PI * 0.48;
    const dir = Math.sign(cfg.angle);
    const points = [];
    const segs = 24;
    for (let i = 0; i <= segs; i++) {
      const a = -arcSpan / 2 + (arcSpan * i) / segs;
      const theta = dir > 0 ? a : -a;
      points.push(new THREE.Vector3(Math.cos(theta) * radius, Math.sin(theta) * radius, 0));
    }
    const curve = new THREE.CatmullRomCurve3(points);
    this.arrowGroup.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 24, 0.055, 10, false), this.arrowMat));

    const endPt = points[points.length - 1];
    const prevPt = points[points.length - 2];
    const tangent = new THREE.Vector3().subVectors(endPt, prevPt).normalize();
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.14, 0.32, 12), this.arrowMat);
    cone.position.copy(endPt);
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
    this.arrowGroup.add(cone);

    this.arrowGroup.rotation.set(0, 0, 0);
    this.arrowGroup.position.set(0, 0, 0);
    const offset = cfg.layers.length === 3 ? 0 : cfg.layers[0] * 1.05;
    if (cfg.axis === 'x') {
      this.arrowGroup.rotation.y = Math.PI / 2;
      this.arrowGroup.position.x = offset;
    } else if (cfg.axis === 'y') {
      this.arrowGroup.rotation.x = -Math.PI / 2;
      this.arrowGroup.position.y = offset;
    } else {
      this.arrowGroup.position.z = offset;
    }
    this.arrowGroup.visible = true;
  }

  _hideTurnArrow() {
    this.arrowGroup.visible = false;
  }

  _animateMove(moveName, durationMs, onComplete) {
    const cfg = MOVE_CONFIG[moveName];
    if (!cfg) {
      onComplete?.();
      return;
    }
    this.pivot.rotation.set(0, 0, 0);
    this.pivot.updateMatrixWorld();
    const layer = this.cubies.filter((c) => cfg.layers.includes(Math.round(c.position[cfg.axis])));
    layer.forEach((c) => this.pivot.attach(c));
    this._showTurnArrow(moveName);

    const isDouble = Math.abs(cfg.angle) > Math.PI * 0.75;
    this.activeAnim = {
      axis: cfg.axis,
      targetAngle: cfg.angle,
      layer,
      startTime: performance.now(),
      duration: isDouble ? Math.round(durationMs * 1.35) : durationMs,
      onComplete
    };
  }

  _getStepInfo() {
    const total = this.moves.length;
    const move = this.currentStep > 0 ? this.moves[this.currentStep - 1] : null;
    const stageObj =
      this.stages.find((s) => this.currentStep > s.start && this.currentStep <= s.end) || null;
    return {
      currentStep: this.currentStep,
      totalSteps: total,
      isPlaying: this.isPlaying,
      isAnimating: Boolean(this.activeAnim),
      isSolved: total === 0 || (this.currentStep === total && !this.activeAnim),
      move,
      description: move ? MOVE_DESCRIPTIONS[move] || move : '',
      stageTitle: stageObj?.title || (this.currentStep === 0 ? 'Starting Position' : 'Kociemba Solution'),
      stageNote:
        stageObj?.note ||
        (this.currentStep === 0
          ? 'Press Play or Next to follow the moves.'
          : 'Hold the same grip throughout every move.')
    };
  }

  togglePlay() {
    if (this.isPlaying) {
      this.stopPlayback();
      return;
    }
    if (this.moves.length === 0) return;
    if (this.currentStep === this.moves.length) {
      this.reset();
    }
    this.isPlaying = true;
    this.onStepChange(this._getStepInfo());
    this.stepForward(true);
  }

  stopPlayback() {
    this.isPlaying = false;
    if (this.playTimer) {
      clearTimeout(this.playTimer);
      this.playTimer = null;
    }
    this.onStepChange(this._getStepInfo());
  }

  stepForward(fromAuto = false) {
    if (this.activeAnim || this.currentStep >= this.moves.length) return;
    if (!fromAuto) this.stopPlayback();

    const move = this.moves[this.currentStep];
    this.currentStep++;
    this.onStepChange(this._getStepInfo());

    const sp = this._getSpeed();
    this._animateMove(move, sp.duration, () => {
      this._hideTurnArrow();
      this.onStepChange(this._getStepInfo());
      if (this.isPlaying) {
        if (this.currentStep < this.moves.length) {
          this.playTimer = setTimeout(() => this.stepForward(true), sp.pause);
        } else {
          this.stopPlayback();
        }
      }
    });
  }

  stepBackward() {
    if (this.activeAnim || this.currentStep <= 0) return;
    this.stopPlayback();
    const prevMove = this.moves[this.currentStep - 1];
    const inv = INVERSE_MOVE[prevMove];
    this.currentStep--;
    this.onStepChange(this._getStepInfo());

    const sp = this._getSpeed();
    this._animateMove(inv, sp.duration, () => {
      this._hideTurnArrow();
      this.onStepChange(this._getStepInfo());
    });
  }

  reset() {
    this.stopPlayback();
    this.activeAnim = null;
    this._hideTurnArrow();
    this.pivot.rotation.set(0, 0, 0);
    if (this.initialFacelets) {
      this._buildCubiesFromFacelets(this.initialFacelets, this.colorMeta);
    }
    this.currentStep = 0;
    this.onStepChange(this._getStepInfo());
  }

  jumpTo(targetStep) {
    if (this.activeAnim || !this.initialFacelets) return;
    this.stopPlayback();
    this._hideTurnArrow();
    this._buildCubiesFromFacelets(this.initialFacelets, this.colorMeta);
    const clamped = Math.max(0, Math.min(this.moves.length, targetStep));
    for (let i = 0; i < clamped; i++) {
      this._applyInstant(this.moves[i]);
    }
    this.currentStep = clamped;
    this.onStepChange(this._getStepInfo());
  }

  _animate(now) {
    if (this._disposed) return;
    requestAnimationFrame(this._animate);

    if (this.activeAnim) {
      const t = Math.min((now - this.activeAnim.startTime) / this.activeAnim.duration, 1);
      const eased = easeInOutCubic(t);
      this.pivot.rotation[this.activeAnim.axis] = this.activeAnim.targetAngle * eased;
      if (t >= 1) {
        this.pivot.rotation[this.activeAnim.axis] = this.activeAnim.targetAngle;
        this.pivot.updateMatrixWorld();
        this.activeAnim.layer.forEach((c) => {
          this.cubeGroup.attach(c);
          this._snapCubie(c);
        });
        this.pivot.rotation.set(0, 0, 0);
        const done = this.activeAnim.onComplete;
        this.activeAnim = null;
        done?.();
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this._disposed = true;
    this.stopPlayback();
    this._resizeObserver.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode) {
      this.renderer.domElement.parentNode.removeChild(this.renderer.domElement);
    }
  }
}
