import {
  FACE_ORDER,
  FACE_OFFSET,
  CENTER_INDEX,
  FACE_COLOR_META,
  SOLVED_STRING,
  countFacelets,
  validateCubeState,
  getDemoScramble,
  getYellowCrossPreset
} from './cube/model.js';
import { classifyAllStickers } from './cube/colorClassifier.js';
import { SolverClient } from './cube/solverClient.js';
import { CameraScanner } from './scanner/cameraScanner.js';
import { CubeViewer3D } from './viewer/cubeViewer3d.js';

// ===========================================================================
// App State
// ===========================================================================
const state = {
  view: 'scan', // 'scan' | 'review' | 'solve'
  facelets: SOLVED_STRING,
  colorMeta: FACE_COLOR_META,
  selectedBrush: 'U',
  presetSolution: null, // optional pre-built solution + stages (e.g. Yellow Cross 34 moves)
  solutionMoves: [],
  solutionStages: [],
  isSolving: false,
  hasReviewData: false,
  hasSolution: false
};

const solver = new SolverClient();
let mainViewer = null;
let reviewViewer = null;
let scanner = null;

// Elements
const views = {
  scan: document.getElementById('view-scan'),
  review: document.getElementById('view-review'),
  solve: document.getElementById('view-solve')
};
const navPills = Array.from(document.querySelectorAll('.mode-pill'));
const navReview = document.getElementById('nav-review');
const navSolve = document.getElementById('nav-solve');
const engineToast = document.getElementById('engine-toast');
const engineToastText = document.getElementById('engine-toast-text');

const btnGoReview = document.getElementById('btn-go-review');
const btnSolveNow = document.getElementById('btn-solve-now');
const btnSolveLabel = document.getElementById('btn-solve-label');
const paletteEl = document.getElementById('color-palette');
const netEl = document.getElementById('cube-net');
const validationBanner = document.getElementById('validation-banner');
const validationText = document.getElementById('validation-text');
const photoPreviewCard = document.getElementById('photo-preview-card');
const reviewImg1 = document.getElementById('review-img-1');
const reviewImg2 = document.getElementById('review-img-2');
const btnAdjustP1 = document.getElementById('btn-adjust-p1');
const btnAdjustP2 = document.getElementById('btn-adjust-p2');

// Solve View Elements
const btnPlay = document.getElementById('btn-play');
const iconPlay = document.getElementById('icon-play');
const iconPause = document.getElementById('icon-pause');
const labelPlay = document.getElementById('label-play');
const btnPrev = document.getElementById('btn-prev');
const btnNext = document.getElementById('btn-next');
const btnReset = document.getElementById('btn-reset');
const speedSlider = document.getElementById('speed-slider');
const speedLabel = document.getElementById('speed-label');
const moveStripEl = document.getElementById('move-strip');
const solutionSummaryTitle = document.getElementById('solution-summary-title');
const solvedBanner = document.getElementById('solved-banner');
const gripPill = document.getElementById('grip-pill');
const calloutBadge = document.getElementById('callout-badge');
const calloutStage = document.getElementById('callout-stage');
const calloutStepCount = document.getElementById('callout-step-count');
const calloutAction = document.getElementById('callout-action');
const calloutNote = document.getElementById('callout-note');
const camChips = Array.from(document.querySelectorAll('.cam-chip'));

// ===========================================================================
// Navigation
// ===========================================================================
function switchView(name) {
  state.view = name;
  Object.entries(views).forEach(([k, el]) => {
    el.classList.toggle('is-active', k === name);
  });
  navPills.forEach((p) => p.classList.toggle('is-active', p.dataset.step === name));

  if (name === 'scan') {
    scanner.start();
  } else {
    scanner.stop();
  }

  if (name === 'review') {
    ensureReviewViewer();
    renderReviewUI();
    requestAnimationFrame(() => reviewViewer?.resize());
  }

  if (name === 'solve') {
    ensureMainViewer();
    requestAnimationFrame(() => mainViewer?.resize());
  }
}

function updateNavAvailability() {
  navReview.disabled = !state.hasReviewData;
  navSolve.disabled = !state.hasSolution;
}

// ===========================================================================
// Scanner Integration
// ===========================================================================
function updatePhotoSlots(photos, activePhoto) {
  for (const num of [1, 2]) {
    const slot = document.getElementById(`slot-${num}`);
    const thumb = document.getElementById(`slot-${num}-thumb`);
    const retake = document.getElementById(`btn-retake-${num}`);
    const photo = photos[num];

    slot.classList.toggle('is-active', activePhoto === num && !(photos[1] && photos[2]));
    slot.classList.toggle('is-done', Boolean(photo));

    if (photo) {
      thumb.innerHTML = `<img src="${photo.dataUrl}" alt="Photo ${num}" />`;
      retake.classList.remove('hidden');
    } else {
      thumb.innerHTML = `<span class="slot-placeholder">${num}</span>`;
      retake.classList.add('hidden');
    }
  }

  const bothReady = Boolean(photos[1] && photos[2]);
  btnGoReview.disabled = !bothReady;
  btnAdjustP1.classList.toggle('hidden', !photos[1]);
  btnAdjustP2.classList.toggle('hidden', !photos[2]);

  if (bothReady) {
    photoPreviewCard.classList.remove('hidden');
    reviewImg1.src = photos[1].annotatedUrl || photos[1].dataUrl;
    reviewImg2.src = photos[2].annotatedUrl || photos[2].dataUrl;
  } else {
    photoPreviewCard.classList.add('hidden');
  }
}

function processTwoPhotosIntoReview() {
  const p1 = scanner.photos[1];
  const p2 = scanner.photos[2];
  if (!p1 || !p2) return;

  try {
    const allSamples = [...p1.samples, ...p2.samples];
    const classified = classifyAllStickers(allSamples);

    state.facelets = classified.facelets;
    state.colorMeta = classified.faceColors;
    state.presetSolution = null;
    state.hasReviewData = true;
    updateNavAvailability();
    switchView('review');
  } catch (err) {
    showEngineToast(`Scan error: ${err.message}`);
    setTimeout(() => hideEngineToast(), 3000);
  }
}

// ===========================================================================
// Review View (Palette + 2D Net + Live 3D Preview)
// ===========================================================================
function ensureReviewViewer() {
  if (reviewViewer) return;
  const box = document.getElementById('review-preview-container');
  reviewViewer = new CubeViewer3D(box, { interactive: true, showLabels: false });
}

function renderPalette() {
  const counts = countFacelets(state.facelets);
  paletteEl.innerHTML = '';

  for (const f of FACE_ORDER) {
    const meta = state.colorMeta[f] || FACE_COLOR_META[f];
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'swatch-btn' + (state.selectedBrush === f ? ' is-selected' : '');
    const countWrong = counts[f] !== 9;
    btn.innerHTML = `
      <span class="swatch-dot" style="background:${meta.hex}"></span>
      <span>${meta.name}</span>
      <span class="swatch-count ${countWrong ? 'is-wrong' : ''}">${counts[f]}/9</span>
    `;
    btn.addEventListener('click', () => {
      state.selectedBrush = f;
      renderPalette();
    });
    paletteEl.appendChild(btn);
  }
}

// Unfolded cross net layout:
//       [ U ]
// [ L ] [ F ] [ R ] [ B ]
//       [ D ]
const NET_POSITIONS = [
  { face: 'U', row: 1, col: 2 },
  { face: 'L', row: 2, col: 1 },
  { face: 'F', row: 2, col: 2 },
  { face: 'R', row: 2, col: 3 },
  { face: 'B', row: 2, col: 4 },
  { face: 'D', row: 3, col: 2 }
];

const NET_FACE_TITLES = {
  U: 'U',
  L: 'L',
  F: 'F',
  R: 'R',
  B: 'B',
  D: 'D'
};

function renderNet() {
  netEl.innerHTML = '';
  const centerSet = new Set(Object.values(CENTER_INDEX));

  for (const pos of NET_POSITIONS) {
    const faceDiv = document.createElement('div');
    faceDiv.className = 'net-face';
    faceDiv.style.gridRow = String(pos.row);
    faceDiv.style.gridColumn = String(pos.col);

    const base = FACE_OFFSET[pos.face];
    for (let i = 0; i < 9; i++) {
      const idx = base + i;
      const stickerFace = state.facelets[idx];
      const meta = state.colorMeta[stickerFace] || FACE_COLOR_META[stickerFace];
      const isCenter = centerSet.has(idx);

      const cell = document.createElement('button');
      cell.type = 'button';
      cell.className = 'net-cell' + (isCenter ? ' is-center' : '');
      cell.style.background = meta.hex;
      cell.title = isCenter ? `${pos.face} center (fixed)` : `${pos.face} sticker #${i + 1}`;
      if (isCenter) {
        cell.textContent = NET_FACE_TITLES[pos.face];
        cell.style.fontSize = '10px';
        cell.style.fontWeight = '900';
        cell.style.color = isLightHex(meta.hex) ? 'rgba(15,23,42,0.75)' : 'rgba(255,255,255,0.9)';
      } else {
        cell.addEventListener('click', () => {
          const arr = state.facelets.split('');
          arr[idx] = state.selectedBrush;
          state.facelets = arr.join('');
          state.presetSolution = null;
          renderReviewUI();
        });
      }
      faceDiv.appendChild(cell);
    }

    netEl.appendChild(faceDiv);
  }
}

function isLightHex(hex) {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16) || 0;
  const g = parseInt(clean.slice(2, 4), 16) || 0;
  const b = parseInt(clean.slice(4, 6), 16) || 0;
  return 0.299 * r + 0.587 * g + 0.114 * b > 155;
}

function renderReviewUI() {
  renderPalette();
  renderNet();

  const check = validateCubeState(state.facelets, state.colorMeta);
  if (check.valid) {
    validationBanner.className = 'validation-banner is-ok';
    validationText.textContent = check.solved
      ? 'Cube is already solved! Press Solve Cube to view it in 3D.'
      : 'Valid cube state! All 54 stickers match a solvable Rubik’s Cube.';
    btnSolveNow.disabled = state.isSolving;
    btnSolveLabel.textContent = state.isSolving
      ? 'Solving…'
      : check.solved
        ? 'Open 3D View'
        : 'Solve Cube';
  } else {
    validationBanner.className = 'validation-banner is-err';
    validationText.textContent = check.error;
    btnSolveNow.disabled = true;
    btnSolveLabel.textContent = 'Fix Colors to Solve';
  }

  reviewViewer?.loadState(state.facelets, { colorMeta: state.colorMeta });
}

// ===========================================================================
// Solver Execution + 3D Solution Viewer
// ===========================================================================
function ensureMainViewer() {
  if (mainViewer) return;
  const container = document.getElementById('canvas-container');
  mainViewer = new CubeViewer3D(container, {
    interactive: true,
    showLabels: true,
    onStepChange: (info) => updateSolveHUD(info)
  });
}

let movePillEls = [];

function renderMoveStrip(moves) {
  moveStripEl.innerHTML = '';
  movePillEls = [];

  if (moves.length === 0) {
    moveStripEl.innerHTML = '<span class="muted-sm">Already solved — 0 moves needed!</span>';
    return;
  }

  moves.forEach((move, idx) => {
    const stepNum = idx + 1;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'move-pill';
    btn.textContent = move;
    btn.addEventListener('click', () => mainViewer?.jumpTo(stepNum));
    moveStripEl.appendChild(btn);
    movePillEls.push(btn);
  });
}

function updateSolveHUD(info) {
  // Play / Pause
  if (info.isPlaying) {
    iconPlay.classList.add('hidden');
    iconPause.classList.remove('hidden');
    labelPlay.textContent = 'Pause';
  } else {
    iconPlay.classList.remove('hidden');
    iconPause.classList.add('hidden');
    labelPlay.textContent =
      info.totalSteps > 0 && info.currentStep === info.totalSteps ? 'Replay' : 'Play';
  }

  btnPrev.disabled = info.currentStep === 0 || info.isAnimating;
  btnNext.disabled = info.currentStep === info.totalSteps || info.isAnimating;

  // Move pills
  movePillEls.forEach((btn, idx) => {
    const stepNum = idx + 1;
    btn.classList.toggle('is-current', stepNum === info.currentStep);
    btn.classList.toggle('is-done', stepNum < info.currentStep);
  });

  // Auto-scroll current move pill into view on mobile
  const activePill = movePillEls[info.currentStep - 1];
  if (activePill) {
    activePill.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'smooth' });
  }

  // Callout
  calloutStepCount.textContent = `${info.currentStep} / ${info.totalSteps}`;
  if (info.totalSteps === 0) {
    calloutBadge.textContent = '✓';
    calloutStage.textContent = 'Already Solved';
    calloutAction.textContent = 'All 6 faces match!';
    calloutNote.textContent = 'Start a new scan to solve another scramble.';
  } else if (info.currentStep === 0) {
    calloutBadge.textContent = '•';
    calloutStage.textContent = 'Starting Position';
    calloutAction.textContent = 'Press Play or Next to begin';
    calloutNote.textContent = 'Hold the cube with your Photo 1 faces at Top, Front, and Right.';
  } else {
    calloutBadge.textContent = info.move;
    calloutStage.textContent = info.stageTitle;
    calloutAction.textContent = `${info.move} — ${info.description}`;
    calloutNote.textContent = info.stageNote;
  }

  solvedBanner.classList.toggle('hidden', !info.isSolved);
  gripPill.textContent =
    `Hold ${state.colorMeta.U?.name ?? 'Top'} on Top, ${state.colorMeta.F?.name ?? 'Front'} in Front, ${state.colorMeta.R?.name ?? 'Right'} on Right.`;
}

async function solveCurrentCube() {
  const check = validateCubeState(state.facelets, state.colorMeta);
  if (!check.valid) return;

  let moves = [];
  let stages = [];
  let label = 'Kociemba Solution';

  if (state.presetSolution) {
    moves = state.presetSolution.solution;
    stages = state.presetSolution.stages || [];
    label = `${moves.length}-Move Solution`;
  } else if (check.solved) {
    moves = [];
    label = 'Already Solved';
  } else {
    state.isSolving = true;
    btnSolveNow.disabled = true;
    btnSolveLabel.textContent = 'Solving…';
    showEngineToast('Computing optimal solution…');

    try {
      const res = await solver.solve(state.facelets);
      moves = res.moves;
      label = `${moves.length}-Move Solution (${res.ms} ms)`;
    } catch (err) {
      validationBanner.className = 'validation-banner is-err';
      validationText.textContent = `Could not solve: ${err.message}`;
      state.isSolving = false;
      btnSolveNow.disabled = false;
      btnSolveLabel.textContent = 'Solve Cube';
      hideEngineToast();
      return;
    } finally {
      state.isSolving = false;
    }
    hideEngineToast();
  }

  state.solutionMoves = moves;
  state.solutionStages = stages;
  state.hasSolution = true;
  updateNavAvailability();

  solutionSummaryTitle.textContent = label;
  renderMoveStrip(moves);
  ensureMainViewer();
  mainViewer.loadState(state.facelets, {
    colorMeta: state.colorMeta,
    moves,
    stages
  });
  switchView('solve');
}

function showEngineToast(msg) {
  engineToastText.textContent = msg;
  engineToast.classList.remove('hidden');
}

function hideEngineToast() {
  engineToast.classList.add('hidden');
}

// ===========================================================================
// Initialization & Event Bindings
// ===========================================================================
function init() {
  scanner = new CameraScanner({
    onPhotosChanged: updatePhotoSlots,
    onBothCaptured: () => {
      setTimeout(() => processTwoPhotosIntoReview(), 350);
    }
  });

  // Warm up Kociemba tables in the background right away so solving feels instant!
  solver.onStatus((st) => {
    if (st === 'initializing') showEngineToast('Preparing solver engine…');
    else if (st === 'ready' && !state.isSolving) hideEngineToast();
  });
  setTimeout(() => {
    solver.warmup().catch(() => {});
  }, 400);

  // Header step nav
  navPills.forEach((pill) => {
    pill.addEventListener('click', () => {
      if (pill.disabled) return;
      switchView(pill.dataset.step);
    });
  });

  // Scan view buttons
  document.getElementById('btn-retake-1').addEventListener('click', () => {
    scanner.openCalibration(1);
  });
  document.getElementById('btn-retake-2').addEventListener('click', () => {
    scanner.openCalibration(2);
  });
  btnGoReview.addEventListener('click', processTwoPhotosIntoReview);
  document.getElementById('btn-ready-review')?.addEventListener('click', processTwoPhotosIntoReview);

  document.getElementById('btn-manual-input').addEventListener('click', () => {
    state.facelets = SOLVED_STRING;
    state.colorMeta = FACE_COLOR_META;
    state.presetSolution = null;
    state.hasReviewData = true;
    updateNavAvailability();
    switchView('review');
  });

  document.getElementById('btn-load-demo').addEventListener('click', () => {
    state.facelets = getDemoScramble();
    state.colorMeta = FACE_COLOR_META;
    state.presetSolution = null;
    state.hasReviewData = true;
    updateNavAvailability();
    switchView('review');
  });

  document.getElementById('btn-load-yellow-cross').addEventListener('click', () => {
    const preset = getYellowCrossPreset();
    state.facelets = preset.facelets;
    state.colorMeta = FACE_COLOR_META;
    state.presetSolution = { solution: preset.solution, stages: preset.stages };
    state.hasReviewData = true;
    updateNavAvailability();
    solveCurrentCube();
  });

  // Review view buttons
  btnAdjustP1.addEventListener('click', () => {
    switchView('scan');
    scanner.openCalibration(1);
  });
  btnAdjustP2.addEventListener('click', () => {
    switchView('scan');
    scanner.openCalibration(2);
  });
  reviewImg1.style.cursor = 'pointer';
  reviewImg2.style.cursor = 'pointer';
  reviewImg1.addEventListener('click', () => {
    if (!scanner.photos[1]) return;
    switchView('scan');
    scanner.openCalibration(1);
  });
  reviewImg2.addEventListener('click', () => {
    if (!scanner.photos[2]) return;
    switchView('scan');
    scanner.openCalibration(2);
  });
  document.getElementById('btn-back-scan').addEventListener('click', () => switchView('scan'));
  btnSolveNow.addEventListener('click', solveCurrentCube);

  // Solve view controls
  btnPlay.addEventListener('click', () => mainViewer?.togglePlay());
  btnNext.addEventListener('click', () => mainViewer?.stepForward(false));
  btnPrev.addEventListener('click', () => mainViewer?.stepBackward());
  btnReset.addEventListener('click', () => mainViewer?.reset());

  speedSlider.addEventListener('input', (e) => {
    const level = parseInt(e.target.value, 10);
    mainViewer?.setSpeed(level);
    speedLabel.textContent = level === 1 ? 'Slow' : level === 3 ? 'Fast' : 'Normal';
  });

  camChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      camChips.forEach((c) => c.classList.remove('is-active'));
      chip.classList.add('is-active');
      mainViewer?.setCameraPreset(chip.dataset.cam);
    });
  });

  document.getElementById('btn-edit-colors').addEventListener('click', () => {
    mainViewer?.stopPlayback();
    switchView('review');
  });
  document.getElementById('btn-new-scan').addEventListener('click', () => {
    mainViewer?.stopPlayback();
    scanner.resetAll();
    switchView('scan');
  });

  // Keyboard shortcuts in Solve view
  window.addEventListener('keydown', (e) => {
    if (state.view !== 'solve' || e.target.tagName === 'INPUT') return;
    if (e.code === 'Space') { e.preventDefault(); mainViewer?.togglePlay(); }
    else if (e.code === 'ArrowRight') { e.preventDefault(); mainViewer?.stepForward(false); }
    else if (e.code === 'ArrowLeft') { e.preventDefault(); mainViewer?.stepBackward(); }
    else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); mainViewer?.reset(); }
  });

  updatePhotoSlots(scanner.photos, scanner.activePhoto);
  updateNavAvailability();
  scanner.start();
}

init();
