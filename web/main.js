import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";

// ---------------------------------------------------------------------------
// shared state
// ---------------------------------------------------------------------------
const C = {
  up: "#3ab7ff",
  down: "#ff8a2a",
  sens: "#f5d547",
  fb: "#b58cff",
  rec: "#7b8798",
};
const ROLE_NAME = ["rec", "sens", "up", "down", "fb"];
const STIM_TAU = 0.15; // s, display envelope for stimulation pulses
const TICK = 0.02; // s, server game tick
const MOTOR_HZ = 30; // gain-corrected Hz scale for motor bars and paddle haze

let layout = null;
let frame = null;
const sensLevel = new Float32Array(64);
const fbLevel = new Float32Array(64);
const trail = [];
let hitFlash = 0;
let userFlash = 0;
let missMark = null; // { y, life, side: "left" | "right" }
let mode = "observe";
let requestedMode = null; // set on click until the server confirms it
function syncMode(serverMode) {
  if (!serverMode) return;
  if (requestedMode) {
    if (serverMode === requestedMode) requestedMode = null;
  } else if (serverMode !== mode) setModeUI(serverMode);
}
let paused = false;
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// simulation worker
// ---------------------------------------------------------------------------
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
worker.onmessage = ({ data: m }) => {
  if (m.type === "layout") onLayout(m);
  else if (m.type === "settings") onSettings(m);
  else if (m.type === "frame") onFrame(m);
  else if (m.type === "error") $("status").textContent = m.message.toUpperCase();
};
function send(obj) {
  worker.postMessage(obj);
}

function onLayout(m) {
  layout = m;
  $("neurons").textContent = `${m.neurons} NEURONS`;
  buildMEA(m);
  $("status").classList.add("hidden");
}

function onSettings(m) {
  if (m.ballSpeed !== undefined && document.activeElement !== $("ballSpeed")) {
    $("ballSpeed").value = m.ballSpeed;
  }
  if (m.paddleSize !== undefined && document.activeElement !== $("paddleSize")) {
    $("paddleSize").value = m.paddleSize;
  }
  syncMode(m.mode);
  if (m.paused !== undefined) {
    paused = m.paused;
    $("pause").textContent = paused ? "RESUME" : "PAUSE";
    $("pause").classList.toggle("on", paused);
  }
  showSliderValues();
}

function onFrame(f) {
  const decay = Math.exp(-TICK / STIM_TAU);
  for (let i = 0; i < 64; i++) {
    sensLevel[i] = sensLevel[i] * decay + f.sens[i];
    fbLevel[i] = fbLevel[i] * decay + f.fb[i];
  }
  if (f.event === 1) hitFlash = 1;
  if (f.event === 4) userFlash = 1;
  if (f.event === 2) missMark = { y: f.ball[1], life: 1, side: "right" };
  if (f.event === 3) missMark = { y: f.ball[1], life: 1, side: "left" };
  syncMode(f.mode);
  if (!f.waiting) {
    trail.push([f.ball[0], f.ball[1]]);
    if (trail.length > 10) trail.shift();
  } else trail.length = 0;
  frame = f;
  $("hits").textContent = f.hits;
  $("misses").textContent = f.misses;
  $("rally").textContent = f.rally;
  $("best").textContent = f.best;
  $("time").textContent = f.t.toFixed(1);
}

// ---------------------------------------------------------------------------
// controls
// ---------------------------------------------------------------------------
function showSliderValues() {
  $("ballSpeedVal").textContent = Number($("ballSpeed").value).toFixed(2);
  $("paddleSizeVal").textContent = Number($("paddleSize").value).toFixed(2);
}
const timers = {};
for (const id of ["ballSpeed", "paddleSize"]) {
  $(id).addEventListener("input", () => {
    showSliderValues();
    clearTimeout(timers[id]);
    timers[id] = setTimeout(() => send({ [id]: Number($(id).value) }), 40);
  });
}
$("pause").onclick = () => send({ cmd: "pause", value: !paused });

// observe <-> play with (the culture keeps running untouched)
function setModeUI(m) {
  mode = m;
  for (const [id, val] of [["modeObserve", "observe"], ["modePlay", "play"]]) {
    $(id).classList.toggle("on", m === val);
    $(id).setAttribute("aria-checked", String(m === val));
  }
  $("howto").classList.toggle("hidden", m !== "play");
  if (m !== "play") setUserDir(0, true);
}
for (const [id, val] of [["modeObserve", "observe"], ["modePlay", "play"]]) {
  $(id).onclick = (e) => {
    e.currentTarget.blur();
    if (val !== mode) {
      setModeUI(val);
      requestedMode = val;
      send({ mode: val });
    }
  };
}

// keyboard: W / ArrowUp = up, S / ArrowDown = down
const UP_KEYS = new Set(["w", "W", "ArrowUp"]);
const DOWN_KEYS = new Set(["s", "S", "ArrowDown"]);
const held = { up: false, down: false };
let userDir = 0;
function setUserDir(d, force = false) {
  if (d !== userDir || force) {
    userDir = d;
    send({ userDir: d });
  }
}
function onKey(e, isDown) {
  if (mode !== "play") return;
  const up = UP_KEYS.has(e.key);
  const down = DOWN_KEYS.has(e.key);
  if (!up && !down) return;
  e.preventDefault(); // keep arrows from scrolling or moving a focused slider
  if (up) held.up = isDown;
  if (down) held.down = isDown;
  if (isDown) $("howto").classList.add("hidden");
  setUserDir((held.up ? 1 : 0) - (held.down ? 1 : 0));
}
window.addEventListener("keydown", (e) => onKey(e, true), true);
window.addEventListener("keyup", (e) => onKey(e, false), true);
window.addEventListener("blur", () => {
  held.up = held.down = false;
  setUserDir(0);
});
$("howto").onclick = () => $("howto").classList.add("hidden");
$("reset").onclick = () => {
  sensLevel.fill(0);
  fbLevel.fill(0);
  trail.length = 0;
  send({ cmd: "reset" });
};
showSliderValues();

// ---------------------------------------------------------------------------
// pong (2D canvas)
// ---------------------------------------------------------------------------
const pc = $("pong");
const ctx = pc.getContext("2d");
let field = { x: 0, y: 0, w: 1, h: 1 };

function resizePong() {
  const wrap = pc.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  pc.width = Math.round(wrap.width * dpr);
  pc.height = Math.round(wrap.height * dpr);
  const aspect = 1.25;
  let w = pc.width * 0.94;
  let h = w / aspect;
  if (h > pc.height * 0.92) {
    h = pc.height * 0.92;
    w = h * aspect;
  }
  field = { x: (pc.width - w) / 2, y: (pc.height - h) / 2, w, h };
}
new ResizeObserver(resizePong).observe(pc.parentElement);

function rgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

function haze(cx, cy, r, color, a, clipTop, clipBottom) {
  if (a <= 0.005) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(field.x, clipTop, field.w + r, clipBottom - clipTop);
  ctx.clip();
  const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
  g.addColorStop(0, rgba(color, 0.9 * a));
  g.addColorStop(0.35, rgba(color, 0.35 * a));
  g.addColorStop(1, rgba(color, 0));
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.ellipse(cx, cy, r * 0.75, r, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

// 3x5 pixel glyphs for the rally counter / score
const DIGITS = [
  "111101101101111", "010110010010111", "111001111100111", "111001111001111", "101101111001001",
  "111100111001111", "111100111101111", "111001001001001", "111101111101111", "111101111001111",
];
const GLYPH = { "-": "000000111000000" };
function drawPixelNumber(n, cx, top, px) {
  const str = String(n);
  const gap = px;
  const w = str.length * 3 * px + (str.length - 1) * gap;
  let x0 = Math.round(cx - w / 2);
  for (const ch of str) {
    const bits = GLYPH[ch] || DIGITS[ch.charCodeAt(0) - 48];
    for (let i = 0; i < 15; i++) {
      if (bits[i] === "1") {
        ctx.fillRect(x0 + (i % 3) * px, Math.round(top + Math.floor(i / 3) * px), px, px);
      }
    }
    x0 += 3 * px + gap;
  }
}

function drawPong(dt) {
  const { x: fx, y: fy, w: fw, h: fh } = field;
  ctx.clearRect(0, 0, pc.width, pc.height);
  const u = fh / 100;

  // feedback stimulation tints the arena edge
  const fbA = frame && frame.fbMode ? (frame.fbMode === "hit" ? 0.55 : 0.3) : 0;
  ctx.lineWidth = Math.max(1, u * 0.25);
  ctx.strokeStyle = fbA ? rgba(C.fb, fbA) : "#151b26";
  ctx.strokeRect(fx, fy, fw, fh);

  const playing = mode === "play";
  // left wall (observe) - in play mode the user's paddle replaces it
  if (!playing) {
    ctx.fillStyle = "#c9d3e0";
    ctx.fillRect(fx - u * 0.9, fy, u * 0.9, fh);
  }

  if (!frame) return;
  const py = (y) => fy + (1 - y) * fh;

  // rally count (observe) or user - bot score (play)
  ctx.fillStyle = "rgba(238,243,249,0.85)";
  const big = playing ? `${frame.userScore}-${frame.botScore}` : frame.rally;
  drawPixelNumber(big, fx + fw / 2, fy + u * 4, Math.round(u * 2.6));
  const px = (x) => fx + x * fw;

  // user paddle
  if (playing) {
    const uw = u * 1.6;
    const uh = frame.paddleSize * fh;
    const ucy = py(frame.userPaddle);
    ctx.fillStyle = "#eef3f9";
    ctx.fillRect(fx, ucy - uh / 2, uw, uh);
    if (userFlash > 0) {
      ctx.globalCompositeOperation = "lighter";
      const g = ctx.createRadialGradient(fx + uw / 2, ucy, 0, fx + uw / 2, ucy, uh);
      g.addColorStop(0, `rgba(255,255,255,${0.45 * userFlash})`);
      g.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = g;
      ctx.fillRect(fx - uh, ucy - uh, uh * 2, uh * 2);
      ctx.globalCompositeOperation = "source-over";
    }
  }
  userFlash = Math.max(0, userFlash - dt * 3);

  // paddle + activity haze
  const pw = u * 1.6;
  const ph = frame.paddleSize * fh;
  const pcx = fx + fw - pw / 2;
  const pcy = py(frame.paddle);
  const top = pcy - ph / 2;
  const bot = pcy + ph / 2;
  // same gain-corrected signal the decoder and the motor bars use
  const act = (hz) => 1 - Math.exp(-hz / MOTOR_HZ);
  const tot = frame.upEff + frame.downEff;
  const share = tot > 0 ? frame.upEff / tot : 0.5;
  const aUp = act(frame.upEff) * (0.3 + 0.7 * share) * 1.3;
  const aDn = act(frame.downEff) * (0.3 + 0.7 * (1 - share)) * 1.3;
  const r = fh * 0.22 + ph * 0.25;
  ctx.globalCompositeOperation = "lighter";
  haze(pcx, top, r, C.up, Math.min(1, aUp), fy, pcy);
  haze(pcx, bot, r, C.down, Math.min(1, aDn), pcy, fy + fh);
  ctx.globalCompositeOperation = "source-over";

  ctx.fillStyle = "#eef3f9";
  ctx.fillRect(fx + fw - pw, top, pw, ph);
  // coloured caps on the paddle ends
  ctx.fillStyle = C.up;
  ctx.fillRect(fx + fw - pw, top, pw, Math.max(2, u * 0.6));
  ctx.fillStyle = C.down;
  ctx.fillRect(fx + fw - pw, bot - Math.max(2, u * 0.6), pw, Math.max(2, u * 0.6));

  if (hitFlash > 0) {
    ctx.globalCompositeOperation = "lighter";
    const g = ctx.createRadialGradient(pcx, pcy, 0, pcx, pcy, ph);
    g.addColorStop(0, `rgba(255,255,255,${0.45 * hitFlash})`);
    g.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = g;
    ctx.fillRect(pcx - ph, pcy - ph, ph * 2, ph * 2);
    ctx.globalCompositeOperation = "source-over";
    hitFlash = Math.max(0, hitFlash - dt * 3);
  }

  if (missMark) {
    const my = py(missMark.y);
    const mx = missMark.side === "left" ? fx - u * 1.5 : fx + fw + u * 1.5;
    ctx.strokeStyle = `rgba(255,255,255,${0.6 * missMark.life})`;
    ctx.lineWidth = Math.max(1, u * 0.35);
    const s = u * 1.4;
    ctx.beginPath();
    ctx.moveTo(mx - s, my - s);
    ctx.lineTo(mx + s, my + s);
    ctx.moveTo(mx + s, my - s);
    ctx.lineTo(mx - s, my + s);
    ctx.stroke();
    missMark.life -= dt / 1.5;
    if (missMark.life <= 0) missMark = null;
  }

  // ball
  if (!frame.waiting) {
    for (let i = 0; i < trail.length - 1; i++) {
      const a = (i + 1) / trail.length;
      ctx.fillStyle = `rgba(238,243,249,${0.12 * a})`;
      ctx.beginPath();
      ctx.arc(px(trail[i][0]), py(trail[i][1]), u * 1.1 * a, 0, Math.PI * 2);
      ctx.fill();
    }
    const bx = px(frame.ball[0]);
    const by = py(frame.ball[1]);
    const g = ctx.createRadialGradient(bx, by, 0, bx, by, u * 4);
    g.addColorStop(0, "rgba(255,255,255,0.35)");
    g.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = g;
    ctx.fillRect(bx - u * 4, by - u * 4, u * 8, u * 8);
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(bx, by, u * 1.2, 0, Math.PI * 2);
    ctx.fill();
  }
}

// ---------------------------------------------------------------------------
// MEA (three.js)
// ---------------------------------------------------------------------------
const host = $("mea-canvas");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
host.appendChild(renderer.domElement);

const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.style.position = "absolute";
labelRenderer.domElement.style.inset = "0";
labelRenderer.domElement.style.pointerEvents = "none";
host.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color("#06080c");
scene.fog = new THREE.Fog("#06080c", 22, 40);

const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100);
camera.position.set(-3.2, 10.5, 12.8);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0.4, 0.6, 0.6);
controls.enableDamping = true;
controls.enablePan = false;
controls.minDistance = 8;
controls.maxDistance = 28;
controls.maxPolarAngle = 1.38;
controls.update();

scene.add(new THREE.AmbientLight("#9fb2cc", 0.35));
const key = new THREE.DirectionalLight("#ffffff", 1.1);
key.position.set(-6, 12, 8);
scene.add(key);
const rim = new THREE.DirectionalLight("#6f8fbf", 0.5);
rim.position.set(8, 5, -10);
scene.add(rim);

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.55, 0.45, 0.32);
composer.addPass(bloom);
composer.addPass(new OutputPass());

const VIEW_DIR = new THREE.Vector3(-0.22, 0.66, 0.72).normalize();
function frameCamera(aspect) {
  // keep the whole array in view whatever the panel shape
  const fit = Math.max(1, 1.25 / aspect);
  camera.position.copy(controls.target).addScaledVector(VIEW_DIR, 17.5 * fit);
  controls.update();
}
let framed = false;

function resizeMEA() {
  const r = host.getBoundingClientRect();
  renderer.setSize(r.width, r.height);
  composer.setSize(r.width, r.height);
  labelRenderer.setSize(r.width, r.height);
  camera.aspect = r.width / Math.max(1, r.height);
  camera.updateProjectionMatrix();
  if (!framed || !userMoved) frameCamera(camera.aspect);
  framed = true;
}
let userMoved = false;
controls.addEventListener("start", () => (userMoved = true));
new ResizeObserver(resizeMEA).observe(host);

const BAR_H = 3.2;
const bars = [];
const barGeo = new THREE.BoxGeometry(0.36, 1, 0.36);
barGeo.translate(0, 0.5, 0);
let meaGroup = null;
let fbLabel = null;

function label(text, pos, color, cls = "") {
  const el = document.createElement("div");
  el.className = `mea-label ${cls}`;
  el.textContent = text;
  el.style.color = color;
  const obj = new CSS2DObject(el);
  obj.position.copy(pos);
  meaGroup.add(obj);
  return el;
}

function buildMEA(m) {
  if (meaGroup) scene.remove(meaGroup);
  bars.length = 0;
  meaGroup = new THREE.Group();
  scene.add(meaGroup);
  const S = m.substrate;

  // chip body + culture substrate
  const chip = new THREE.Mesh(
    new THREE.BoxGeometry(S + 2.6, 0.5, S + 2.6),
    new THREE.MeshStandardMaterial({ color: "#0a0d13", roughness: 0.85, metalness: 0.2 })
  );
  chip.position.y = -0.27;
  meaGroup.add(chip);
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(chip.geometry),
    new THREE.LineBasicMaterial({ color: "#1c2533" })
  );
  edges.position.copy(chip.position);
  meaGroup.add(edges);
  const sub = new THREE.Mesh(
    new THREE.PlaneGeometry(S, S),
    new THREE.MeshStandardMaterial({ color: "#0d121a", roughness: 0.6, metalness: 0.1 })
  );
  sub.rotation.x = -Math.PI / 2;
  sub.position.y = -0.015;
  meaGroup.add(sub);

  // culture well ring
  const ringR = S * 0.5 * Math.SQRT2 + 0.35;
  const ring = new THREE.Mesh(
    new THREE.CylinderGeometry(ringR, ringR, 0.9, 96, 1, true),
    new THREE.MeshStandardMaterial({
      color: "#9cc0e6",
      transparent: true,
      opacity: 0.06,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  ring.position.y = 0.43;
  meaGroup.add(ring);
  const lip = new THREE.Mesh(
    new THREE.TorusGeometry(ringR, 0.025, 8, 128),
    new THREE.MeshBasicMaterial({ color: "#2a3a50" })
  );
  lip.rotation.x = Math.PI / 2;
  lip.position.y = 0.88;
  meaGroup.add(lip);

  // neurons (static somata, BL-1 culture positions)
  const pos = new Float32Array(m.neuronPos.length * 3);
  const col = new Float32Array(m.neuronPos.length * 3);
  const ce = new THREE.Color("#3a4658");
  const ci = new THREE.Color("#4d3b5c");
  m.neuronPos.forEach(([x, z], i) => {
    pos.set([x, 0.01, z], i * 3);
    const c = m.excitatory[i] ? ce : ci;
    col.set([c.r, c.g, c.b], i * 3);
  });
  const pg = new THREE.BufferGeometry();
  pg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  pg.setAttribute("color", new THREE.BufferAttribute(col, 3));
  meaGroup.add(
    new THREE.Points(
      pg,
      new THREE.PointsMaterial({ size: 0.06, vertexColors: true, transparent: true, opacity: 0.85 })
    )
  );

  // electrodes
  const padGeo = new THREE.BoxGeometry(0.5, 0.04, 0.5);
  for (let e = 0; e < 64; e++) {
    const role = ROLE_NAME[m.roles[e]];
    const x = m.cols[e] - 3.5;
    const z = m.rows[e] - 3.5;
    const base = new THREE.Color(C[role]);
    const pad = new THREE.Mesh(
      padGeo,
      new THREE.MeshStandardMaterial({
        color: base.clone().lerp(new THREE.Color("#0b0f15"), 0.82),
        roughness: 0.35,
        metalness: 0.7,
      })
    );
    pad.position.set(x, 0.02, z);
    meaGroup.add(pad);

    const mat = new THREE.MeshStandardMaterial({
      color: base.clone().multiplyScalar(0.5),
      emissive: base,
      emissiveIntensity: 0.4,
      roughness: 0.4,
      metalness: 0.1,
      transparent: true,
      opacity: role === "rec" ? 0.75 : 0.95,
    });
    const bar = new THREE.Mesh(barGeo, mat);
    bar.position.set(x, 0.04, z);
    bar.scale.set(role === "rec" ? 0.7 : 1, 0.001, role === "rec" ? 0.7 : 1);
    meaGroup.add(bar);
    bars.push({ e, role, bar, mat, h: 0 });
  }

  // group labels, placed from the electrode roles sent by the server
  const front = 4.55;
  const meanCol = (role) => {
    const cs = m.cols.filter((_, e) => m.roles[e] === role);
    return cs.reduce((a, c) => a + c, 0) / cs.length - 3.5;
  };
  const meanRow = (role) => {
    const rs = m.rows.filter((_, e) => m.roles[e] === role);
    return rs.reduce((a, r) => a + r, 0) / rs.length - 3.5;
  };
  const rightOf = (role) => Math.max(...m.cols.filter((_, e) => m.roles[e] === role)) - 3.5 + 1.1;
  label("FEEDBACK", new THREE.Vector3(meanCol(4), 0.05, front), C.fb);
  fbLabel = label("", new THREE.Vector3(meanCol(4), 0.05, front + 1.1), C.fb, "small");
  label("SENSORY", new THREE.Vector3(meanCol(1), 0.05, front + 0.55), C.sens);
  label("RECORD", new THREE.Vector3(meanCol(0), 0.05, front), C.rec);
  label("UP", new THREE.Vector3(rightOf(2), 0.05, meanRow(2)), C.up);
  label("DOWN", new THREE.Vector3(rightOf(3), 0.05, meanRow(3)), C.down);
  // sensory channel tags (S1 = bottom band of the field ... S8 = top band)
  m.sensory.forEach((e, k) => {
    label(`S${k + 1}`, new THREE.Vector3(m.cols[e] - 3.5 - 0.5, 0.05, m.rows[e] - 3.5), C.sens, "small");
  });
}

function updateBars() {
  if (!frame) return;
  for (const b of bars) {
    let t;
    if (b.role === "sens") t = 1 - Math.exp(-sensLevel[b.e] / 2.5);
    else if (b.role === "fb") t = 1 - Math.exp(-fbLevel[b.e] / 3.5);
    else if (b.role === "up" || b.role === "down") t = 1 - Math.exp(-frame.motor[b.e] / MOTOR_HZ);
    else t = 1 - Math.exp(-frame.rate[b.e] / 35);
    if (b.role === "rec") t *= 0.8;
    b.h += (t - b.h) * 0.35;
    b.bar.scale.y = Math.max(0.001, b.h * BAR_H);
    b.mat.emissiveIntensity = 0.15 + 1.2 * b.h;
  }
  if (fbLabel) {
    fbLabel.textContent =
      frame.fbMode === "hit" ? "PREDICTABLE" : frame.fbMode === "miss" ? "UNPREDICTABLE" : "";
  }
}

// ---------------------------------------------------------------------------
// render loop
// ---------------------------------------------------------------------------
let last = performance.now();
function animate(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  drawPong(dt);
  updateBars();
  controls.update();
  composer.render();
  labelRenderer.render(scene, camera);
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
