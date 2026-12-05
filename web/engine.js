// In-browser closed-loop engine: a JavaScript port of server/sim.py.
//
// The culture itself (positions, Izhikevich cell types, E/I connectivity and
// weights, STP parameters, MEA electrode maps) is built by BL-1 in Python and
// exported to culture.json by server/export_culture.py. This file integrates
// the same equations as BL-1 / server/sim.py:
//   Izhikevich neurons (bl1.core.izhikevich), conductance synapses AMPA/NMDA
//   (Mg block) and GABA_A/GABA_B (bl1.core.synapses), Tsodyks-Markram STP
//   (bl1.plasticity.stp), trace STDP (bl1.plasticity.stdp) applied per tick.
// Synaptic input is event-driven: only neurons that spiked this 0.5 ms step
// propagate along their outgoing synapses (equivalent to W @ scale).

const EVENT_HIT = 1;
const EVENT_MISS = 2;
const EVENT_USER_MISS = 3;
const EVENT_USER_HIT = 4;
const GRID = 8;
const N_SENSORY = 8;

// small, fast, seedable PRNG
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const clip = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);

// bl1.loop.encoding._place_code / _rate_code_frequency
function placeCode(y) {
  y = clip(y, 0, 1);
  const band = 1 / N_SENSORY;
  const primary = Math.min(Math.floor(y / band), N_SENSORY - 1);
  const pos = (y - primary * band) / band;
  const active = [primary];
  if (pos < 0.25 && primary > 0) active.push(primary - 1);
  else if (pos > 0.75 && primary < N_SENSORY - 1) active.push(primary + 1);
  return active;
}
const rateCodeFrequency = (x) => 4 + clip(x, 0, 1) * (40 - 4);

// CSR-style grouping of synapse lists by one endpoint
function groupBy(keys, n) {
  const start = new Int32Array(n + 1);
  for (const k of keys) start[k + 1]++;
  for (let i = 0; i < n; i++) start[i + 1] += start[i];
  const fill = start.slice(0, n);
  const order = new Int32Array(keys.length);
  for (let s = 0; s < keys.length; s++) order[fill[keys[s]]++] = s;
  return { start, order };
}

class PongGame {
  constructor(rng) {
    this.rng = rng;
    this.ballSpeed = 0.6;
    this.paddleSize = 0.25;
    this.x = 0.1;
    this.y = 0.5;
    this.vx = 1;
    this.vy = 0;
    this.paddleY = 0.5;
    this.hits = this.misses = this.rally = this.bestRally = 0;
    this.waitS = 0;
    this.mode = "observe";
    this.userY = 0.5;
    this.userDir = 0;
    this.userScore = this.botScore = 0;
  }

  normal() {
    // Box-Muller, one sample
    const u = 1 - this.rng();
    const v = this.rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  launch() {
    this.x = 0.02;
    this.y = 0.15 + this.rng() * 0.7;
    const a = (this.rng() * 2 - 1) * (Math.PI / 4);
    this.vx = Math.cos(a);
    this.vy = Math.sin(a);
  }

  setMode(mode) {
    if (mode === this.mode || (mode !== "observe" && mode !== "play")) return;
    this.mode = mode;
    if (mode === "play") {
      this.userScore = this.botScore = 0;
      this.userY = 0.5;
    }
    this.userDir = 0;
  }

  bounce(off, direction) {
    const a = clip(off, -1, 1) * (Math.PI / 3.2) + this.normal() * 0.08;
    this.vx = direction * Math.cos(a);
    this.vy = Math.sin(a);
  }

  step(dt, paddleVel, C) {
    const half = this.paddleSize / 2;
    const tol = 0.02 / Math.max(half, 1e-6);
    this.paddleY = clip(this.paddleY + paddleVel * dt, half, 1 - half);
    if (this.mode === "play") {
      this.userY = clip(this.userY + this.userDir * C.USER_PADDLE_SPEED * dt, half, 1 - half);
    }
    if (this.waitS > 0) {
      this.waitS -= dt;
      if (this.waitS <= 0) this.launch();
      return 0;
    }
    const n = Math.hypot(this.vx, this.vy);
    this.x += (this.ballSpeed * dt * this.vx) / n;
    this.y += (this.ballSpeed * dt * this.vy) / n;
    if (this.y < 0) {
      this.y = -this.y;
      this.vy = Math.abs(this.vy);
    } else if (this.y > 1) {
      this.y = 2 - this.y;
      this.vy = -Math.abs(this.vy);
    }

    if (this.x < 0) {
      if (this.mode === "observe") {
        this.x = -this.x;
        this.vx = Math.abs(this.vx);
      } else {
        const off = (this.y - this.userY) / Math.max(half, 1e-6);
        if (Math.abs(off) <= 1 + tol) {
          this.x = -this.x;
          this.bounce(off, 1);
          return EVENT_USER_HIT;
        }
        this.botScore++;
        this.x = 0;
        this.y = clip(this.y, 0, 1);
        this.waitS = C.USER_MISS_WAIT_S;
        return EVENT_USER_MISS;
      }
    }

    if (this.x >= 1) {
      const off = (this.y - this.paddleY) / Math.max(half, 1e-6);
      if (Math.abs(off) <= 1 + tol) {
        this.x = 2 - this.x;
        this.bounce(off, -1);
        this.hits++;
        this.rally++;
        this.bestRally = Math.max(this.bestRally, this.rally);
        return EVENT_HIT;
      }
      this.misses++;
      this.rally = 0;
      if (this.mode === "play") this.userScore++;
      this.x = 1;
      this.y = clip(this.y, 0, 1);
      this.waitS = C.MISS_FB_S;
      return EVENT_MISS;
    }
    return 0;
  }
}

export class Engine {
  constructor(data, seed = 0) {
    const C = (this.C = data.constants);
    const n = (this.n = data.n);
    this.layoutData = data.layout;
    this.seed = seed;
    this.rng = mulberry32(seed * 2654435761 + 1);
    this.stepsPerTick = Math.round(C.GAME_DT_MS / C.DT_MS);
    this.E = GRID * GRID;
    this.plastic = true;

    // neuron + STP parameters
    this.a = Float64Array.from(data.izh.a);
    this.b = Float64Array.from(data.izh.b);
    this.c = Float64Array.from(data.izh.c);
    this.d = Float64Array.from(data.izh.d);
    this.U = Float64Array.from(data.stp.U);
    const dt = C.DT_MS;
    this.decX = Float64Array.from(data.stp.tau_rec, (t) => Math.exp(-dt / t));
    this.decU = Float64Array.from(data.stp.tau_fac, (t) => Math.exp(-dt / t));

    // excitatory synapses, stored grouped by presynaptic neuron
    const ex = data.exc;
    const gPre = groupBy(ex.pre, n);
    const nE = ex.pre.length;
    this.exStart = gPre.start;
    this.exPre = new Int32Array(nE);
    this.exPost = new Int32Array(nE);
    this.w0 = new Float64Array(nE);
    for (let k = 0; k < nE; k++) {
      const s = gPre.order[k];
      this.exPre[k] = ex.pre[s];
      this.exPost[k] = ex.post[s];
      this.w0[k] = ex.w[s];
    }
    this.w = this.w0.slice();
    this.dW = new Float64Array(nE);
    // same synapses indexed by postsynaptic neuron (for LTP)
    const gPost = groupBy(this.exPost, n);
    this.inStart = gPost.start;
    this.inSyn = gPost.order;

    const ih = data.inh;
    const gi = groupBy(ih.pre, n);
    this.ihStart = gi.start;
    this.ihPost = Int32Array.from(gi.order, (s) => ih.post[s]);
    this.ihW = Float64Array.from(gi.order, (s) => ih.w[s]);

    // electrodes
    this.detect = data.detect.map((l) => Int32Array.from(l));
    this.detCount = Float64Array.from(this.detect, (l) => Math.max(l.length, 1));
    this.stimIdx = data.stim.map((s) => Int32Array.from(s.idx));
    this.stimAmp = data.stim.map((s) => Float64Array.from(s.amp));
    const L = data.layout;
    this.sensory = L.sensory;
    this.up = L.up;
    this.down = L.down;
    this.feedback = L.feedback;
    this.upCount = this.up.reduce((s, e) => s + this.detCount[e], 0);
    this.downCount = this.down.reduce((s, e) => s + this.detCount[e], 0);

    // decays
    this.dAmpa = Math.exp(-dt / C.TAU_AMPA);
    this.dGabaA = Math.exp(-dt / C.TAU_GABA_A);
    this.dNR = Math.exp(-dt / C.TAU_NMDA_RISE);
    this.dND = Math.exp(-dt / C.TAU_NMDA_DECAY);
    this.dBR = Math.exp(-dt / C.TAU_GABA_B_RISE);
    this.dBD = Math.exp(-dt / C.TAU_GABA_B_DECAY);
    this.dPre = Math.exp(-dt / C.STDP_TAU_PLUS);
    this.dPost = Math.exp(-dt / C.STDP_TAU_MINUS);

    // state buffers
    const f = () => new Float64Array(n);
    Object.assign(this, {
      v: f(), u: f(), gA: f(), gGA: f(), nR: f(), nD: f(), bR: f(), bD: f(),
      x: f(), us: f(), preTr: f(), postTr: f(), gExcIn: f(), gInhIn: f(), iStim: f(),
    });
    this.spk = new Uint8Array(n);
    this.cnt = new Float64Array(n);
    this.spiking = new Int32Array(n);
    this.stimE = new Float32Array(this.stepsPerTick * this.E);
    this.gaussSpare = null;

    this.game = new PongGame(mulberry32(seed + 7));
    this.reset();
  }

  gauss() {
    if (this.gaussSpare !== null) {
      const g = this.gaussSpare;
      this.gaussSpare = null;
      return g;
    }
    const u = 1 - this.rng();
    const v = this.rng();
    const r = Math.sqrt(-2 * Math.log(u));
    this.gaussSpare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  }

  reset() {
    const n = this.n;
    for (let i = 0; i < n; i++) {
      this.v[i] = -65;
      this.u[i] = this.b[i] * -65;
      this.x[i] = 1;
      this.us[i] = this.U[i];
    }
    for (const k of ["gA", "gGA", "nR", "nD", "bR", "bD", "preTr", "postTr"]) this[k].fill(0);
    this.spk.fill(0);
    this.w.set(this.w0);
    this.dW.fill(0);
    const g = this.game;
    g.hits = g.misses = g.rally = g.bestRally = 0;
    g.userScore = g.botScore = 0;
    g.paddleY = g.userY = 0.5;
    g.waitS = 0;
    g.launch();
    this.tMs = 0;
    this.phase = 0;
    this.hitFbLeft = 0;
    this.missFbLeft = 0;
    this.rateEma = new Float64Array(this.E);
    this.upEma = this.downEma = 0;
    this.upBase = this.downBase = 0.01;
  }

  configure({ ballSpeed, paddleSize } = {}) {
    if (ballSpeed !== undefined) this.game.ballSpeed = clip(ballSpeed, 0.1, 3);
    if (paddleSize !== undefined) this.game.paddleSize = clip(paddleSize, 0.04, 0.9);
  }

  // ---- stimulation schedule for one tick (sensory place/rate code + feedback)
  buildStimulus() {
    const C = this.C;
    const T = this.stepsPerTick;
    const E = this.E;
    const PS = C.PULSE_STEPS;
    const stim = this.stimE;
    stim.fill(0);
    const sens = new Float64Array(E);
    const fb = new Float64Array(E);
    const g = this.game;

    if (g.waitS <= 0) {
      const chans = placeCode(g.y);
      const freq = rateCodeFrequency(g.x);
      const p0 = this.phase;
      this.phase += (freq * C.GAME_DT_MS) / 1000;
      for (let k = Math.floor(p0) + 1; k <= this.phase; k++) {
        const s = Math.floor(((k - p0) / (this.phase - p0)) * (T - PS));
        for (const ch of chans) {
          const e = this.sensory[ch];
          for (let t = s; t < s + PS; t++) stim[t * E + e] += 1;
          sens[e] += 1;
        }
      }
    }

    if (this.hitFbLeft > 0) {
      const period = Math.floor(1000 / C.HIT_FB_HZ / C.DT_MS);
      const off = Math.floor((C.HIT_FB_MS - this.hitFbLeft) / C.DT_MS);
      for (let s = 0; s < T; s++) {
        if ((off + s) % period === 0) {
          for (const e of this.feedback) {
            for (let t = s; t < Math.min(s + PS, T); t++) stim[t * E + e] += 1;
            fb[e] += 1;
          }
        }
      }
      this.hitFbLeft -= C.GAME_DT_MS;
    }

    if (this.missFbLeft > 0) {
      const prob = (C.MISS_FB_HZ * C.GAME_DT_MS) / 1000;
      for (const e of this.feedback) {
        if (this.rng() < prob) {
          const s = Math.floor(this.rng() * (T - PS));
          for (let t = s; t < s + PS; t++) stim[t * E + e] += 1;
          fb[e] += 1;
        }
      }
      this.missFbLeft -= C.GAME_DT_MS;
    }
    return { sens, fb };
  }

  // ---- advance the culture by one tick; returns per-neuron spike counts
  runBlock(noiseStd = this.C.NOISE_STD, noiseMean = this.C.NOISE_MEAN) {
    const C = this.C;
    const n = this.n;
    const T = this.stepsPerTick;
    const E = this.E;
    const dt = C.DT_MS;
    const { v, u, a, b, c, d, gA, gGA, nR, nD, bR, bD, x, us, U, decX, decU } = this;
    const { preTr, postTr, gExcIn, gInhIn, iStim, spk, cnt, spiking, w, dW } = this;
    const { exStart, exPost, exPre, inStart, inSyn, ihStart, ihPost, ihW } = this;
    const r = C.NMDA_RATIO, nn = C.NMDA_NORM, gbn = C.GABA_B_NORM;
    const mg = C.MG_CONC / 3.57;
    const Aplus = C.STDP_A_PLUS, Aminus = C.STDP_A_MINUS;
    const { dAmpa, dGabaA, dNR, dND, dBR, dBD, dPre, dPost } = this;
    const VP = C.V_PEAK, EA = C.E_AMPA, EGA = C.E_GABA_A, EN = C.E_NMDA, EGB = C.E_GABA_B;
    cnt.fill(0);

    for (let t = 0; t < T; t++) {
      // electrode stimulation current for this step
      const row = t * E;
      for (let e = 0; e < E; e++) {
        const k = this.stimE[row + e];
        if (k === 0) continue;
        const idx = this.stimIdx[e], amp = this.stimAmp[e];
        for (let j = 0; j < idx.length; j++) iStim[idx[j]] += k * amp[j];
      }

      // 1-3. synaptic current, Izhikevich update, spike detection
      let ns = 0;
      for (let i = 0; i < n; i++) {
        const vi = v[i];
        const iSyn =
          gA[i] * (EA - vi) +
          gGA[i] * (EGA - vi) +
          ((nD[i] - nR[i]) / (1 + mg * Math.exp(-0.062 * vi))) * (EN - vi) +
          (bD[i] - bR[i]) * (EGB - vi);
        const I = iSyn + noiseMean + noiseStd * this.gauss() + iStim[i];
        let vn = vi + dt * (0.04 * vi * vi + 5 * vi + 140 - u[i] + I);
        let un = u[i] + dt * a[i] * (b[i] * vi - u[i]);
        if (vn >= VP) {
          vn = c[i];
          un += d[i];
          spk[i] = 1;
          spiking[ns++] = i;
          cnt[i] += 1;
        } else spk[i] = 0;
        v[i] = vn;
        u[i] = un;
        iStim[i] = 0;
        // STP: recover x, relax u (all neurons)
        x[i] = 1 - (1 - x[i]) * decX[i];
        us[i] = U[i] + (us[i] - U[i]) * decU[i];
        // STDP traces (decay, then spike increment)
        preTr[i] = preTr[i] * dPre;
        postTr[i] = postTr[i] * dPost;
        gExcIn[i] = 0;
        gInhIn[i] = 0;
      }

      // 4-5. STP on spikes + event-driven synaptic input
      for (let q = 0; q < ns; q++) {
        const j = spiking[q];
        const uS = us[j] + U[j] * (1 - us[j]);
        const scale = uS * x[j];
        us[j] = uS;
        x[j] = x[j] * (1 - uS);
        for (let s = exStart[j]; s < exStart[j + 1]; s++) gExcIn[exPost[s]] += w[s] * scale;
        for (let s = ihStart[j]; s < ihStart[j + 1]; s++) gInhIn[ihPost[s]] += ihW[s] * scale;
        preTr[j] += Aplus;
        postTr[j] += Aminus;
      }

      // conductance updates
      for (let i = 0; i < n; i++) {
        const ge = gExcIn[i], gi = gInhIn[i];
        gA[i] = gA[i] * dAmpa + ge * (1 - r);
        gGA[i] = gGA[i] * dGabaA + gi;
        nR[i] = nR[i] * dNR + ge * r * nn;
        nD[i] = nD[i] * dND + ge * r * nn;
        bR[i] = bR[i] * dBR + gi * gbn;
        bD[i] = bD[i] * dBD + gi * gbn;
      }

      // STDP accumulation: LTP on post spikes (+pre trace), LTD on pre spikes (-post trace)
      for (let q = 0; q < ns; q++) {
        const k = spiking[q];
        for (let m = inStart[k]; m < inStart[k + 1]; m++) {
          const s = inSyn[m];
          dW[s] += preTr[exPre[s]];
        }
        for (let s = exStart[k]; s < exStart[k + 1]; s++) dW[s] -= postTr[exPost[s]];
      }
    }

    // apply the tick's STDP change
    const gain = this.plastic ? C.STDP_SCALE : 0;
    const wmin = C.STDP_W_MIN, wmax = C.STDP_W_MAX;
    for (let s = 0; s < w.length; s++) {
      if (gain !== 0) w[s] = clip(w[s] + gain * dW[s], wmin, wmax);
      dW[s] = 0;
    }
    return cnt;
  }

  // ---- one closed-loop tick
  step() {
    const C = this.C;
    const E = this.E;
    const { sens, fb } = this.buildStimulus();
    const spk = this.runBlock();
    const tickS = C.GAME_DT_MS / 1000;

    let pop = 0;
    for (let i = 0; i < this.n; i++) pop += spk[i];
    const counts = new Float64Array(E);
    const a = 1 - Math.exp(-C.GAME_DT_MS / C.DECODE_TAU_MS);
    for (let e = 0; e < E; e++) {
      let s = 0;
      const l = this.detect[e];
      for (let j = 0; j < l.length; j++) s += spk[l[j]];
      counts[e] = s;
      const rate = s / this.detCount[e] / tickS;
      this.rateEma[e] += a * (rate - this.rateEma[e]);
    }

    // motor decoding with the DishBrain per-region gain (20 Hz target)
    const upN = this.up.reduce((s, e) => s + counts[e], 0) / this.upCount;
    const dnN = this.down.reduce((s, e) => s + counts[e], 0) / this.downCount;
    this.upEma += a * (upN - this.upEma);
    this.downEma += a * (dnN - this.downEma);
    const bb = 1 - Math.exp(-C.GAME_DT_MS / C.BASELINE_TAU_MS);
    this.upBase += bb * (this.upEma - this.upBase);
    this.downBase += bb * (this.downEma - this.downBase);
    const gainUp = C.GAIN_TARGET_HZ / (this.upBase / tickS + C.GAIN_FLOOR_HZ);
    const gainDn = C.GAIN_TARGET_HZ / (this.downBase / tickS + C.GAIN_FLOOR_HZ);
    const effUp = (gainUp * this.upEma) / tickS;
    const effDn = (gainDn * this.downEma) / tickS;
    const drive = (effUp - effDn) / (effUp + effDn + 0.02);
    const paddleVel = C.PADDLE_MAX_SPEED * Math.tanh(drive * C.DECODER_GAIN);

    const g = this.game;
    const event = g.step(tickS, paddleVel, C);
    if (event === EVENT_HIT) this.hitFbLeft = C.HIT_FB_MS;
    else if (event === EVENT_MISS) {
      this.missFbLeft = C.MISS_FB_S * 1000;
      this.hitFbLeft = 0;
    }
    this.tMs += C.GAME_DT_MS;

    const motor = new Array(E).fill(0);
    for (const e of this.up) motor[e] = 0.5 * this.rateEma[e] * gainUp + 0.5 * effUp;
    for (const e of this.down) motor[e] = 0.5 * this.rateEma[e] * gainDn + 0.5 * effDn;
    const r2 = (x) => Math.round(x * 100) / 100;
    const r4 = (x) => Math.round(x * 10000) / 10000;
    return {
      type: "frame",
      t: Math.round(this.tMs) / 1000,
      ball: [r4(g.x), r4(g.y)],
      waiting: g.waitS > 0,
      paddle: r4(g.paddleY),
      paddleSize: g.paddleSize,
      ballSpeed: g.ballSpeed,
      rate: Array.from(this.rateEma, r2),
      motor: motor.map(r2),
      upEff: r2(effUp),
      downEff: r2(effDn),
      sens: Array.from(sens),
      fb: Array.from(fb),
      up: r2(this.upEma / tickS),
      down: r2(this.downEma / tickS),
      pop,
      event,
      fbMode: this.hitFbLeft > 0 ? "hit" : this.missFbLeft > 0 ? "miss" : "",
      hits: g.hits,
      misses: g.misses,
      rally: g.rally,
      best: g.bestRally,
      mode: g.mode,
      userPaddle: r4(g.userY),
      userScore: g.userScore,
      botScore: g.botScore,
    };
  }

  layout() {
    return { type: "layout", ...this.layoutData };
  }
}
