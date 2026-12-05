"""DishBrain-style closed-loop Pong on a BL-1 simulated cortical culture.

Neural computation is done entirely by BL-1 (https://github.com/m9h/bl1):
Izhikevich neurons, conductance-based AMPA/NMDA/GABA_A/GABA_B synapses,
Tsodyks-Markram short-term plasticity and STDP, all stepped inside a
JIT-compiled ``jax.lax.scan`` on CPU.

Closed loop (after Kagan et al. 2022, "In vitro neurons learn and exhibit
sentience when embodied in a simulated game-world"):

* Sensory  - 8 electrodes. Ball Y -> which electrode (place code, via
             ``bl1.loop.encoding._place_code``); ball X distance to the
             paddle -> pulse frequency 4-40 Hz (rate code).
* Motor    - "UP" and "DOWN" electrode regions. Spike counts recorded by
             those electrodes are compared; the paddle moves toward the
             more active region.
* Feedback - separate stimulation electrodes for the learning signal.
             Hit  -> predictable: all feedback electrodes, synchronous,
                     100 Hz for 100 ms.
             Miss -> unpredictable: random feedback electrodes at random
                     times (~5 Hz each) while the ball waits to relaunch.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from bl1.core.izhikevich import NeuronState, izhikevich_step
from bl1.core.synapses import (
    _GABA_B_NORM,
    _NMDA_NORM,
    TAU_AMPA,
    TAU_GABA_A,
    TAU_GABA_B_DECAY,
    TAU_GABA_B_RISE,
    TAU_NMDA_DECAY,
    TAU_NMDA_RISE,
    SynapseState,
    compute_synaptic_current,
    create_synapse_state,
)
from bl1.loop.encoding import _place_code, _rate_code_frequency
from bl1.mea.electrode import MEA, build_neuron_electrode_map
from bl1.mea.stimulation import apply_stimulation
from bl1.network.types import Culture
from bl1.plasticity.stdp import STDPParams, STDPState, init_stdp_state
from bl1.plasticity.stp import STPParams, init_stp_state, stp_step

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DT_MS = 0.5
GAME_DT_MS = 20.0  # 50 Hz game / closed-loop update (DishBrain-like)
STEPS_PER_TICK = int(GAME_DT_MS / DT_MS)

SUBSTRATE_UM = 1500.0
GRID = 8
N_NEURONS = 1000

# Wagenaar-calibrated BL-1 parameters (configs/wagenaar_calibrated.yaml:
# 5000 neurons on 3000x3000 um, g_exc=0.12, g_inh=0.36). Our culture is
# smaller, so conductances are scaled by the density ratio to keep the
# summed synaptic drive per neuron the same.
_DENSITY_RATIO = (5000 / 3000.0**2) / (N_NEURONS / SUBSTRATE_UM**2)
G_EXC = 0.12 * _DENSITY_RATIO
G_INH = 0.36 * _DENSITY_RATIO
NMDA_RATIO = 0.37
NOISE_MEAN = 1.0
NOISE_STD = 3.0

PULSE_AMP = 60.0  # stimulation current at electrode centre (I_ext units)
PULSE_STEPS = 2  # 1 ms pulse
STIM_RADIUS_UM = 90.0

HIT_FB_HZ = 100.0
HIT_FB_MS = 100.0
MISS_FB_HZ = 5.0
MISS_FB_S = 2.0

PADDLE_MAX_SPEED = 1.6  # field heights per second
DECODE_TAU_MS = 100.0  # motor decoding window (EMA time constant)
BASELINE_TAU_MS = 1000.0  # per-region baseline for an unbiased up/down comparison
# Kagan et al. 2022 (STAR Methods, "Output configuration"): each motor region's
# activity is multiplied by a gain that brings its latent rate to a 20 Hz
# target, so regions with different spontaneous rates can both steer.
GAIN_TARGET_HZ = 20.0
GAIN_FLOOR_HZ = 0.05

ROLE_NONE, ROLE_SENSORY, ROLE_UP, ROLE_DOWN, ROLE_FEEDBACK = 0, 1, 2, 3, 4


@dataclass
class LoopParams:
    """Learning / exploration knobs of the closed loop."""

    # decoder: "proportional" = tanh(gain*drive) (default; lets the paddle roam),
    # "bangbang" = clip(gain*drive), which pins the paddle against a wall
    decoder: str = "proportional"
    decoder_gain: float = 1.5
    # per-region baseline adaptation; a short window stops one region's
    # sustained lead from holding the paddle in place
    baseline_tau_ms: float = BASELINE_TAU_MS
    # culture background noise (I_ext units); exploration source
    noise_std: float = NOISE_STD
    # extra noise std while unpredictable (miss) feedback is on
    miss_noise: float = 0.0
    # plasticity: "stdp" = plain outcome-blind STDP, "rstdp" = STDP eligibility
    # traces gated by the game outcome (three-factor rule)
    learning: str = "stdp"
    stdp_scale: float = 1.0  # plain STDP applied every tick (x bl1-style amplitudes)
    # STDP multiplier while feedback stimulation is on (stimulation-driven
    # plasticity: unpredictable input scrambles, predictable input consolidates)
    feedback_stdp_gain: float = 1.0
    miss_fb_hz: float = MISS_FB_HZ  # per-electrode rate of unpredictable pulses
    sensory_col: int = 2  # grid column of the 8 sensory electrodes
    sensory_shuffle: int | None = None  # seed for a scrambled band->electrode map
    stim_amp: float = PULSE_AMP
    stim_radius_um: float = STIM_RADIUS_UM
    elig_tau_ms: float = 1000.0
    lr_hit: float = 0.0
    lr_miss: float = 0.0
    rpe: bool = False  # scale reward by surprise (outcome - running hit rate)


def eidx(row: int, col: int) -> int:
    """Electrode index on the 8x8 grid; row 0 is the top of the array."""
    return (GRID - 1 - row) * GRID + col


def electrode_layout(
    sensory_col: int = 2, shuffle_seed: int | None = None
) -> tuple[np.ndarray, list[int], list[int], list[int], list[int]]:
    roles = np.zeros(GRID * GRID, dtype=np.int32)
    feedback = [eidx(r, c) for r in range(GRID) for c in (0, 1)]
    # sensory channel k <-> ball band k (k=0 is the bottom of the field).
    # With shuffle_seed the bands are assigned to the column's electrodes in a
    # random order, so no ball->paddle mapping is built into the geometry.
    rows = [GRID - 1 - k for k in range(GRID)]
    if shuffle_seed is not None:
        rows = list(np.random.default_rng(shuffle_seed).permutation(rows))
    sensory = [eidx(int(r), sensory_col) for r in rows]
    up = [eidx(r, c) for r in range(0, 4) for c in (5, 6, 7)]
    down = [eidx(r, c) for r in range(4, 8) for c in (5, 6, 7)]
    roles[feedback] = ROLE_FEEDBACK
    roles[sensory] = ROLE_SENSORY
    roles[up] = ROLE_UP
    roles[down] = ROLE_DOWN
    return roles, sensory, up, down, feedback


# ---------------------------------------------------------------------------
# JAX culture block
# ---------------------------------------------------------------------------


def make_block_fn(izh, W_inh, conn_mask, stp_params, stdp_params, n_neurons):
    """Return a jitted fn that advances the culture by one game tick.

    Inner loop (``jax.lax.scan`` over 0.5 ms steps) mirrors
    ``bl1.loop.controller`` / ``bl1.core.integrator``: Izhikevich update,
    Tsodyks-Markram STP, AMPA + NMDA (split by NMDA_RATIO) and
    GABA_A + GABA_B conductances.

    STDP uses the bl1 trace rule (``bl1.plasticity.stdp``) with the weight
    change accumulated over the tick and applied at its end, which turns
    N^2 per-step outer products into two matrix products per tick.
    """
    A_plus, A_minus, tau_plus, tau_minus, w_max, w_min = stdp_params
    d_pre = math.exp(-DT_MS / tau_plus)
    d_post = math.exp(-DT_MS / tau_minus)
    d_ampa = math.exp(-DT_MS / TAU_AMPA)
    d_gaba_a = math.exp(-DT_MS / TAU_GABA_A)
    d_nr = math.exp(-DT_MS / TAU_NMDA_RISE)
    d_nd = math.exp(-DT_MS / TAU_NMDA_DECAY)
    d_br = math.exp(-DT_MS / TAU_GABA_B_RISE)
    d_bd = math.exp(-DT_MS / TAU_GABA_B_DECAY)

    def step(carry, inp):
        ns, syn, stp_st, stdp_st, W_exc = carry
        stim_t, noise_t = inp

        I_syn = compute_synaptic_current(syn, ns.v)
        ns = izhikevich_step(ns, izh, I_syn + noise_t + stim_t, DT_MS)
        stp_st, scale = stp_step(stp_st, stp_params, ns.spikes, DT_MS)

        g_exc_in = W_exc @ scale
        g_inh_in = W_inh @ scale
        syn = SynapseState(
            g_ampa=syn.g_ampa * d_ampa + g_exc_in * (1.0 - NMDA_RATIO),
            g_gaba_a=syn.g_gaba_a * d_gaba_a + g_inh_in,
            g_nmda_rise=syn.g_nmda_rise * d_nr + g_exc_in * NMDA_RATIO * _NMDA_NORM,
            g_nmda_decay=syn.g_nmda_decay * d_nd + g_exc_in * NMDA_RATIO * _NMDA_NORM,
            g_gaba_b_rise=syn.g_gaba_b_rise * d_br + g_inh_in * _GABA_B_NORM,
            g_gaba_b_decay=syn.g_gaba_b_decay * d_bd + g_inh_in * _GABA_B_NORM,
        )

        s = ns.spikes
        pre = stdp_st.pre_trace * d_pre + s * A_plus
        post = stdp_st.post_trace * d_post + s * A_minus
        stdp_st = STDPState(pre_trace=pre, post_trace=post)
        return (ns, syn, stp_st, stdp_st, W_exc), (s, pre, post)

    @jax.jit
    def block(carry, elig, stim_e, stim_map, key, stdp_gain, elig_decay, noise_std):
        # stim_e: (T, E) electrode pulse amplitudes; stim_map: (E, N)
        T = stim_e.shape[0]
        I_stim = stim_e @ stim_map
        noise = NOISE_MEAN + noise_std * jax.random.normal(key, (T, n_neurons))
        carry, (S, PRE, POST) = jax.lax.scan(step, carry, (I_stim, noise))
        ns, syn, stp_st, stdp_st, W_exc = carry
        # LTP: post j spikes -> +pre_trace_i ; LTD: pre i spikes -> -post_trace_j
        dW = (S.T @ PRE - POST.T @ S) * conn_mask
        W_new = jnp.clip(W_exc + stdp_gain * dW, w_min, w_max) * (conn_mask > 0)
        elig = elig * elig_decay + dW
        return (ns, syn, stp_st, stdp_st, W_new), elig, S.sum(axis=0)

    @jax.jit
    def reinforce(carry, elig, amount):
        """Three-factor update: W += amount * eligibility, then clear the trace."""
        ns, syn, stp_st, stdp_st, W_exc = carry
        W_new = jnp.clip(W_exc + amount * elig, w_min, w_max) * (conn_mask > 0)
        return (ns, syn, stp_st, stdp_st, W_new), jnp.zeros_like(elig)

    return block, reinforce


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------


EVENT_HIT, EVENT_MISS, EVENT_USER_MISS, EVENT_USER_HIT = 1, 2, 3, 4
USER_PADDLE_SPEED = 1.6  # field heights per second
USER_MISS_WAIT_S = 1.0


@dataclass
class PongGame:
    """Pong with the culture's paddle on the right.

    "observe": a wall on the left (DishBrain setup).
    "play":    the wall is replaced by a paddle the user steers.

    Coordinates follow bl1.games.pong: field is [0,1]x[0,1], paddle at x=1.
    Speeds are per second so they can be changed live.
    """

    ball_speed: float = 0.6  # field widths per second
    paddle_size: float = 0.25  # fraction of field height
    x: float = 0.1
    y: float = 0.5
    vx: float = 1.0
    vy: float = 0.0
    paddle_y: float = 0.5
    hits: int = 0
    misses: int = 0
    rally: int = 0
    best_rally: int = 0
    wait_s: float = 0.0
    mode: str = "observe"
    user_y: float = 0.5
    user_dir: int = 0  # -1 down, 0 still, +1 up
    user_score: int = 0
    bot_score: int = 0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def launch(self) -> None:
        self.x = 0.02
        self.y = float(self.rng.uniform(0.15, 0.85))
        a = float(self.rng.uniform(-math.pi / 4, math.pi / 4))
        self.vx, self.vy = math.cos(a), math.sin(a)

    def set_mode(self, mode: str) -> None:
        if mode == self.mode or mode not in ("observe", "play"):
            return
        self.mode = mode
        if mode == "play":
            self.user_score = self.bot_score = 0
            self.user_y = 0.5
        self.user_dir = 0

    def _bounce(self, off: float, direction: float) -> None:
        a = float(np.clip(off, -1, 1)) * math.pi / 3.2 + float(self.rng.normal(0, 0.08))
        self.vx, self.vy = direction * math.cos(a), math.sin(a)

    def step(self, dt: float, paddle_vel: float) -> int:
        """Advance by dt seconds. Returns one of the EVENT_* codes or 0."""
        half = self.paddle_size / 2
        tol = 0.02 / max(half, 1e-6)
        self.paddle_y = float(np.clip(self.paddle_y + paddle_vel * dt, half, 1 - half))
        if self.mode == "play":
            self.user_y = float(
                np.clip(self.user_y + self.user_dir * USER_PADDLE_SPEED * dt, half, 1 - half)
            )
        if self.wait_s > 0:
            self.wait_s -= dt
            if self.wait_s <= 0:
                self.launch()
            return 0

        n = math.hypot(self.vx, self.vy)
        self.x += self.ball_speed * dt * self.vx / n
        self.y += self.ball_speed * dt * self.vy / n
        if self.y < 0:
            self.y, self.vy = -self.y, abs(self.vy)
        elif self.y > 1:
            self.y, self.vy = 2 - self.y, -abs(self.vy)

        if self.x < 0:
            if self.mode == "observe":
                self.x, self.vx = -self.x, abs(self.vx)
            else:
                off = (self.y - self.user_y) / max(half, 1e-6)
                if abs(off) <= 1.0 + tol:
                    self.x = -self.x
                    self._bounce(off, 1.0)
                    return EVENT_USER_HIT
                self.bot_score += 1
                self.x, self.y = 0.0, float(np.clip(self.y, 0, 1))
                self.wait_s = USER_MISS_WAIT_S
                return EVENT_USER_MISS

        if self.x >= 1.0:
            off = (self.y - self.paddle_y) / max(half, 1e-6)
            if abs(off) <= 1.0 + tol:
                self.x = 2 - self.x
                self._bounce(off, -1.0)
                self.hits += 1
                self.rally += 1
                self.best_rally = max(self.best_rally, self.rally)
                return EVENT_HIT
            self.misses += 1
            self.rally = 0
            if self.mode == "play":
                self.user_score += 1
            self.x, self.y = 1.0, float(np.clip(self.y, 0, 1))
            self.wait_s = MISS_FB_S
            return EVENT_MISS
        return 0


# ---------------------------------------------------------------------------
# Closed-loop simulator
# ---------------------------------------------------------------------------


class DishPong:
    def __init__(
        self,
        n_neurons: int = N_NEURONS,
        seed: int = 0,
        g_exc: float = G_EXC,
        g_inh: float = G_INH,
        params: LoopParams | None = None,
    ) -> None:
        self.n = n_neurons
        self.seed = seed
        self.p = params or LoopParams()
        self.g_exc, self.g_inh = g_exc, g_inh
        self.plastic = True
        self.roles, self.sensory, self.up, self.down, self.feedback = electrode_layout(
            self.p.sensory_col, self.p.sensory_shuffle
        )
        self._build()
        self.game = PongGame(rng=np.random.default_rng(seed))
        self.reset()

    # -- setup ---------------------------------------------------------------
    def _build(self) -> None:
        key = jax.random.PRNGKey(self.seed)
        k_cult, self.key = jax.random.split(key)
        net, _state, izh = Culture.create(
            k_cult,
            n_neurons=self.n,
            substrate_um=(SUBSTRATE_UM, SUBSTRATE_UM),
            g_exc=self.g_exc,
            g_inh=self.g_inh,
            dt=DT_MS,
        )
        self.izh = izh
        self.positions = np.asarray(net.positions)
        self.is_exc = net.is_excitatory
        self.W_exc0 = net.W_exc.todense()
        W_inh = net.W_inh.todense()
        self.W_inh = W_inh
        # STDP acts only on existing excitatory synapses (W[post, pre])
        conn_mask = ((self.W_exc0 > 0) & self.is_exc[None, :]).astype(jnp.float32)

        # CL1 64-channel MEA geometry from BL-1, centred on our substrate
        mea = MEA("cl1_64ch")
        shift = (3000.0 - SUBSTRATE_UM) / 2.0
        self.e_pos = mea.positions - shift
        det = build_neuron_electrode_map(net.positions, self.e_pos, mea.detection_radius_um)
        self.det_map = np.asarray(det, dtype=np.float32)  # (E, N)
        self.det_counts = np.maximum(self.det_map.sum(axis=1), 1.0)

        eye = jnp.eye(GRID * GRID, dtype=bool)
        self.stim_map = jax.vmap(
            lambda m: apply_stimulation(
                net.positions, self.e_pos, m, self.p.stim_amp, self.p.stim_radius_um
            )
        )(eye)  # (E, N)

        stp = STPParams(
            U=jnp.where(self.is_exc, 0.30, 0.04),
            tau_rec=jnp.where(self.is_exc, 800.0, 100.0),
            tau_fac=jnp.where(self.is_exc, 0.001, 1000.0),
        )
        self.stp_params = stp
        self.stdp_params = STDPParams(
            A_plus=0.0005, A_minus=0.000525, tau_plus=20.0, tau_minus=50.0, w_max=2.0 * self.g_exc
        )
        self.block, self.reinforce = make_block_fn(
            izh, W_inh, conn_mask, stp, self.stdp_params, self.n
        )

    def reset(self) -> None:
        n = self.n
        v0 = jnp.full(n, -65.0)
        self.carry = (
            NeuronState(v=v0, u=self.izh.b * v0, spikes=jnp.zeros(n)),
            create_synapse_state(n),
            init_stp_state(n, self.stp_params),
            init_stdp_state(n),
            self.W_exc0,
        )
        self.elig = jnp.zeros_like(self.W_exc0)
        self.hit_rate = 0.3  # running P(hit) for reward-prediction error
        g = self.game
        g.hits = g.misses = g.rally = g.best_rally = 0
        g.user_score = g.bot_score = 0
        g.paddle_y = g.user_y = 0.5
        g.wait_s = 0.0
        g.launch()
        self.t_ms = 0.0
        self.phase = 0.0
        self.hit_fb_left = 0.0
        self.miss_fb_left = 0.0
        self.rate_ema = np.zeros(GRID * GRID, dtype=np.float32)
        self.up_ema = 0.0
        self.down_ema = 0.0
        self.up_base = 0.01
        self.down_base = 0.01
        self.rng = np.random.default_rng(self.seed + 1)

    def warmup(self) -> None:
        self.step()  # trigger JIT compile
        self.reset()

    # -- one closed-loop tick ------------------------------------------------
    def _stimulus(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T, E = STEPS_PER_TICK, GRID * GRID
        stim = np.zeros((T, E), dtype=np.float32)
        sens_n = np.zeros(E, dtype=np.float32)
        fb_n = np.zeros(E, dtype=np.float32)
        g = self.game

        # Sensory: place + rate coding (BL-1 / DishBrain encoder)
        if g.wait_s <= 0:
            chans = _place_code(g.y)
            freq = _rate_code_frequency(g.x)
            p0 = self.phase
            self.phase += freq * GAME_DT_MS / 1000.0
            k = math.floor(p0) + 1
            while k <= self.phase:
                s = int((k - p0) / (self.phase - p0) * (T - PULSE_STEPS))
                for ch in chans:
                    e = self.sensory[ch]
                    stim[s : s + PULSE_STEPS, e] += 1.0
                    sens_n[e] += 1.0
                k += 1

        # Feedback: predictable after hit
        if self.hit_fb_left > 0:
            period = int(1000.0 / HIT_FB_HZ / DT_MS)
            off = int((HIT_FB_MS - self.hit_fb_left) / DT_MS)
            for s in range(T):
                if (off + s) % period == 0:
                    stim[s : s + PULSE_STEPS, self.feedback] += 1.0
                    fb_n[self.feedback] += 1.0
            self.hit_fb_left -= GAME_DT_MS

        # Feedback: unpredictable after miss
        if self.miss_fb_left > 0:
            prob = self.p.miss_fb_hz * GAME_DT_MS / 1000.0
            for e in self.feedback:
                if self.rng.random() < prob:
                    s = int(self.rng.integers(0, T - PULSE_STEPS))
                    stim[s : s + PULSE_STEPS, e] += 1.0
                    fb_n[e] += 1.0
            self.miss_fb_left -= GAME_DT_MS

        return stim, sens_n, fb_n

    def step(self) -> dict:
        stim, sens_n, fb_n = self._stimulus()
        p = self.p
        self.key, k = jax.random.split(self.key)
        noise_std = p.noise_std + (p.miss_noise if self.miss_fb_left > 0 else 0.0)
        stdp_gain = p.stdp_scale if self.plastic else 0.0
        if self.hit_fb_left > 0 or self.miss_fb_left > 0:
            stdp_gain *= p.feedback_stdp_gain
        self.carry, self.elig, spk = self.block(
            self.carry,
            self.elig,
            jnp.asarray(stim),
            self.stim_map,
            k,
            jnp.float32(stdp_gain),
            jnp.float32(math.exp(-GAME_DT_MS / p.elig_tau_ms)),
            jnp.float32(noise_std),
        )
        spk = np.asarray(spk)

        # Recording: spike counts per electrode -> mean rate (Hz) per neuron
        counts = self.det_map @ spk
        rate = counts / self.det_counts / (GAME_DT_MS / 1000.0)
        a = 1.0 - math.exp(-GAME_DT_MS / DECODE_TAU_MS)
        self.rate_ema += a * (rate - self.rate_ema)

        # Motor decoding: UP vs DOWN region activity
        up = float(counts[self.up].sum() / self.det_counts[self.up].sum())
        dn = float(counts[self.down].sum() / self.det_counts[self.down].sum())
        self.up_ema += a * (up - self.up_ema)
        self.down_ema += a * (dn - self.down_ema)
        b = 1.0 - math.exp(-GAME_DT_MS / p.baseline_tau_ms)
        self.up_base += b * (self.up_ema - self.up_base)
        self.down_base += b * (self.down_ema - self.down_base)
        tick_s = GAME_DT_MS / 1000.0
        self.gain_up = GAIN_TARGET_HZ / (self.up_base / tick_s + GAIN_FLOOR_HZ)
        self.gain_down = GAIN_TARGET_HZ / (self.down_base / tick_s + GAIN_FLOOR_HZ)
        eff_up = self.gain_up * self.up_ema / tick_s  # gain-corrected Hz
        eff_dn = self.gain_down * self.down_ema / tick_s
        drive = (eff_up - eff_dn) / (eff_up + eff_dn + 0.02)
        self.eff_up, self.eff_down = eff_up, eff_dn
        if p.decoder == "bangbang":
            paddle_vel = PADDLE_MAX_SPEED * float(np.clip(drive * p.decoder_gain, -1, 1))
        else:
            paddle_vel = PADDLE_MAX_SPEED * math.tanh(drive * p.decoder_gain)

        event = self.game.step(GAME_DT_MS / 1000.0, paddle_vel)
        # only the culture's own hits/misses drive its feedback and learning
        cevent = event if event in (EVENT_HIT, EVENT_MISS) else 0
        if cevent and p.learning == "rstdp" and self.plastic:
            outcome = 1.0 if cevent == EVENT_HIT else 0.0
            if p.rpe:
                surprise = outcome - self.hit_rate  # +ve for unexpected hits
                amount = (p.lr_hit if surprise > 0 else p.lr_miss) * surprise
            else:
                amount = p.lr_hit if cevent == EVENT_HIT else -p.lr_miss
            self.carry, self.elig = self.reinforce(self.carry, self.elig, jnp.float32(amount))
        if cevent:
            self.hit_rate += 0.1 * ((1.0 if cevent == EVENT_HIT else 0.0) - self.hit_rate)
        if cevent == EVENT_HIT:
            self.hit_fb_left = HIT_FB_MS
        elif cevent == EVENT_MISS:
            self.miss_fb_left = MISS_FB_S * 1000.0
            self.hit_fb_left = 0.0
        self.t_ms += GAME_DT_MS

        g = self.game
        return {
            "t": round(self.t_ms / 1000.0, 3),
            "ball": [round(g.x, 4), round(g.y, 4)],
            "waiting": g.wait_s > 0,
            "paddle": round(g.paddle_y, 4),
            "paddleSize": g.paddle_size,
            "ballSpeed": g.ball_speed,
            "rate": np.round(self.rate_ema, 2).tolist(),
            # motor electrodes as the decoder sees them: rate x region gain
            "motor": np.round(self._motor_display(), 2).tolist(),
            "upEff": round(eff_up, 2),
            "downEff": round(eff_dn, 2),
            "sens": sens_n.tolist(),
            "fb": fb_n.tolist(),
            "up": round(self.up_ema / (GAME_DT_MS / 1000.0), 2),
            "down": round(self.down_ema / (GAME_DT_MS / 1000.0), 2),
            "pop": int(spk.sum()),
            "event": event,
            "fbMode": "hit" if self.hit_fb_left > 0 else ("miss" if self.miss_fb_left > 0 else ""),
            "hits": g.hits,
            "misses": g.misses,
            "rally": g.rally,
            "best": g.best_rally,
            "mode": g.mode,
            "userPaddle": round(g.user_y, 4),
            "userScore": g.user_score,
            "botScore": g.bot_score,
        }

    def _motor_display(self) -> np.ndarray:
        """Per-electrode motor bar values in gain-corrected Hz.

        Each electrode sees only ~12 neurons, so its own rate is spiky; the
        bar averages it with its region's gain-corrected rate (the quantity
        the decoder compares) so bar heights follow the paddle's drive.
        """
        out = np.zeros(GRID * GRID, dtype=np.float32)
        out[self.up] = 0.5 * self.rate_ema[self.up] * self.gain_up + 0.5 * self.eff_up
        out[self.down] = 0.5 * self.rate_ema[self.down] * self.gain_down + 0.5 * self.eff_down
        return out

    def configure(self, ball_speed: float | None = None, paddle_size: float | None = None) -> None:
        if ball_speed is not None:
            self.game.ball_speed = float(np.clip(ball_speed, 0.1, 3.0))
        if paddle_size is not None:
            self.game.paddle_size = float(np.clip(paddle_size, 0.04, 0.9))

    def layout(self) -> dict:
        return {
            "type": "layout",
            "grid": GRID,
            "roles": self.roles.tolist(),
            "rows": [GRID - 1 - (i // GRID) for i in range(GRID * GRID)],
            "cols": [i % GRID for i in range(GRID * GRID)],
            "sensory": self.sensory,
            "up": self.up,
            "down": self.down,
            "feedback": self.feedback,
            "neurons": self.n,
            # neuron somata in electrode-pitch units, origin at array centre,
            # x -> grid columns, z -> grid rows (row 0 = far edge)
            "neuronPos": np.round(
                np.stack(
                    [
                        (self.positions[:, 0] - SUBSTRATE_UM / 2) / 200.0,
                        -(self.positions[:, 1] - SUBSTRATE_UM / 2) / 200.0,
                    ],
                    axis=1,
                ),
                3,
            ).tolist(),
            "excitatory": np.asarray(self.is_exc).astype(int).tolist(),
            "substrate": SUBSTRATE_UM / 200.0,
        }


if __name__ == "__main__":
    import sys

    pairs = eval(sys.argv[1]) if len(sys.argv) > 1 else [(G_EXC, G_INH)]
    for ge, gi in pairs:
        t0 = time.time()
        sim = DishPong(g_exc=ge, g_inh=gi)
        sim.warmup()
        build = time.time() - t0
        t0 = time.time()
        n = 400
        pops = []
        for _ in range(n):
            d = sim.step()
            pops.append(d["pop"])
        wall = time.time() - t0
        pops = np.array(pops)
        print(
            f"ge={ge} gi={gi} build+jit {build:.1f}s | {n * GAME_DT_MS / 1000 / wall:.2f}x realtime | "
            f"rate {pops.sum() / sim.n / (n * GAME_DT_MS / 1000):.1f} Hz | pop/20ms median {np.median(pops):.0f} "
            f"p95 {np.percentile(pops, 95):.0f} max {pops.max()} | hits {d['hits']} misses {d['misses']} "
            f"up {d['up']:.2f} down {d['down']:.2f}",
            flush=True,
        )
