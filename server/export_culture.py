"""Build the culture with BL-1 and export it for the in-browser engine.

    .venv/bin/python -m server.export_culture [--seed 0] [--out web/culture.json]

BL-1 creates everything structural (neuron placement, Izhikevich cell types,
distance-dependent E/I connectivity and weights, STP parameters, CL1 MEA
geometry, electrode detection / stimulation maps). The browser engine
(web/engine.js) then integrates the same equations as server/sim.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bl1.core import izhikevich as izh_mod
from bl1.core import synapses as syn_mod

from . import sim as S


def _r(a, nd=6):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def export(seed: int = 0) -> dict:
    d = S.DishPong(seed=seed)
    n = d.n
    We = np.asarray(d.W_exc0)  # W[post, pre]
    Wi = np.asarray(d.W_inh)
    is_exc = np.asarray(d.is_exc)
    mask = (We > 0) & is_exc[None, :]
    post_e, pre_e = np.nonzero(mask)
    post_i, pre_i = np.nonzero(Wi > 0)
    stim = np.asarray(d.stim_map)  # (E, N)
    det = np.asarray(d.det_map) > 0  # (E, N)
    p, sp = d.p, d.stdp_params
    lay = d.layout()

    return {
        "seed": seed,
        "n": n,
        "constants": {
            "DT_MS": S.DT_MS,
            "GAME_DT_MS": S.GAME_DT_MS,
            "V_PEAK": izh_mod.V_PEAK,
            "E_AMPA": syn_mod.E_AMPA,
            "E_GABA_A": syn_mod.E_GABA_A,
            "E_NMDA": syn_mod.E_NMDA,
            "E_GABA_B": syn_mod.E_GABA_B,
            "MG_CONC": syn_mod.MG_CONC,
            "TAU_AMPA": syn_mod.TAU_AMPA,
            "TAU_GABA_A": syn_mod.TAU_GABA_A,
            "TAU_NMDA_RISE": syn_mod.TAU_NMDA_RISE,
            "TAU_NMDA_DECAY": syn_mod.TAU_NMDA_DECAY,
            "TAU_GABA_B_RISE": syn_mod.TAU_GABA_B_RISE,
            "TAU_GABA_B_DECAY": syn_mod.TAU_GABA_B_DECAY,
            "NMDA_NORM": float(syn_mod._NMDA_NORM),
            "GABA_B_NORM": float(syn_mod._GABA_B_NORM),
            "NMDA_RATIO": S.NMDA_RATIO,
            "NOISE_MEAN": S.NOISE_MEAN,
            "NOISE_STD": p.noise_std,
            "PULSE_STEPS": S.PULSE_STEPS,
            "HIT_FB_HZ": S.HIT_FB_HZ,
            "HIT_FB_MS": S.HIT_FB_MS,
            "MISS_FB_HZ": p.miss_fb_hz,
            "MISS_FB_S": S.MISS_FB_S,
            "PADDLE_MAX_SPEED": S.PADDLE_MAX_SPEED,
            "USER_PADDLE_SPEED": S.USER_PADDLE_SPEED,
            "USER_MISS_WAIT_S": S.USER_MISS_WAIT_S,
            "DECODE_TAU_MS": S.DECODE_TAU_MS,
            "BASELINE_TAU_MS": p.baseline_tau_ms,
            "DECODER_GAIN": p.decoder_gain,
            "GAIN_TARGET_HZ": S.GAIN_TARGET_HZ,
            "GAIN_FLOOR_HZ": S.GAIN_FLOOR_HZ,
            "STDP_A_PLUS": sp.A_plus,
            "STDP_A_MINUS": sp.A_minus,
            "STDP_TAU_PLUS": sp.tau_plus,
            "STDP_TAU_MINUS": sp.tau_minus,
            "STDP_W_MAX": sp.w_max,
            "STDP_W_MIN": sp.w_min,
            "STDP_SCALE": p.stdp_scale,
        },
        "izh": {k: _r(getattr(d.izh, k)) for k in ("a", "b", "c", "d")},
        "stp": {
            "U": _r(d.stp_params.U),
            "tau_rec": _r(d.stp_params.tau_rec),
            "tau_fac": _r(d.stp_params.tau_fac),
        },
        "exc": {"pre": pre_e.tolist(), "post": post_e.tolist(), "w": _r(We[post_e, pre_e], 7)},
        "inh": {"pre": pre_i.tolist(), "post": post_i.tolist(), "w": _r(Wi[post_i, pre_i], 7)},
        "detect": [np.nonzero(det[e])[0].tolist() for e in range(det.shape[0])],
        "stim": [
            {"idx": np.nonzero(stim[e] > 0)[0].tolist(), "amp": _r(stim[e][stim[e] > 0], 4)}
            for e in range(stim.shape[0])
        ],
        "layout": {k: v for k, v in lay.items() if k != "type"},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "web" / "culture.json"))
    a = ap.parse_args()
    data = export(a.seed)
    Path(a.out).write_text(json.dumps(data, separators=(",", ":")))
    print(
        f"wrote {a.out}: {data['n']} neurons, {len(data['exc']['w'])} exc + "
        f"{len(data['inh']['w'])} inh synapses, {Path(a.out).stat().st_size / 1e3:.0f} kB"
    )


if __name__ == "__main__":
    main()
