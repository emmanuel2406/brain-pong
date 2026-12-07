# brain pong

A simulated dish of cortical neurons playing Pong, and a way to watch it think.

**Live:** https://brain-pong-eta.vercel.app

![Play mode: the user's paddle on the left, the culture's paddle on the right, and the 8x8 electrode array with UP (blue) and DOWN (orange) motor regions firing](docs/play.png)

## Why

In 2022, Cortical Labs grew living neurons on a multi-electrode array and closed a loop around them. The ball's position was fed in as electrical stimulation, activity in two regions of the dish moved a paddle, and the culture got feedback on how it did ([Kagan et al., *Neuron* 2022](https://doi.org/10.1016/j.neuron.2022.09.001), "DishBrain"). A hit was followed by a predictable stimulus and a miss by an unpredictable one. The idea, taken from the free-energy principle, is that a network trying to make its inputs predictable should learn to hit the ball, because hitting is what keeps its world predictable. Over minutes, the real cultures held longer rallies than controls.

That result is easy to state and hard to picture. What is the dish actually receiving? Which electrodes are reading and which are writing? What does "the culture moved the paddle up" look like in the activity? This project rebuilds the DishBrain loop around a biophysically grounded simulated culture and shows it as it runs. You can see the stimulation going in, the motor activity coming out and the feedback after each rally, all on the electrode grid.

## What you're looking at

**The game (left).** The culture controls the paddle on the right. In *observe* mode the left side is a wall, as in the original experiment. In *play with* mode the wall becomes a paddle that you steer, so you play against the dish while its side of the loop stays the same. The colored haze around the culture's paddle shows the pull of its two motor regions.

**The chip (right).** This is a 64-electrode array, 8x8 at 200 µm pitch, under 1000 simulated neurons. A bar rises from each electrode tile:

- **Sensory stimulation (yellow, S1-S8).** These electrodes *read in* the game. The ball's height picks which electrode fires (place code), and its distance from the paddle sets how often it fires, from 4 to 40 Hz (rate code).
- **Feedback stimulation (purple).** These electrodes deliver the outcome signal that drives learning. After a hit they give a brief, regular 100 Hz burst (predictable). After a miss they give scattered random pulses (unpredictable).
- **UP (blue) and DOWN (orange).** These electrodes *read out* the decision. Spiking in each region is counted, normalized to a 20 Hz target as in the paper, and the difference drives the paddle.
- **Record (grey).** These electrodes only listen.

Individual action potentials are not drawn. The bars show electrode-level activity, which is what an experimenter with a real MEA sees.

The ball speed and paddle size can be changed while it runs, which makes the task harder or easier without resetting the network.

## The simulated culture

The neurons, synapses and electrode array come from [BL-1](https://github.com/m9h/bl1), an open in-silico cortical culture model:

- 1000 Izhikevich neurons (excitatory and inhibitory subtypes) placed on a 1.5 mm substrate, with distance-dependent connectivity
- conductance-based AMPA, NMDA (with magnesium block), GABA_A and GABA_B synapses
- Tsodyks-Markram short-term plasticity and spike-timing-dependent plasticity, so the network rewires as it plays
- the CL1 64-channel MEA geometry, with distance-dependent stimulation and detection

Like real dissociated cultures, the network fires in spontaneous bursts at a few Hz. Those bursts are visible as surges across the whole chip.

## Does it learn?

Not reliably at this scale, and the visualization shows why. In the simulation the ball's position explains under about 16% of the difference between UP and DOWN activity. Network-wide bursts drive the rest, and stimulation at one electrode barely reaches motor regions 600 µm away in a sparse 1000-neuron culture. Reward-gated plasticity, stronger feedback and alternative electrode layouts made the paddle explore more but did not raise the hit rate in 4-minute runs. That gap between the simulation and the biological result is part of what makes the setup interesting to explore.

## How it's built

All computation runs in the browser. BL-1 (Python/JAX) builds the culture once and exports it to `web/culture.json`. `web/engine.js` integrates the same equations in a Web Worker in real time, using event-driven synaptic updates, and three.js renders the chip. `server/sim.py` is the original JAX implementation, kept as the reference that the JavaScript engine is checked against. Firing rate, burst rate and burst size match within run-to-run variation.
