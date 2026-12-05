// Web Worker: runs the closed-loop culture + pong engine off the main thread,
// paced to real time (one 20 ms game tick per 20 ms of wall clock).
import { Engine } from "./engine.js";

let eng = null;
let paused = false;

const settings = () => ({
  type: "settings",
  ballSpeed: eng.game.ballSpeed,
  paddleSize: eng.game.paddleSize,
  paused,
  mode: eng.game.mode,
});

self.onmessage = ({ data: m }) => {
  if (!eng) return;
  if ("ballSpeed" in m || "paddleSize" in m) eng.configure(m);
  if (m.mode === "observe" || m.mode === "play") eng.game.setMode(m.mode);
  if ("userDir" in m) eng.game.userDir = Math.max(-1, Math.min(1, m.userDir | 0));
  if (m.cmd === "reset") eng.reset();
  else if (m.cmd === "pause") {
    paused = "value" in m ? !!m.value : !paused;
    if (!paused) resync();
  }
  if (!("userDir" in m)) self.postMessage(settings());
};

const TICK_MS = 20;
const MAX_LAG_TICKS = 5; // further behind than this: slow down rather than catch up
let clock = 0;
let done = 0;
const resync = () => {
  clock = performance.now();
  done = 0;
};

function loop() {
  if (!paused) {
    const due = Math.floor((performance.now() - clock) / TICK_MS);
    if (due - done > MAX_LAG_TICKS) {
      clock = performance.now() - done * TICK_MS;
    }
    let n = 0;
    while (done < due && n < MAX_LAG_TICKS) {
      self.postMessage(eng.step());
      done++;
      n++;
    }
  }
  const wait = clock + (done + 1) * TICK_MS - performance.now();
  setTimeout(loop, Math.max(0, wait));
}

(async () => {
  const data = await (await fetch(new URL("./culture.json", import.meta.url))).json();
  eng = new Engine(data, data.seed ?? 0);
  self.postMessage(eng.layout());
  self.postMessage(settings());
  resync();
  loop();
})().catch((err) => self.postMessage({ type: "error", message: String(err) }));
