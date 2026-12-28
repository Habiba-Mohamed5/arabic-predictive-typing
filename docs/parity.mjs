// Does the model shipped to the browser behave like the one that produced the
// numbers? Type the same held-out sentences through the pruned model here and
// print what it saves.
import { readFileSync } from "node:fs";

const here = new URL(".", import.meta.url).pathname;
globalThis.window = {};
new Function(readFileSync(here + "model.js", "utf8"))();
const sample = JSON.parse(readFileSync(here + "sample.json", "utf8"));

const BACKOFF = 0.4, TOP_UNIGRAM = 200;

function build(raw) {
  const tri = new Map(), triTotal = new Map(), bi = new Map(), biTotal = new Map();
  for (const [a, b, row] of raw.tri) {
    const key = a + "|" + b;
    tri.set(key, row);
    triTotal.set(key, row.reduce((s, p) => s + p[1], 0));
  }
  for (const [a, row] of raw.bi) {
    bi.set(a, row);
    biTotal.set(a, row.reduce((s, p) => s + p[1], 0));
  }
  const uni = raw.uni.slice(0, TOP_UNIGRAM).map(([w, n]) => [w, 0.16 * n / raw.tokens]);
  return { tri, triTotal, bi, biTotal, uni };
}

function candidates(model, context) {
  const scores = new Map();
  if (context.length >= 2) {
    const k = context.at(-2) + "|" + context.at(-1);
    const row = model.tri.get(k), total = model.triTotal.get(k);
    if (row && total) for (const [w, n] of row) scores.set(w, n / total);
  }
  if (context.length >= 1) {
    const row = model.bi.get(context.at(-1)), total = model.biTotal.get(context.at(-1));
    if (row && total) for (const [w, n] of row) {
      const score = BACKOFF * n / total;
      if (score > (scores.get(w) || 0)) scores.set(w, score);
    }
  }
  for (const [w, s] of model.uni) if (s > (scores.get(w) || 0)) scores.set(w, s);
  return [...scores.entries()].sort((a, b) => b[1] - a[1]).slice(0, 50);
}

for (const register of ["prose", "tweets"]) {
  const model = build(window.MODELS[register]);
  let manual = 0, withModel = 0, completed = 0, positions = 0, top1 = 0;
  for (const sentence of sample[register]) {
    const ws = sentence.replace(/[\u064B-\u0652\u0670\u0640]/g, "").match(/[\u0621-\u064A\u0660-\u0669A-Za-z0-9_]+/g) || [];
    for (let i = 0; i < ws.length; i++) {
      const word = ws[i];
      const ranked = candidates(model, ws.slice(Math.max(0, i - 2), i));
      positions += 1;
      manual += word.length;
      if (ranked.length && ranked[0][0] === word) top1 += 1;
      let strokes = word.length;
      for (let L = 1; L <= word.length; L++) {
        const prefix = word.slice(0, L);
        const offered = ranked.filter(([w]) => w.startsWith(prefix)).slice(0, 3).map(([w]) => w);
        if (offered.includes(word)) { strokes = L; completed += 1; break; }
      }
      withModel += strokes;
    }
  }
  console.log(register, {
    positions,
    top1: +(top1 / positions).toFixed(4),
    saved: +(1 - withModel / manual).toFixed(4),
    completed: +(completed / positions).toFixed(4),
  });
}
