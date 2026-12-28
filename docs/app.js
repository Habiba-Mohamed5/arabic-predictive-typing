// The same model as model.py, pruned to what a browser can hold: trigram,
// backoff to bigram at 0.4, then the 200 most frequent words at 0.16.
// Nothing here learns or sends anything; the file next to this one is the model.

const BACKOFF = 0.4;
const TOP_UNIGRAM = 200;
const WORD = /[\u0621-\u064A\u0660-\u0669A-Za-z0-9_]+/g;
const MARKS = /[\u064B-\u0652\u0670\u0640]/g;

let model = null;
let accepted = 0;
let saved = 0;
let typedBefore = 0;

function load(register) {
  const raw = window.MODELS[register];
  const tri = new Map();
  const triTotal = new Map();
  for (const [a, b, row] of raw.tri) {
    const key = a + "\u0001" + b;
    tri.set(key, row);
    triTotal.set(key, row.reduce((sum, pair) => sum + pair[1], 0));
  }
  const bi = new Map();
  const biTotal = new Map();
  for (const [a, row] of raw.bi) {
    bi.set(a, row);
    biTotal.set(a, row.reduce((sum, pair) => sum + pair[1], 0));
  }
  const uni = raw.uni.slice(0, TOP_UNIGRAM).map(([w, n]) => [w, 0.16 * n / raw.tokens]);
  model = { tri, triTotal, bi, biTotal, uni, cache: new Map() };
}

function candidates(context) {
  const key = context.join("\u0001");
  const cached = model.cache.get(key);
  if (cached) return cached;
  const scores = new Map();
  if (context.length >= 2) {
    const k = context[context.length - 2] + "\u0001" + context[context.length - 1];
    const row = model.tri.get(k);
    const total = model.triTotal.get(k);
    if (row && total) for (const [w, n] of row) scores.set(w, n / total);
  }
  if (context.length >= 1) {
    const last = context[context.length - 1];
    const row = model.bi.get(last);
    const total = model.biTotal.get(last);
    if (row && total) for (const [w, n] of row) {
      const score = BACKOFF * n / total;
      if (score > (scores.get(w) || 0)) scores.set(w, score);
    }
  }
  for (const [w, score] of model.uni) {
    if (score > (scores.get(w) || 0)) scores.set(w, score);
  }
  const ranked = [...scores.entries()].sort((a, b) => b[1] - a[1]);
  if (model.cache.size > 20000) model.cache.clear();
  model.cache.set(key, ranked);
  return ranked;
}

function split(text) {
  const trimmed = text.replace(/\s+$/, "");
  const words = trimmed ? trimmed.split(/\s+/) : [];
  const tail = /\s$/.test(text) ? "" : (words.pop() || "");
  return { context: words.slice(-2), partial: tail };
}

function suggestions(text) {
  const { context, partial } = split(text);
  const ranked = candidates(context);
  if (!partial) return ranked.slice(0, 3);
  const matches = [];
  for (const [w, score] of ranked) {
    if (w.startsWith(partial) && w !== partial) matches.push([w, score]);
    if (matches.length === 3) break;
  }
  return matches;
}

function accept(word) {
  const box = document.getElementById("box");
  const text = box.value;
  const { partial } = split(text);
  const cut = text.length - partial.length;
  box.value = text.slice(0, cut) + word + " ";
  saved += Math.max(0, word.length - partial.length);
  typedBefore += partial.length;
  accepted += 1;
  render();
  box.focus();
}

function render() {
  const box = document.getElementById("box");
  const chips = document.getElementById("chips");
  chips.textContent = "";
  for (const [word] of suggestions(box.value)) {
    const button = document.createElement("button");
    button.className = "chip";
    button.type = "button";
    button.textContent = word;
    button.addEventListener("click", () => accept(word));
    chips.appendChild(button);
  }
  document.getElementById("accepted").textContent = String(accepted);
  document.getElementById("saved").textContent = String(saved);
  const total = saved + typedBefore;
  document.getElementById("rate").textContent =
    total ? Math.round(100 * saved / total) + "%" : "0%";
}

function setRegister(register) {
  load(register);
  for (const button of document.querySelectorAll("[data-register]")) {
    button.classList.toggle("on", button.dataset.register === register);
  }
  render();
}

document.addEventListener("DOMContentLoaded", () => {
  const box = document.getElementById("box");
  box.addEventListener("input", render);
  box.addEventListener("keydown", (event) => {
    if (event.key !== "Tab") return;
    const first = suggestions(box.value)[0];
    if (!first) return;
    event.preventDefault();
    accept(first[0]);
  });
  for (const button of document.querySelectorAll("[data-register]")) {
    button.addEventListener("click", () => setRegister(button.dataset.register));
  }
  setRegister("prose");
});
