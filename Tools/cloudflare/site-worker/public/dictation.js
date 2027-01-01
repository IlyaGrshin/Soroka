// The onboarding's first page, for the web: the greeting dictated into the page through the caret overlay.
// A port of App/Soroka/Views/CaretOverlay (CaretOverlayView, OverlayText, DictationDemo) and
// Packages/SorokaKit/Sources/SorokaInput/OverlayLayout.swift (OverlayShape, OverlayOutline): the same layout rules,
// springs and timings. Core Animation layers become canvas passes, SwiftUI words become DOM spans.

// MARK: - Script (DemoScript.welcome)

/** The greeting's sentences as words, set by `start`. Words split at plain spaces only: a no-break space keeps two
 *  words together, as one word both when they wrap and when they are dictated. */
let SCRIPT = [];
/** The recognizer's first guess for the app's name in sentence 1, fixed by the next partial. */
let REVISION = "";
const PACE = [210, 170, 260, 190, 230, 160, 280, 200];
/** The landing plays the onboarding's script faster (its pauses, not its springs): a page is read at a glance. */
const TEMPO = 0.45;
const words = (text) => text.split(" ").filter(Boolean);

// MARK: - Metrics (DemoStage.Layout.welcome, OverlayLayout.Metrics)

/** The page is laid out in rem (site.css): the metrics below are points at the default 16 px root and scale with the
 *  reader's font size, so the dictated text stays in step with the stage. */
const REM = parseFloat(getComputedStyle(document.documentElement).fontSize) / 16 || 1;
const FAMILY = '-apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif';
const FONT_SIZE = 20 * REM; // CaretOverlayView.fontSize(forCaretHeight: 20 / 0.8)
const FONT = `500 ${FONT_SIZE}px ${FAMILY}`;
const DOC_LINE_SPACING = 9 * REM;
/** A phrase starting with less room than this left on the line starts a new line. */
const NEW_LINE_BELOW = 120 * REM;
const METRICS = Object.fromEntries(
  Object.entries({ paddingX: 8, paddingY: 6, caretWidth: 3.5, minCaretHeight: 12, multilineRadius: 14 }).map(([k, v]) => [k, v * REM]),
);
/** The bubble's body: the night sky's blue, so it belongs to the page. */
const TINT = "rgba(38, 61, 133, 0.88)";
const TINT_STROKE = "rgba(255, 255, 255, 0.14)";
/** GlowPalette.colors, closed loop for the conic fields. */
const GLOW = ["#3D85FF", "#8CB8FF", "#6180FF", "#3361FF", "#5C9EFF", "#4D70FF", "#3D85FF"];
const GLOW_STRENGTH = 0.85; // dark appearance
/** Room around the stage for the glow. */
const MARGIN = 48 * REM; // .stage .fx in site.css

const measure = document.createElement("canvas").getContext("2d");
measure.font = FONT;
const widthOf = (s) => measure.measureText(s).width;
const SPACE = widthOf(" ");
const LINE_HEIGHT = (() => {
  const m = measure.measureText("Hg");
  const h = (m.fontBoundingBoxAscent ?? 0) + (m.fontBoundingBoxDescent ?? 0);
  return h > 0 ? Math.ceil(h) : Math.ceil(24 * REM);
})();
const PITCH = LINE_HEIGHT + DOC_LINE_SPACING;

// MARK: - Timing

/** SwiftUI / CASpringAnimation(perceptualDuration:bounce:): mass 1, stiffness (2π/d)², damping 4π(1 − bounce)/d. */
function spring(duration, bounce) {
  const w0 = (2 * Math.PI) / duration, z = 1 - bounce;
  let curve, envelope;
  if (z < 1) {
    const wd = w0 * Math.sqrt(1 - z * z);
    curve = (t) => 1 - Math.exp(-z * w0 * t) * (Math.cos(wd * t) + ((z * w0) / wd) * Math.sin(wd * t));
    envelope = (t) => Math.exp(-z * w0 * t) * Math.hypot(1, (z * w0) / wd);
  } else {
    curve = (t) => 1 - Math.exp(-w0 * t) * (1 + w0 * t);
    envelope = (t) => Math.exp(-w0 * t) * (1 + w0 * t);
  }
  let settle = 0;
  while (settle < 5 && envelope(settle) > 1e-3) settle += 1 / 240;
  return { duration: settle, curve };
}

function bezier(x1, y1, x2, y2, duration) {
  const at = (a, b, t) => 3 * a * t * (1 - t) ** 2 + 3 * b * t * t * (1 - t) + t ** 3;
  const slope = (a, b, t) => 3 * a * (1 - t) ** 2 + 6 * (b - a) * t * (1 - t) + 3 * (1 - b) * t * t;
  return {
    duration,
    curve(time) {
      const x = Math.min(1, Math.max(0, time / duration));
      let t = x;
      for (let i = 0; i < 8; i++) {
        const d = slope(x1, x2, t);
        if (Math.abs(d) < 1e-6) break;
        t -= (at(x1, x2, t) - x) / d;
      }
      t = Math.min(1, Math.max(0, t));
      return at(y1, y2, t);
    },
  };
}
const easeOut = (d) => bezier(0, 0, 0.58, 1, d);
const easeIn = (d) => bezier(0.42, 0, 1, 1, d);
const easeInOut = bezier(0.42, 0, 0.58, 1, 1);

/** CaretOverlayView.Motion: (duration, bounce) of each spring. */
const MOTION = {
  appear: [0.35, 0.3],
  expand: [0.5, 0.2], // the iPadOS-pointer stretch
  grow: [0.3, 0],
  move: [0.45, 0.12],
  collapse: [0.38, 0], // no overshoot below the caret's width
  disappear: [0.28, 0],
};
const motionSpring = (m) => spring(...MOTION[m]);
/** Opacity: no overshoot, the spring's timing. */
const motionFade = (m) => easeOut(MOTION[m][0] * 0.7);
const TEXT_SPRING = spring(0.42, 0.18);

const lerp = (a, b, p) => (Array.isArray(a) ? a.map((v, i) => v + (b[i] - v) * p) : a + (b - a) * p);

/** A model value with an optional animation from what is on screen, like a layer property: an interrupted
 *  animation continues from where it visibly is. */
class Value {
  constructor(v) { this.model = v; this.anim = null; }
  set(v, timing, now = performance.now(), delay = 0) {
    const from = this.anim ? this.get(now) : this.model;
    this.model = v;
    this.anim = timing ? { from, to: v, start: now + delay * 1000, timing } : null;
  }
  get(now) {
    if (!this.anim) return this.model;
    const { from, to, start, timing } = this.anim;
    const t = (now - start) / 1000;
    if (t <= 0) return from;
    if (t >= timing.duration) { this.anim = null; return this.model; }
    return lerp(from, to, timing.curve(t));
  }
  get animating() { return this.anim !== null; }
}

// MARK: - Geometry (OverlayShape, OverlayOutline)

const rect = (x, y, w, h) => ({ x, y, w, h });
const maxX = (r) => r.x + r.w;
const maxY = (r) => r.y + r.h;
const union = (...rs) => {
  const x = Math.min(...rs.map((r) => r.x)), y = Math.min(...rs.map((r) => r.y));
  return rect(x, y, Math.max(...rs.map(maxX)) - x, Math.max(...rs.map(maxY)) - y);
};

function shapeFromRect(r, radius) {
  const corner = rect(r.x, maxY(r), 0, 0);
  return { top: r, middle: corner, bottom: corner, radius };
}

function snapped(input, threshold) {
  const lines = input.map((r) => ({ ...r }));
  let changed = true, passes = 0;
  while (changed && passes < lines.length * lines.length) {
    changed = false;
    passes++;
    for (let i = 0; i < lines.length - 1; i++) {
      const a = { ...lines[i] }, b = { ...lines[i + 1] };
      if (maxX(a) !== maxX(b) && Math.abs(maxX(a) - maxX(b)) < threshold) {
        const right = Math.max(maxX(a), maxX(b));
        lines[i].w = right - a.x;
        lines[i + 1].w = right - b.x;
        changed = true;
      }
      if (a.x !== b.x && Math.abs(a.x - b.x) < threshold) {
        const left = Math.min(a.x, b.x);
        lines[i] = rect(left, a.y, maxX(lines[i]) - left, a.h);
        lines[i + 1] = rect(left, b.y, maxX(lines[i + 1]) - left, b.h);
        changed = true;
      }
    }
  }
  return lines;
}

function shapeFromLines(input, radius, lineRadius) {
  const lines = snapped(input, radius);
  if (!lines.length) return shapeFromRect(rect(0, 0, 0, 0), radius);
  const first = lines[0], last = lines[lines.length - 1];
  if (lines.length === 1) return shapeFromRect(first, lineRadius);
  const between = lines.slice(1, -1);
  const middle = between.length ? union(...between) : rect(last.x, maxY(first), last.w, 0);
  return { top: first, middle, bottom: last, radius };
}

const shapeBounds = (s) => union(s.top, s.middle, s.bottom);

/** OverlayShape.path() as numbers: the move point, then 12 × (line end, two controls, curve end). Always the same
 *  length, so any outline morphs into any other corner to corner. */
function shapePoints(s) {
  const { top, middle, bottom, radius } = s;
  const P = [
    [top.x, top.y], [maxX(top), top.y], [maxX(top), maxY(top)],
    [maxX(middle), middle.y], [maxX(middle), maxY(middle)],
    [maxX(bottom), bottom.y], [maxX(bottom), maxY(bottom)],
    [bottom.x, maxY(bottom)], [bottom.x, bottom.y],
    [middle.x, maxY(middle)], [middle.x, middle.y],
    [top.x, maxY(top)],
  ];
  const n = P.length;
  const same = (a, b) => Math.abs(a[0] - b[0]) < 0.01 && Math.abs(a[1] - b[1]) < 0.01;
  const distinct = (i, step) => {
    let j = i;
    for (let k = 0; k < n; k++) {
      j = (j + step + n) % n;
      if (!same(P[j], P[i])) return P[j];
    }
    return null;
  };
  const unit = (dx, dy) => { const l = Math.hypot(dx, dy); return l > 0 ? [dx / l, dy / l] : [1, 0]; };
  const K = 0.5523; // cubic approximation of a quarter circle
  const corners = P.map((v, i) => {
    // The last of a coincident group carries the corner.
    const rounds = !same(P[(i + 1) % n], v);
    const previous = distinct(i, -1), next = distinct(i, 1);
    if (!rounds || !previous || !next) return [v, v, v, v];
    const inLength = Math.hypot(v[0] - previous[0], v[1] - previous[1]);
    const outLength = Math.hypot(next[0] - v[0], next[1] - v[1]);
    const r = Math.max(0, Math.min(radius, inLength / 2, outLength / 2));
    const din = unit(v[0] - previous[0], v[1] - previous[1]);
    const dout = unit(next[0] - v[0], next[1] - v[1]);
    const start = [v[0] - din[0] * r, v[1] - din[1] * r];
    const end = [v[0] + dout[0] * r, v[1] + dout[1] * r];
    return [start, [start[0] + din[0] * r * K, start[1] + din[1] * r * K],
      [end[0] - dout[0] * r * K, end[1] - dout[1] * r * K], end];
  });
  // The rest of a coincident group waits where its rounded corner starts.
  for (let i = 0; i < n; i++) {
    if (!same(P[(i + 1) % n], P[i])) continue;
    let carrier = i;
    for (let k = 0; k < n && same(P[(carrier + 1) % n], P[i]); k++) carrier = (carrier + 1) % n;
    const start = corners[carrier][0];
    corners[i] = [start, start, start, start];
  }
  const out = [...corners[0][3]];
  for (let i = 1; i <= n; i++) for (const p of corners[i % n]) out.push(p[0], p[1]);
  return out;
}

function pathString(a) {
  let d = `M${a[0]} ${a[1]}`;
  for (let i = 2; i < a.length; i += 8) {
    d += `L${a[i]} ${a[i + 1]}C${a[i + 2]} ${a[i + 3]} ${a[i + 4]} ${a[i + 5]} ${a[i + 6]} ${a[i + 7]}`;
  }
  return d + "Z";
}

const pointShape = (x, y) => shapeFromRect(rect(x, y, 0, 0), 0);

function outlineFromRect(r, radius) {
  return { first: shapeFromRect(r, radius), second: pointShape(r.x + r.w / 2, r.y + r.h / 2), tail: null, merged: false };
}

/** Lines of text: the first line and the rest, one staircase once they stand under each other (`merged`), two shapes
 *  until then. `merged` undefined: decided by how far the lines overlap. */
function outlineFromLines(input, radius, lineRadius, merged) {
  const lines = snapped(input, radius);
  if (!lines.length) return outlineFromRect(rect(0, 0, 0, 0), radius);
  if (lines.length === 1) return outlineFromRect(lines[0], lineRadius);
  const head = lines[0];
  const tail = shapeFromLines(lines.slice(1), radius, lineRadius);
  const tb = shapeBounds(tail);
  const overlap = Math.min(maxX(head), maxX(tb)) - Math.max(head.x, tb.x);
  if (merged ?? overlap >= 2 * radius) {
    return { first: shapeFromLines(lines, radius, lineRadius), second: pointShape(tb.x + tb.w / 2, tb.y + tb.h / 2), tail, merged: true };
  }
  return { first: shapeFromRect(head, lineRadius), second: tail, tail, merged: false };
}
function outlineBounds(o) {
  const s = shapeBounds(o.second);
  return s.w > 0 || s.h > 0 ? union(shapeBounds(o.first), s) : shapeBounds(o.first);
}

function cornerRadius(r, lineHeight) {
  const half = Math.max(0.5, Math.min(r.w, r.h) / 2);
  const singleLine = r.h <= lineHeight + 2 * METRICS.paddingY + 1;
  return singleLine ? half : Math.min(half, METRICS.multilineRadius);
}

// MARK: - Overlay (CaretOverlayView)

const ACTIVE_IN = { o: 0, x: 0, y: FONT_SIZE * 0.45, s: 0.96, b: 3 };
const IDENTITY = { o: 1, x: 0, y: 0, s: 1, b: 0 };
const mix = (a, b, p) => ({ o: lerp(a.o, b.o, p), x: lerp(a.x, b.x, p), y: lerp(a.y, b.y, p), s: lerp(a.s, b.s, p), b: lerp(a.b, b.b, p) });

class Overlay {
  constructor(stage, width) {
    this.stage = stage;
    this.column = width;
    this.canvas = stage.querySelector(".fx");
    this.ctx = this.canvas.getContext("2d");
    this.glow = document.createElement("canvas");
    this.rim = document.createElement("canvas");
    this.layer = stage.querySelector(".bubble-text");
    this.phase = "hidden";
    this.caret = rect(0, 0, 0, LINE_HEIGHT);
    this.collapsed = true;
    this.textWidth = 0;
    // OverlayTextModel
    this.words = [];
    this.exit = "revise";
    this.commitDirection = -1;
    this.lineSpacing = 2;
    /** Where the live words go in the page's paragraph (`Page.layout`): each word's position and each line's extent. */
    this.layout = { positions: [], lines: [] };
    /** Called on every frame the overlay draws (the page's words move with it). */
    this.onFrame = null;
    // Outline. Two modes: "points" morphs the outline's path corner to corner (the caret, and the bubble opening out
    // of it or collapsing into it); "lines" springs each line of the bubble on its own and builds the outline from
    // them every frame, so a new line grows out of the corner it starts at and two pieces melt together where they
    // meet, instead of a fixed-structure path sliding its blocks across the text.
    this.mode = "points";
    const zero = shapePoints(pointShape(0, 0));
    this.first = new Value(zero);
    this.second = new Value(zero);
    /** "lines" mode: flow line index → Value([x, y, w, h]). */
    this.lineValues = new Map();
    /** Whether the drawn lines are one staircase; a change cross-fades the rim (`fade`). */
    this.merged = null;
    this.fade = null;
    /** The outline drawn last (its dominant pieces), where a switch to "points" starts from. */
    this.drawn = { first: zero, second: zero };
    this.rimWidth = new Value(0);
    this.center = new Value([0, 0]);
    this.shadowRadius = new Value(6);
    this.glowOpacity = new Value(0);
    this.fillOpacity = new Value(0);
    this.rimOpacity = new Value(0);
    this.running = false;
    this.ambientStart = 0;
    this.resize();
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.column + 2 * MARGIN, h = this.stage.clientHeight + 2 * MARGIN;
    for (const c of [this.canvas, this.glow, this.rim]) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.dpr = dpr;
  }

  // Public API

  /** The real caret thickens and lights up at `caret`. */
  show(caret) {
    this.caret = caret;
    this.lineSpacing = Math.max(4, PITCH - LINE_HEIGHT);
    this.exit = "revise";
    this.clearWords();
    this.textWidth = 0;
    this.collapsed = true;
    this.phase = "caret";
    // Start as the thin system caret, then grow into the glowing one.
    this.toPoints(this.thinCaret(), false, 0, null);
    this.ambientStart = performance.now();
    this.toPoints(this.caretShape(), false, 1, "appear");
    this.run();
  }

  /** The live text, laid out where it will stand in the page (`layout`), so nothing moves when it goes in; the last
   *  `volatileCount` words are dimmed. Revised words cross-fade; new ones flow in. */
  setText(string, volatileCount = 0, layout = { positions: [], lines: [] }) {
    if (this.phase === "hidden") return;
    this.exit = "revise";
    this.layout = layout;
    this.setWords(string, volatileCount);
    if (!string) {
      this.collapsed = true;
      this.relayout("collapse");
    } else if (this.collapsed) {
      this.collapsed = false;
      this.relayout("expand");
    } else {
      // Follows each word, without the opening stretch.
      this.relayout("grow");
    }
  }

  /** The text goes into the field: words flow into the caret at its end and the bubble collapses there. */
  commit(caret) {
    if (this.phase === "hidden") return;
    this.collapsed = true;
    this.exit = "commit";
    this.commitDirection = caret.x >= this.caret.x ? 1 : -1;
    this.caret = caret;
    this.relayout("collapse");
    // Removal transitions are read from the previous render: clear on the next turn.
    setTimeout(() => this.setWords(""), 0);
  }

  moveCaret(caret) {
    if (this.phase === "hidden") return;
    this.caret = caret;
    this.relayout("move");
  }

  /** Thin back down and fade out; resolves when nothing is visible. */
  hide() {
    if (this.phase === "hidden") return Promise.resolve();
    this.phase = "hidden";
    this.collapsed = true;
    this.exit = "revise";
    this.setWords("");
    this.toPoints(this.thinCaret(), false, 0, "disappear");
    return new Promise((done) => setTimeout(() => { this.running = false; done(); }, motionSpring("disappear").duration * 1000 + 50));
  }

  // Layout

  relayout(motion) {
    if (this.phase === "hidden") return;
    if (this.collapsed || this.textWidth < 1) {
      this.phase = "caret";
      this.toPoints(this.caretShape(), false, 1, motion);
    } else {
      this.phase = "bubble";
      this.toLines(this.flowLines(), motion);
    }
  }

  caretShape() {
    const h = Math.max(this.caret.h, METRICS.minCaretHeight);
    const r = rect(this.caret.x - METRICS.caretWidth / 2, this.caret.y + this.caret.h / 2 - h / 2, METRICS.caretWidth, h);
    return outlineFromRect(r, cornerRadius(r, LINE_HEIGHT));
  }

  thinCaret() {
    const r = rect(this.caret.x - 0.75, this.caret.y, 1.5, Math.max(this.caret.h, METRICS.minCaretHeight));
    return outlineFromRect(r, cornerRadius(r, LINE_HEIGHT));
  }

  /** The rect around each line of the live words (lines meet halfway between them), keyed by the page's line. */
  flowLines() {
    const pad = { x: METRICS.paddingX, y: this.lineSpacing / 2 };
    return this.layout.lines.map((l) => ({
      index: l.line,
      r: rect(l.minX - pad.x, l.y - pad.y, l.maxX - l.minX + 2 * pad.x, LINE_HEIGHT + 2 * pad.y),
    }));
  }

  /** Corner radius of a multi-line outline, and of a single line (a pill). */
  get radii() {
    const lineRadius = (LINE_HEIGHT + this.lineSpacing) / 2;
    return [Math.min(METRICS.multilineRadius, lineRadius), lineRadius];
  }

  // Words (OverlayTextModel, OverlayTextView, WordView)

  clearWords() {
    for (const w of this.words) w.el.remove();
    this.words = [];
    for (const el of this.layer.querySelectorAll(".word")) el.remove();
  }

  setWords(text, volatileCount = 0) {
    const now = performance.now();
    const tokens = words(text);
    const firstVolatile = tokens.length - Math.min(Math.max(0, volatileCount), tokens.length);
    let fresh = 0;
    const next = tokens.map((token, index) => {
      const id = `${index}\u001f${token}`;
      const kept = this.words.find((w) => w.id === id);
      if (kept) { kept.volatile = index >= firstVolatile; return kept; }
      const word = this.makeWord(id, token, Math.min(fresh, 6) * 0.055, index >= firstVolatile, now);
      fresh++;
      return word;
    });
    for (const w of this.words) if (!next.includes(w)) this.removeWord(w, now);
    this.words = next;
    for (const w of next) w.el.classList.toggle("volatile", w.volatile);
    this.layoutWords(true);
  }

  makeWord(id, text, delay, volatile, now) {
    const el = document.createElement("span");
    el.className = "word";
    const solid = document.createElement("span");
    solid.className = "solid";
    solid.textContent = text;
    const tint = document.createElement("span");
    tint.className = "tint";
    tint.textContent = text;
    tint.setAttribute("aria-hidden", "true");
    el.append(solid, tint);
    // Unseen until the next frame places it (it would flash at the stage's corner).
    el.style.opacity = "0";
    this.layer.append(el);
    // Arrives tinted with the glow palette, then settles into the text color.
    requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add("settled")));
    const progress = new Value(0);
    progress.set(1, TEXT_SPRING, now, delay);
    return { id, text, el, volatile, width: widthOf(text), pos: null, progress, exiting: null };
  }

  removeWord(w, now) {
    const from = this.effect(w, now);
    const to = this.exit === "commit"
      ? { o: 0, x: this.commitDirection * FONT_SIZE * 0.9, y: 0, s: 0.82, b: 1.5 }
      : { o: 0, x: 0, y: -FONT_SIZE * 0.3, s: 1, b: 2 };
    const progress = new Value(0);
    progress.set(1, this.exit === "commit" ? easeIn(0.22) : easeOut(0.18), now);
    w.exiting = { from, to, progress };
    // A removed word keeps moving with its line (the page's copy of it does too, `Page.append`).
    if (!w.pos) w.pos = new Value([0, 0]);
    this.leaving = this.leaving || [];
    this.leaving.push(w);
  }

  /** Words move to their place in the paragraph (a centered line shifts as words join it). A new word starts right
   *  after the word before it as that one stands now and moves with the line on the same spring, so the words never
   *  run into each other while the line re-centers. */
  layoutWords(animated) {
    const now = performance.now();
    const { positions, lines, after } = this.layout;
    this.textWidth = lines.length ? Math.max(...lines.map((l) => l.maxX - l.minX)) : 0;
    this.words.forEach((w, i) => {
      const target = positions[i] ?? [0, 0];
      if (w.pos) {
        if (w.pos.model[0] !== target[0] || w.pos.model[1] !== target[1]) w.pos.set(target, animated ? TEXT_SPRING : null, now);
        return;
      }
      const prev = this.words[i - 1];
      const start = !animated ? null
        : prev ? (prev.pos.model[1] === target[1] ? prev.pos.get(now)[0] + prev.width + SPACE : null)
        : after && after[1] === target[1] ? after[0] : null;
      w.pos = new Value(start === null ? target : [start, target[1]]);
      if (start !== null) w.pos.set(target, TEXT_SPRING, now);
    });
  }

  /** The shown words' positions, in flight or not (the page takes them over when the words go in). */
  positionValues() {
    return this.words.map((w) => {
      const copy = new Value(w.pos.model);
      copy.anim = w.pos.anim && { ...w.pos.anim };
      return copy;
    });
  }

  effect(w, now) {
    if (w.exiting) return mix(w.exiting.from, w.exiting.to, w.exiting.progress.get(now));
    return mix(ACTIVE_IN, IDENTITY, w.progress.get(now));
  }

  // Layers

  /** "points": the outline morphs corner to corner into `target` (the caret, a bubble opening or collapsing). */
  toPoints(target, bubble, alpha, motion) {
    const now = performance.now();
    if (this.mode === "lines") {
      // Starts from the outline as drawn.
      this.first.set(this.drawn.first, null);
      this.second.set(this.drawn.second, null);
      this.lineValues.clear();
      this.merged = null;
      this.fade = null;
      this.mode = "points";
    }
    const springT = motion ? motionSpring(motion) : null;
    this.first.set(shapePoints(target.first), springT, now);
    this.second.set(shapePoints(target.second), springT, now);
    this.style(outlineBounds(target), bubble, alpha, motion, now);
  }

  /** "lines": each line springs to its rect; the outline is built from them every frame (`linesOutlines`). A new
   *  line grows out of its top-left corner (the corner of the line above it), the first one out of the caret. */
  toLines(lines, motion) {
    const now = performance.now();
    const opening = this.mode === "points";
    if (opening) {
      this.mode = "lines";
      this.lineValues.clear();
      this.merged = null;
      this.fade = null;
    }
    const springT = motionSpring(motion);
    const seen = new Set();
    lines.forEach(({ index, r }, k) => {
      seen.add(index);
      let value = this.lineValues.get(index);
      if (!value) {
        const c = this.caretShape().first.top;
        value = new Value(opening && k === 0 ? [c.x, c.y, c.w, c.h] : [r.x, r.y, 0, 0]);
        this.lineValues.set(index, value);
      }
      value.dying = false;
      value.set([r.x, r.y, r.w, r.h], springT, now);
    });
    // A line left without words shrinks back into its corner.
    for (const [index, value] of this.lineValues) {
      if (seen.has(index) || value.dying) continue;
      value.dying = true;
      value.set([value.model[0], value.model[1], 0, 0], springT, now);
    }
    const bounds = lines.length ? union(...lines.map((l) => l.r)) : this.caretShape().first.top;
    this.style(bounds, true, 1, motion, now);
  }

  /** The glow, body and rim for the caret or the bubble. */
  style(b, bubble, alpha, motion, now) {
    // The caret is the rim at half its width (a solid bar); the bubble keeps a hairline.
    const rim = bubble ? 1.5 : METRICS.caretWidth / 2 + 0.25;
    const springT = motion ? motionSpring(motion) : null;
    const fadeT = motion ? motionFade(motion) : null;
    this.rimWidth.set(2 * rim, springT, now);
    this.center.set([b.x + b.w / 2, b.y + b.h / 2], springT, now);
    this.shadowRadius.set(bubble ? 14 : 6, springT, now);
    this.glowOpacity.set(alpha * (bubble ? GLOW_STRENGTH * 0.8 : GLOW_STRENGTH), fadeT, now);
    this.fillOpacity.set(bubble ? alpha : 0, fadeT, now);
    this.rimOpacity.set(alpha, fadeT, now);
  }

  /** The outlines to draw now, each with its rim's opacity: one, or while two pieces melt into one staircase (or
   *  come apart) both, the rim cross-fading where they meet. */
  outlines(now) {
    if (this.mode === "points") return [{ first: this.first.get(now), second: this.second.get(now), alpha: 1 }];
    const rects = [];
    for (const [index, value] of [...this.lineValues].sort((a, b) => a[0] - b[0])) {
      const [x, y, w, h] = value.get(now);
      if (value.dying && !value.animating) { this.lineValues.delete(index); continue; }
      if (w > 0.25 && h > 0.25) rects.push(rect(x, y, w, h));
    }
    if (!rects.length) {
      const caret = this.caretShape();
      return [{ first: shapePoints(caret.first), second: shapePoints(caret.second), alpha: 1 }];
    }
    const [radius, lineRadius] = this.radii;
    const natural = outlineFromLines(rects, radius, lineRadius);
    const merged = rects.length > 1 && natural.merged;
    if (this.merged !== null && merged !== this.merged) {
      // Picks up a fade still running the other way from where it is.
      const from = this.fade ? 1 - this.fade.value.get(now) : 0;
      this.fade = { to: merged, value: new Value(from) };
      this.fade.value.set(1, motionFade("grow"), now);
    }
    this.merged = merged;
    const points = (o, alpha) => ({ first: shapePoints(o.first), second: shapePoints(o.second), alpha });
    if (this.fade && this.fade.value.animating) {
      const w = this.fade.value.get(now);
      return [points(outlineFromLines(rects, radius, lineRadius, !this.fade.to), 1 - w), points(natural, w)];
    }
    this.fade = null;
    return [points(natural, 1)];
  }

  // Rendering

  run() {
    if (this.running) return;
    this.running = true;
    const frame = (now) => {
      this.draw(now);
      if (this.running) requestAnimationFrame(frame);
      else this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    };
    requestAnimationFrame(frame);
  }

  conic(ctx, now) {
    const [cx, cy] = this.center.get(now);
    const angle = (((now - this.ambientStart) / 5000) % 1) * Math.PI * 2 - Math.PI / 2;
    if (!ctx.createConicGradient) return GLOW[1];
    const g = ctx.createConicGradient(angle, cx, cy);
    GLOW.forEach((c, i) => g.addColorStop(i / (GLOW.length - 1), c));
    return g;
  }

  draw(now) {
    const { ctx, glow, rim, dpr } = this;
    const W = this.canvas.width, H = this.canvas.height;
    const toStage = [dpr, 0, 0, dpr, MARGIN * dpr, MARGIN * dpr];
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const outlines = this.outlines(now);
    const main = outlines.reduce((a, b) => (b.alpha > a.alpha ? b : a));
    this.drawn = { first: main.first, second: main.second };
    // Everything filled once (nonzero: the pieces may overlap).
    const d = outlines.map((o) => pathString(o.first) + pathString(o.second)).join("");
    const shape = new Path2D(d);
    const area = [-MARGIN, -MARGIN, this.column + 2 * MARGIN, H / dpr];

    // Halo: the shape plus its blurred shadow, masking the rotating color field; the field breathes.
    const g = glow.getContext("2d");
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalCompositeOperation = "source-over";
    g.clearRect(0, 0, W, H);
    g.setTransform(...toStage);
    g.save();
    g.shadowColor = "#000";
    g.shadowBlur = 2 * this.shadowRadius.get(now) * dpr;
    g.fillStyle = "#000";
    g.fill(shape);
    g.restore();
    g.globalCompositeOperation = "source-in";
    g.fillStyle = this.conic(g, now);
    g.fillRect(...area);
    const cycle = ((now - this.ambientStart) / 1200) % 2;
    const breathe = 1 - 0.4 * easeInOut.curve(cycle < 1 ? cycle : 2 - cycle);
    ctx.globalAlpha = this.glowOpacity.get(now) * breathe;
    ctx.drawImage(glow, 0, 0);

    // Body: translucent sky blue with a hairline.
    ctx.setTransform(...toStage);
    ctx.globalAlpha = this.fillOpacity.get(now);
    ctx.fillStyle = TINT;
    ctx.fill(shape);
    ctx.strokeStyle = TINT_STROKE;
    ctx.lineWidth = 0.5;
    ctx.stroke(shape);

    // Rim: each piece's outline stroked at twice the rim's width, clipped to the shape (its inner half shows).
    const r = rim.getContext("2d");
    r.setTransform(1, 0, 0, 1, 0, 0);
    r.globalCompositeOperation = "source-over";
    r.globalAlpha = 1;
    r.clearRect(0, 0, W, H);
    r.setTransform(...toStage);
    r.save();
    r.clip(shape);
    r.lineWidth = this.rimWidth.get(now);
    r.strokeStyle = "#000";
    for (const o of outlines) {
      r.globalAlpha = o.alpha;
      r.stroke(new Path2D(pathString(o.first) + pathString(o.second)));
    }
    r.restore();
    r.globalCompositeOperation = "source-in";
    r.fillStyle = this.conic(r, now);
    r.fillRect(...area);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = this.rimOpacity.get(now);
    ctx.drawImage(rim, 0, 0);
    ctx.globalAlpha = 1;

    // Words: clipped to the shape, so they open and close with the bubble.
    this.layer.style.clipPath = `path('${d}')`;
    this.onFrame?.(now);
    const render = (w) => {
      const e = this.effect(w, now);
      const [px, py] = w.pos.get(now);
      w.el.style.transform = `translate(${px + e.x}px, ${py + e.y}px) scale(${e.s})`;
      w.el.style.opacity = Math.min(1, Math.max(0, e.o));
      w.el.style.filter = e.b > 0.01 ? `blur(${e.b}px)` : "";
    };
    this.words.forEach(render);
    if (this.leaving) {
      this.leaving = this.leaving.filter((w) => {
        if (!w.exiting.progress.animating) { w.el.remove(); return false; }
        render(w);
        return true;
      });
    }
  }
}

// MARK: - The page (DemoStage)

/** The page's own text, one centered paragraph: words wrap at the column (a no-break space keeps two together), a
 *  phrase with less than NEW_LINE_BELOW of room left on its line starts a new one, and each line is centered, so the
 *  words already in a line move over as new ones join it. */
class Page {
  constructor(layer, width) {
    this.layer = layer;
    this.width = width;
    this.tokens = [];
    /** The next phrase starts a new line. */
    this.breakNext = false;
    layer.replaceChildren();
  }

  get empty() { return this.tokens.length === 0; }

  newLine() { this.breakNext = true; }

  /** The text in the page plus `live` words (not in it yet) as one paragraph: every word's position, the live words'
   *  lines, the insertion point after the page's text and the room left on its line. */
  layout(live = []) {
    const items = [
      ...this.tokens.map((t) => ({ w: t.w, br: t.br })),
      ...live.map((text, i) => ({ w: widthOf(text), br: i === 0 && this.breakNext })),
    ];
    const at = [], ends = [];
    let x = 0, line = 0;
    for (const item of items) {
      if (at.length && (item.br || (x > 0 && x + item.w > this.width))) { line++; x = 0; }
      at.push([x, line]);
      ends[line] = x + item.w;
      x += item.w + SPACE;
    }
    const shift = (l) => (this.width - (ends[l] ?? 0)) / 2;
    const positions = at.map(([x, l]) => [x + shift(l), l * PITCH]);
    const n = this.tokens.length;
    const lines = [];
    for (let i = n; i < items.length; i++) {
      const l = at[i][1], [x0, y] = positions[i];
      const last = lines[lines.length - 1];
      if (last && last.line === l) last.maxX = x0 + items[i].w;
      else lines.push({ line: l, minX: x0, maxX: x0 + items[i].w, y });
    }
    let caret, room;
    if (!n) {
      caret = rect(this.width / 2, 0, 0, LINE_HEIGHT);
      room = this.width;
    } else {
      const lastLine = at[n - 1][1];
      const end = positions[n - 1][0] + items[n - 1].w;
      caret = this.breakNext
        ? rect(this.width / 2, (lastLine + 1) * PITCH, 0, LINE_HEIGHT)
        : rect(end + SPACE, lastLine * PITCH, 0, LINE_HEIGHT);
      room = this.width - (ends[lastLine] + SPACE);
    }
    // Where the first live word starts as the page's last word stands now (it may still be moving).
    let after = null;
    if (n && live.length && at[n][1] === at[n - 1][1]) {
      const last = this.tokens[n - 1];
      after = [last.pos.get(performance.now())[0] + last.w + SPACE, positions[n][1]];
    }
    return { committed: positions.slice(0, n), live: { positions: positions.slice(n), lines, after }, caret, room };
  }

  /** The page's words go to `positions` (springing there, `animated`). */
  place(positions, animated) {
    const now = performance.now();
    this.tokens.forEach((t, i) => {
      const p = positions[i];
      if (t.pos.model[0] !== p[0] || t.pos.model[1] !== p[1]) t.pos.set(p, animated ? TEXT_SPRING : null, now);
    });
  }

  /** The words go into the page at `positions` (where the bubble showed them); `moving`: their positions as the
   *  bubble had them, in flight, so they carry on without a jump. */
  append(texts, positions, moving = []) {
    texts.forEach((text, i) => {
      const el = document.createElement("span");
      el.className = "page-word";
      el.textContent = text;
      this.layer.append(el);
      this.tokens.push({ text, w: widthOf(text), br: i === 0 && this.breakNext, el, pos: moving[i] ?? new Value(positions[i]) });
    });
    this.breakNext = false;
    this.render(performance.now());
  }

  render(now) {
    for (const t of this.tokens) {
      const [x, y] = t.pos.get(now);
      t.el.style.transform = `translate(${x}px, ${y}px)`;
    }
  }

  /** Lines the whole script takes, for the stage's height. */
  static lines(width) {
    const page = new Page(document.createElement("div"), width);
    for (const sentence of SCRIPT) {
      if (!page.empty && page.layout().room < NEW_LINE_BELOW) page.newLine();
      page.append(sentence, page.layout(sentence).live.positions);
    }
    const last = page.tokens.at(-1);
    return last ? last.pos.model[1] / PITCH + 1 : 1;
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
/** A pause of the script, at the landing's tempo. */
const beat = (ms) => sleep(ms * TEMPO);

/** DemoScript.play: partial hypotheses growing word by word (with one revision), then each sentence committed. */
async function play(emit) {
  for (const [number, words] of SCRIPT.entries()) {
    const revised = number === 0 ? words.findIndex((w) => w.startsWith(REVISION) && w !== REVISION) : -1;
    const shown = [];
    for (const [i, word] of words.entries()) {
      if (i === revised) {
        await emit([...shown, REVISION].join(" "), false);
        await beat(PACE[i % PACE.length]);
      }
      shown.push(word);
      await emit(shown.join(" "), false);
      await beat(PACE[(i + 3) % PACE.length]);
    }
    await beat(380);
    await emit(shown.join(" "), true);
    await beat(650);
  }
}

/** Plays `script` (sentences) into `stage`; `revision` is the misheard first guess for a word of sentence 1.
 *  Resolves once the greeting is in the page and the caret is gone. */
export async function start(stage, script, revision) {
  SCRIPT = script.map(words);
  REVISION = revision;
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const pageLayer = stage.querySelector(".page-text");
  let width = 0, page;

  function size() {
    width = Math.min(400 * REM, stage.parentElement.clientWidth); // .column in site.css
    stage.style.width = `${width}px`;
    stage.style.height = `${Page.lines(width) * PITCH - DOC_LINE_SPACING}px`;
  }
  /** The finished text, laid out at once (Reduce Motion, or the window resized after the greeting). */
  function settle() {
    page = new Page(pageLayer, width);
    for (const sentence of SCRIPT) {
      if (!page.empty && page.layout().room < NEW_LINE_BELOW) page.newLine();
      const layout = page.layout(sentence);
      page.place(layout.committed, false); // their line re-centers around the words joining it
      page.append(sentence, layout.live.positions);
    }
  }

  size();
  let done = reduceMotion;
  addEventListener("resize", () => {
    if (!done) return;
    size();
    settle();
  });
  if (reduceMotion) { settle(); return; }

  page = new Page(pageLayer, width);
  const overlay = new Overlay(stage, width);
  overlay.onFrame = (now) => page.render(now);
  await beat(700);
  overlay.show(page.layout().caret);
  await beat(500);
  let phraseStart = true;
  await play(async (text, final) => {
    if (phraseStart && !final && !page.empty && page.layout().room < NEW_LINE_BELOW) {
      page.newLine();
      overlay.moveCaret(page.layout().caret);
    }
    phraseStart = final;
    const live = words(text);
    const layout = page.layout(live);
    // The line re-centers around the words joining it.
    page.place(layout.committed, true);
    if (!final) {
      // The last word is still the recognizer's guess (dimmed), as in a live partial.
      overlay.setText(text, 1, layout.live);
      return;
    }
    overlay.setText(text, 0, layout.live);
    await beat(140);
    // The text lands in the page where the bubble showed it, and the bubble collapses to the caret at its end.
    page.append(live, layout.live.positions, overlay.positionValues());
    overlay.commit(page.layout().caret);
  });
  await overlay.hide();
  done = true;
}
