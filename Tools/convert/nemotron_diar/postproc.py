"""Post-processing variants on saved 10 ms probabilities (no model run) + speech-coverage diagnostics.

    .venv/bin/python postproc.py <run dir with <id>.npy|.f32 + <id>.json> --set ytru --bridge 0.5 \
        [--onset 0.5] [--offset <onset>] [--pad-onset 0] [--pad-offset 0] [--min-on 0] [--exclusive] [--live]
Writes <run>_b<bridge>[_o<onset>][_f<offset>][_po<pad onset>][_pf<pad offset>][_m<min on>][_x|_live]/<id>.{rttm,json}
for der.py / score.sh. --live replays the app's live labeller (SpeakerTurnSmoother) instead of offline turns;
there --pad-offset fills unlabelled frames after a label (causal: `live_turns(fill=)`).

NeMo-style binarization per speaker slot (`frames`), in this order: hysteresis (a segment starts above `onset` and lasts
while the probability stays above `offset`), padding (`pad_on` before, `pad_off` after), short-speech removal
(`min_on`), short-gap filling (`bridge` = NeMo's min_duration_off). `--exclusive` (post-call app mode,
NemotronDiarizer.exclusiveTurns): every frame goes to its most probable active slot, then same-speaker gaps < bridge are
bridged when no other speaker spoke in between.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import manifest, write_rttm

FRAME = 0.01


@dataclass(frozen=True)
class Post:
    onset: float = 0.5
    offset: float | None = None   # None = onset (no hysteresis)
    pad_on: float = 0.0
    pad_off: float = 0.0
    min_on: float = 0.0
    bridge: float = 0.0

    @property
    def off(self) -> float:
        return self.onset if self.offset is None else self.offset


def runs(mask):
    """[(begin, end)) frame runs of a 1-D bool mask."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def frames(probs, post: Post):
    """[T, S] bool activity per slot after hysteresis, padding and short-speech removal (no gap filling)."""
    t_n, s_n = probs.shape
    out = np.zeros((t_n, s_n), dtype=bool)
    pon, poff, mon = (int(round(x / FRAME)) for x in (post.pad_on, post.pad_off, post.min_on))
    for s in range(s_n):
        p = probs[:, s]
        hi = p > post.onset
        for b, e in runs(p > post.off):
            on = np.flatnonzero(hi[b:e])
            if on.size:
                out[max(0, b + on[0] - pon):min(t_n, e + poff), s] = True
        if mon:
            for b, e in runs(out[:, s]):
                if e - b < mon:
                    out[b:e, s] = False
    return out


def turns(probs, onset=0.5, bridge=0.0, pad=0.0, frame=FRAME, post: Post | None = None):
    """Overlapping turns [(start, end, slot)]; `pad` (legacy) pads both sides."""
    post = post or Post(onset=onset, pad_on=pad, pad_off=pad, bridge=bridge)
    act = frames(probs, post)
    gap = int(round(post.bridge / frame))
    out = []
    for s in range(act.shape[1]):
        merged = []
        for b, e in runs(act[:, s]):
            if merged and b - merged[-1][1] < gap:
                merged[-1][1] = e
            else:
                merged.append([b, e])
        out += [(b * frame, e * frame, s) for b, e in merged]
    return sorted(out)


def exclusive_turns(probs, post: Post, frame=FRAME):
    """Non-overlapping turns: each frame → its most probable active slot (NemotronDiarizer.exclusiveTurns)."""
    act = frames(probs, post)
    masked = np.where(act, probs, -np.inf)
    best = np.where(act.any(1), masked.argmax(1), -1)
    gap = int(round(post.bridge / frame))
    out = []
    d = np.flatnonzero(np.diff(np.concatenate([[-2], best, [-2]])))
    for b, e in zip(d[:-1], d[1:]):
        s = best[b]
        if s < 0:
            continue
        if out and out[-1][2] == s and b - out[-1][1] < gap:
            out[-1][1] = e
        else:
            out.append([b, e, s])
    return [(b * frame, e * frame, int(s)) for b, e, s in out]


class Smoother:
    """Port of SpeakerTurnSmoother (LiveSpeakerLabeller.swift) + optional causal hysteresis / hold
    (`offset`: a slot that was active in the previous frame stays active above it; `hold`: a slot stays active this
    many seconds after its probability drops — both use past frames only, so no extra label latency)."""

    def __init__(self, step=FRAME, threshold=0.5, min_turn=0.5, tolerance=0.2, max_pending=1.5, margin=0.1,
                 offset=None, hold=0.0):
        self.step, self.threshold, self.min_turn, self.tolerance = step, threshold, min_turn, tolerance
        self.max_pending, self.margin = max_pending, margin
        self.offset = threshold if offset is None else offset
        self.hold = int(round(hold / step))
        self.current = self.candidate = None
        self.cand_speech = self.against = 0.0
        self.pending = []
        self.frames = 0
        self.prev_active = None
        self.since = None

    def activity(self, p):
        """Effective scores: probability where the slot counts as active, else 0."""
        hi = p > self.threshold
        if self.prev_active is not None:
            hi |= self.prev_active & (p > self.offset)
        if self.since is None:
            self.since = np.full(p.shape, 10 ** 9)
        self.since = np.where(hi, 0, self.since + 1)
        self.prev_active = hi
        active = self.since <= self.hold
        return active

    def dominant(self, p):
        if self.offset == self.threshold and not self.hold:
            best = int(np.argmax(p))
            if p[best] <= self.threshold:
                return None
            c = self.current
            if c is not None and c != best and p[c] > self.threshold and p[best] - p[c] < self.margin:
                return c
            return best
        active = self.activity(p)
        if not active.any():
            return None
        q = np.where(active, p, -np.inf)
        best = int(np.argmax(q))
        c = self.current
        if c is not None and c != best and active[c] and p[best] - p[c] < self.margin:
            return c
        return best

    def push(self, p, out):
        index = self.frames
        self.frames += 1
        d = self.dominant(p)
        if self.candidate is None:
            if d is not None and d != self.current:
                if self.min_turn <= 0:
                    self.current = d
                    self.label(index, d, out)
                else:
                    self.candidate, self.cand_speech, self.against, self.pending = d, self.step, 0.0, [(index, d)]
            else:
                self.label(index, None if d is None else self.current, out)
            return
        self.pending.append((index, d))
        if d == self.candidate:
            self.cand_speech += self.step
        elif d is not None:
            self.against += self.step
        if self.cand_speech >= self.min_turn - 1e-9:
            self.switch(out)
        elif self.against >= self.tolerance - 1e-9 or len(self.pending) * self.step > self.max_pending:
            if self.cand_speech > self.against and len(self.pending) * self.step > self.max_pending:
                self.switch(out)
            else:
                self.cancel(out)

    def finish(self, out):
        if self.candidate is not None:
            if self.cand_speech > self.against:
                self.switch(out)
            else:
                self.cancel(out)

    def decided_until(self):
        return (self.pending[0][0] if self.pending else self.frames) * self.step

    def switch(self, out):
        self.current = self.candidate
        for i, d in self.pending:
            self.label(i, None if d is None else self.current, out)
        self.reset()

    def cancel(self, out):
        for i, d in self.pending:
            self.label(i, None if d is None else self.current, out)
        self.reset()

    def reset(self):
        self.pending, self.candidate, self.cand_speech, self.against = [], None, 0.0, 0.0

    def label(self, i, s, out):
        if s is not None:
            out.append((i, s))


def live_turns(probs, chunk_frames=48, fill=0.0, **kw):
    """Live labels as the app shows them + per-frame extra label latency: how much later (seconds) than the model
    step that delivered the frame its label was confirmed (0 = same step). Frames arrive per model step,
    `chunk_frames` = chunk length × 8 (48 for very_low)."""
    sm = Smoother(**kw)
    labelled, lat = [], []
    for c0 in range(0, len(probs), chunk_frames):
        out = []
        for p in probs[c0:c0 + chunk_frames]:
            sm.push(p, out)
        if c0 + chunk_frames >= len(probs):
            sm.finish(out)
        lat += [(c0 - i // chunk_frames * chunk_frames) * FRAME for i, _ in out]
        labelled += out
    if fill:  # unlabelled frames up to `fill` s after a labelled one take its speaker (no effect on the smoother)
        n = int(round(fill / FRAME))
        full, last = [], None
        for i, s in labelled:
            if last is not None and i - last[0] > 1:
                full += [(k, last[1]) for k in range(last[0] + 1, min(i, last[0] + 1 + n))]
            full.append((i, s))
            last = (i, s)
        if last is not None:
            full += [(k, last[1]) for k in range(last[0] + 1, min(len(probs), last[0] + 1 + n))]
        labelled = full
    segs = []
    for i, s in labelled:
        if segs and segs[-1][2] == s and segs[-1][1] == i:
            segs[-1][1] = i + 1
        else:
            segs.append([i, i + 1, s])
    return [(b * FRAME, e * FRAME, s) for b, e, s in sorted(segs)], np.array(lat)


def load_probs(run: Path, uid: str):
    f = run / f"{uid}.npy"
    if f.exists():
        return np.load(f)
    if (run / f"{uid}.f32").exists():  # Swift run (soroka-bench --dump-probs)
        return np.fromfile(run / f"{uid}.f32", dtype="<f4").reshape(-1, 8)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--set", required=True)
    ap.add_argument("--bridge", type=float, default=0.5)
    ap.add_argument("--onset", type=float, default=0.5)
    ap.add_argument("--offset", type=float)
    ap.add_argument("--pad", type=float, default=0.0, help="legacy: pad both sides")
    ap.add_argument("--pad-onset", type=float)
    ap.add_argument("--pad-offset", type=float)
    ap.add_argument("--min-on", type=float, default=0.0)
    ap.add_argument("--exclusive", action="store_true")
    ap.add_argument("--live", action="store_true", help="SpeakerTurnSmoother replay (offset/pad-offset = hold)")
    args = ap.parse_args()
    pon = args.pad if args.pad_onset is None else args.pad_onset
    poff = args.pad if args.pad_offset is None else args.pad_offset
    post = Post(args.onset, args.offset, pon, poff, args.min_on, args.bridge)
    run = Path(args.run)
    tag = (("_live" if args.live else f"_b{args.bridge:g}") + (f"_o{args.onset:g}" if args.onset != 0.5 else "")
           + (f"_f{args.offset:g}" if args.offset is not None else "") + (f"_p{args.pad:g}" if args.pad else "")
           + (f"_po{args.pad_onset:g}" if args.pad_onset else "") + (f"_pf{args.pad_offset:g}" if args.pad_offset else "")
           + (f"_m{args.min_on:g}" if args.min_on else "") + ("_x" if args.exclusive else ""))
    dst = run.with_name(run.name + tag)
    dst.mkdir(parents=True, exist_ok=True)
    for it in manifest(args.set):
        p = load_probs(run, it["id"])
        if p is None:
            continue
        info = (run / f"{it['id']}.json").read_text()
        if args.live:
            import json
            t, lat = live_turns(p, threshold=args.onset, offset=args.offset, fill=poff)
            j = json.loads(info)
            model = j["latency_p50_s"]  # chunk + right context + step (diarize --dump-probs run)
            j["latency_p50_s"], j["latency_p95_s"] = model + float(np.median(lat)), model + float(np.percentile(lat, 95))
            info = json.dumps(j)
        elif args.exclusive:
            t = exclusive_turns(p, post)
        else:
            t = turns(p, post=post)
        write_rttm(dst / f"{it['id']}.rttm", it["id"], t)
        (dst / f"{it['id']}.json").write_text(info)
        ref = [l.split() for l in it["rttm_path"].read_text().splitlines() if l.startswith("SPEAKER")]
        ref_s = sum(float(x[4]) for x in ref)
        print(f"{it['id']}: ref speech {ref_s:.0f} s, hyp speech {sum(b - a for a, b, _ in t):.0f} s "
              f"(raw >0.5: {(p > 0.5).sum() * 0.01:.0f} s)")
    print(dst)


if __name__ == "__main__":
    main()
