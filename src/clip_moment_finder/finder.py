"""Find the best moments of a long video for short clips.

The AI (any `llm` callable) reads a timestamped transcript and proposes moments. Code then checks every answer:
inside the video, right length, no overlaps, clean start and end, best first. If the AI is missing or fails,
a rule-based ranking is used instead.

llm shape: llm(prompt, *, system=None, images=None, json=False, max_tokens=None, temperature=None) -> str
"""
import bisect
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

NL = chr(10)
GAP = 0.7            # a pause this long between two segments is a clean place to cut
SNAP = 4.0           # the most a start or end is moved to reach a clean place (seconds)
SENTENCE_END = (".", "!", "?", "...", "…", '."', '!"', '?"')

EXCITED = ("wow", "oh my god", "omg", "no way", "insane", "crazy", "unbelievable", "holy", "amazing",
           "incredible", "can't believe", "cannot believe", "let's go", "lets go", "what the", "are you kidding",
           "shut up", "oh no", "finally", "clutch", "so good", "best ever", "worst ever")
LAUGH = ("haha", "hahaha", "lol", "lmao", "laughs", "laughing", "[laughter]", "(laughter)", "\U0001F602")
HOOK_START = ("why", "how", "what", "who", "did you", "do you", "have you", "guess", "watch this", "look at",
              "you won't believe", "you wont believe", "nobody", "this is", "here's", "here is", "wait")

SYSTEM = ("You pick moments from a video transcript for short vertical clips. "
          "Reply with JSON only. Never invent times: copy them from the transcript brackets.")


@dataclass
class Moment:
    start: float
    end: float
    score: int          # 0-100
    reason: str
    hook: str           # first sentence spoken in the moment
    used_ai: bool

    def as_dict(self) -> Dict:
        return asdict(self)


def _mmss(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def parse_time(v) -> Optional[float]:
    """'12:34' / '1:02:03' / 754 / '754.5' -> seconds. None if it is not a time."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if v == v and v >= 0 else None
    nums = re.findall(r"\d+(?:\.\d+)?", str(v))
    if not nums or not re.fullmatch(r"\s*[\d:.\s]+\s*", str(v)):
        return None
    sec = 0.0
    for x in nums[-3:]:
        sec = sec * 60 + float(x)
    return sec


def parse_json_list(text: str) -> List[Dict]:
    """Get a list of dicts out of an AI answer (plain JSON, a ```json fence, or {"moments": [...]})."""
    if not isinstance(text, str):
        return []
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I).strip()
    data = None
    try:
        data = json.loads(t)
    except Exception:
        m = re.search(r"\[.*\]", t, flags=re.S)
        if m:
            try:
                data = json.loads(m.group(0))
            except Exception:
                data = None
    if isinstance(data, dict):
        for k in ("moments", "clips", "results", "items"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
        else:
            data = [data] if "start" in data else []
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


def _clean_segments(segments) -> List[Dict]:
    out = []
    for s in segments or []:
        try:
            a, b, text = float(s["start"]), float(s["end"]), str(s.get("text", "")).strip()
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if text and a >= 0 and b > a:
            out.append({"start": a, "end": b, "text": text})
    out.sort(key=lambda s: s["start"])
    return out


def _first_sentence(text: str) -> str:
    m = re.match(r"(.+?[.!?])(\s|$)", text.strip())
    s = (m.group(1) if m else text.strip())
    return s[:120]


class MomentFinder:
    """MomentFinder(llm).find(segments, duration, count=5, ...) -> [Moment, ...]

    llm may be None: then only the rule-based ranking is used.
    After a call: `used_ai` (True if any moment came from the AI) and `last_error` (why the AI was not used, or "").
    """

    def __init__(self, llm: Optional[Callable] = None, window_seconds: int = 1200, overlap_seconds: int = 60,
                 max_windows: int = 5, safe_only: bool = True, criteria: str = "", workers: int = 1, time_budget: float = 0,
                 top_up: bool = True):
        """criteria : your own words for what makes a good moment (replaces the built-in "Good / Bad" lines)
        workers  : how many windows are sent to the AI at the same time (long videos are faster with 3)
        time_budget : stop waiting for the AI after this many seconds and use what came back (0 = no limit)
        top_up   : fill missing moments with rule-based ones (False: the result only holds moments the AI picked)"""
        self.criteria = (criteria or "").strip()
        self.workers = max(1, int(workers))
        self.time_budget = float(time_budget or 0)
        self.top_up = top_up
        self.llm = llm
        self.window_seconds = window_seconds
        self.overlap_seconds = overlap_seconds
        self.max_windows = max_windows
        self.safe_only = safe_only
        self.used_ai = False
        self.last_error = ""

    # ------------------------------------------------------------------ public
    def find(self, transcript_segments, duration: float, count: int = 5, min_seconds: float = 20,
             max_seconds: float = 60, peaks: Optional[Sequence] = None, hints: Optional[Sequence] = None,
             min_score: int = 0) -> List[Moment]:
        """hints : [(second, "text")] notes shown to the AI, for example sound jumps your own code measured
        min_score : AI moments below this score (0-100) are dropped"""
        self.used_ai, self.last_error = False, ""
        segs = _clean_segments(transcript_segments)
        if not segs or count <= 0 or max_seconds <= 0 or min_seconds > max_seconds:
            return []
        duration = float(duration or 0)
        if duration <= 0 or duration < segs[-1]["end"]:
            duration = max(duration, segs[-1]["end"])
        if duration < min_seconds:
            return []
        peak_list = _clean_peaks(peaks)
        ctx = _Context(segs, duration, min_seconds, max_seconds)

        ai: List[Moment] = []
        if self.llm is not None:
            ai = [m for m in self._ai_moments(ctx, peak_list, _clean_hints(hints)) if m.score >= min_score]
        picked = ctx.choose(ai, count)
        if self.top_up and len(picked) < count:   # the AI gave too few good ones: top up with rule-based moments
            free = [c for c in _fallback_candidates(ctx, peak_list)
                    if all(min(c.end, k.end) - max(c.start, k.start) <= 0 for k in picked)]
            picked = picked + ctx.choose(free, count - len(picked))
        picked.sort(key=lambda m: -m.score)
        self.used_ai = any(m.used_ai for m in picked)
        return picked

    def fallback(self, transcript_segments, duration: float, count: int = 5, min_seconds: float = 20,
                 max_seconds: float = 60, peaks: Optional[Sequence] = None) -> List[Moment]:
        """Rule-based ranking only (no AI)."""
        saved, self.llm = self.llm, None
        try:
            return self.find(transcript_segments, duration, count, min_seconds, max_seconds, peaks)
        finally:
            self.llm = saved

    # ------------------------------------------------------------------ AI part
    def _windows(self, ctx: "_Context") -> List[Tuple[float, float]]:
        wins, t0 = [], 0.0
        while t0 < ctx.duration:
            wins.append((t0, t0 + self.window_seconds + self.overlap_seconds))
            t0 += self.window_seconds
        mw = max(1, self.max_windows)
        if len(wins) > mw:   # very long video: look at evenly spread windows only
            step = (len(wins) - 1) / (mw - 1) if mw > 1 else 0
            wins = [wins[round(i * step)] for i in range(mw)]
        return wins

    def _ai_moments(self, ctx: "_Context", peaks: List[Tuple[float, float]], hints: List[Tuple[float, str]]) -> List[Moment]:
        found: List[Moment] = []
        errors: List[str] = []
        wins = self._windows(ctx)

        def one(win) -> Tuple[List[Moment], str]:
            a, b = win
            lines = [f"[{_mmss(s['start'])}] {s['text']}" for s in ctx.segs if a <= s["start"] < b]
            if len(lines) < 3:
                return [], ""
            notes = [f"[{_mmss(t)}] loud moment" for t, st in peaks if a <= t < b and st >= 0.5][:25]
            notes += [f"[{_mmss(t)}] {d}" for t, d in hints if a <= t < b][:25]
            heard = ("These places were noticed by measuring the sound or the video (a shout, laughter, a jump); a moment with one is "
                     "often worth more:" + NL + NL.join(notes) + NL + NL) if notes else ""
            liking = self.criteria or ("Good: a hook in the first 3 seconds, one clear idea, a payoff, a funny, surprising or emotional beat. "
                                       "Bad: intros, waiting, menus, long explanations, ads.")
            prompt = (
                f"Below is a timestamped transcript ([mm:ss] text) of part of a video. Choose up to 5 moments of "
                f"{int(ctx.min_s)} to {int(ctx.max_s)} seconds with the best chance to work as a short clip. "
                + liking + " "
                "Start where the setup begins (a full sentence, never mid-sentence) and end 1 to 3 seconds after the payoff. "
                'Reply with JSON only: a list of {"start": "mm:ss copied from a bracket", "end": "mm:ss", '
                '"score": 0-100 integer, "hook": "max 8 words", "reason": "max 14 words", "safe": true/false}. '
                "safe=false if the moment is sexual, hateful or graphically violent." + NL + NL
                + heard + NL.join(lines)[:45000])
            try:
                text = self.llm(prompt, system=SYSTEM, json=True, temperature=0.2)
            except Exception as e:  # any provider error: skip this window
                return [], f"{type(e).__name__}: {str(e)[:80]}"
            items = parse_json_list(text)
            if not items:
                return [], "answer was not usable JSON"
            out = []
            for d in items:
                m = ctx.check(d, a, b, self.safe_only)
                if m:
                    out.append(m)
            return out, ""

        if self.workers <= 1 and not self.time_budget:
            results = [one(w) for w in wins]
        else:
            ex = ThreadPoolExecutor(max_workers=self.workers)
            futs = [ex.submit(one, w) for w in wins]
            results = []
            try:
                for f in as_completed(futs, timeout=self.time_budget or None):
                    results.append(f.result())
            except Exception:                      # the time budget ran out: use what came back so far
                errors.append("time budget reached")
            ex.shutdown(wait=False, cancel_futures=True)
        for got, err in results:
            found += got
            if err:
                errors.append(err)
        if not found:
            self.last_error = "; ".join(errors[:3]) or "AI returned no valid moments"
        return found


class _Context:
    """The transcript plus the clean places to cut, and the validation rules."""

    def __init__(self, segs: List[Dict], duration: float, min_s: float, max_s: float):
        self.segs, self.duration, self.min_s, self.max_s = segs, duration, float(min_s), float(max_s)
        self.starts: List[float] = []
        self.ends: List[float] = []
        for i, s in enumerate(segs):
            prev_ok = i == 0 or segs[i - 1]["text"].rstrip().endswith(SENTENCE_END) or s["start"] - segs[i - 1]["end"] >= GAP
            nxt_ok = i == len(segs) - 1 or s["text"].rstrip().endswith(SENTENCE_END) or segs[i + 1]["start"] - s["end"] >= GAP
            if prev_ok:
                self.starts.append(s["start"])
            if nxt_ok:
                self.ends.append(min(s["end"], duration))
        if not self.starts:
            self.starts = [s["start"] for s in segs]
        if not self.ends:
            self.ends = [min(s["end"], duration) for s in segs]
        self.seg_starts = [s["start"] for s in segs]

    # --- snapping
    def _nearest(self, points: List[float], t: float) -> float:
        i = bisect.bisect_left(points, t)
        cands = [p for p in points[max(0, i - 1): i + 1]]
        best = min(cands, key=lambda p: abs(p - t)) if cands else t
        return best if abs(best - t) <= SNAP else t

    def snap(self, start: float, end: float) -> Optional[Tuple[float, float]]:
        """Clean start/end inside the length limits, or None when that is not possible."""
        start = min(max(0.0, start), self.duration)
        start = self._nearest(self.starts, start)
        end = min(end, self.duration)
        end = self._nearest(self.ends, end)
        if end - start > self.max_s:   # too long: latest clean end that still fits, else a hard cut
            ok = [e for e in self.ends if start + self.min_s <= e <= start + self.max_s]
            end = ok[-1] if ok else start + self.max_s
        if end - start < self.min_s:   # too short: earliest clean end that is long enough, else stretch
            ok = [e for e in self.ends if start + self.min_s <= e <= start + self.max_s]
            end = ok[0] if ok else start + self.min_s
        end = min(end, self.duration)
        if end - start < self.min_s - 1e-6 or end <= start:
            # near the end of the video: move the start earlier instead
            start2 = max(0.0, end - self.min_s)
            if end - start2 >= self.min_s - 1e-6 and end - start2 <= self.max_s:
                start = start2
            else:
                return None
        return round(start, 2), round(end, 2)

    def text_in(self, a: float, b: float) -> str:
        return " ".join(s["text"] for s in self.segs if s["end"] > a and s["start"] < b)

    def hook_of(self, a: float, b: float) -> str:
        i = bisect.bisect_left(self.seg_starts, a - 0.5)
        txt = " ".join(s["text"] for s in self.segs[i:i + 6] if s["start"] < b)
        return _first_sentence(txt)

    # --- one AI item -> Moment (or None)
    def check(self, d: Dict, win_a: float, win_b: float, safe_only: bool) -> Optional[Moment]:
        st, en = parse_time(d.get("start")), parse_time(d.get("end"))
        if st is None or en is None or en <= st:
            return None
        if st < win_a - 1 or st >= self.duration or st >= win_b:   # invented or outside the part that was shown
            return None
        if safe_only and d.get("safe", True) is False:
            return None
        try:
            score = int(round(float(d.get("score", 50))))
        except (TypeError, ValueError):
            score = 50
        score = max(0, min(100, score))
        span = self.snap(st, en)
        if span is None:
            return None
        reason = str(d.get("reason", "") or "").strip()[:140] or "Picked by the AI"
        hook = " ".join(str(d.get("hook", "") or "").split())[:80] or self.hook_of(*span)
        return Moment(span[0], span[1], score, reason, hook, True)

    # --- choose: sorted by score, no overlaps, at most count
    def choose(self, moments: List[Moment], count: int) -> List[Moment]:
        keep: List[Moment] = []
        for m in sorted(moments, key=lambda m: (-m.score, not m.used_ai, m.start)):
            if all(min(m.end, k.end) - max(m.start, k.start) <= 0 for k in keep):
                keep.append(m)
            if len(keep) >= count:
                break
        return keep


# ------------------------------------------------------------------ no-AI ranking
def _clean_peaks(peaks) -> List[Tuple[float, float]]:
    out = []
    for p in peaks or []:
        try:
            if isinstance(p, dict):
                t, s = float(p.get("time", p.get("t", p.get("second")))), float(p.get("strength", 1.0))
            elif isinstance(p, (tuple, list)):
                t, s = float(p[0]), float(p[1]) if len(p) > 1 else 1.0
            else:
                t, s = float(p), 1.0
        except (TypeError, ValueError):
            continue
        if t >= 0:
            out.append((t, max(0.0, min(1.0, s))))
    return out


def _clean_hints(hints) -> List[Tuple[float, str]]:
    out = []
    for h in hints or []:
        try:
            t, d = float(h[0]), " ".join(str(h[1]).split())[:120]
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if t >= 0 and d:
            out.append((t, d))
    return out


def _count_any(text: str, words: Sequence[str]) -> int:
    low = text.lower()
    return sum(low.count(w) for w in words)


def score_window(ctx: _Context, a: float, b: float, peaks: List[Tuple[float, float]]) -> Tuple[int, str]:
    """Rule-based score 0-100 and a short reason for the span a..b."""
    text = ctx.text_in(a, b)
    words = len(text.split())
    length = max(1.0, b - a)
    pace = min(1.0, (words / length) / 3.5) * 35
    ex = text.count("!") + _count_any(text, EXCITED) + 2 * _count_any(text, LAUGH)
    excite = min(1.0, ex / 4) * 25
    first = ctx.text_in(a, a + 3).strip().lower()
    hook = 15 if ("?" in first or first.startswith(HOOK_START)) else 0
    loud = min(1.0, sum(s for t, s in peaks if a <= t <= b)) * 25 if peaks else 0
    total = pace + excite + hook + loud
    if not peaks:
        total = total / 75 * 100
    reasons = []
    if pace >= 20:
        reasons.append("fast talking")
    if excite >= 12:
        reasons.append("excited or laughing words")
    if hook:
        reasons.append("question or hook at the start")
    if loud >= 10:
        reasons.append("loud sound")
    return int(max(0, min(100, round(total)))), ", ".join(reasons) or "Rule-based pick (no AI)"


def _fallback_candidates(ctx: _Context, peaks: List[Tuple[float, float]]) -> List[Moment]:
    target = (ctx.min_s + ctx.max_s) / 2
    out: List[Moment] = []
    last_start = None
    for s in ctx.starts:
        if last_start is not None and s - last_start < 3:   # very close starts give nearly the same window
            continue
        ends = [e for e in ctx.ends if s + ctx.min_s <= e <= s + ctx.max_s]
        if not ends:
            continue
        e = min(ends, key=lambda x: abs(x - s - target))
        sc, why = score_window(ctx, s, e, peaks)
        out.append(Moment(round(s, 2), round(e, 2), sc, why, ctx.hook_of(s, e), False))
        last_start = s
    return out
