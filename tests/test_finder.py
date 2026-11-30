import json
import math
import struct
import wave

from clip_moment_finder import MomentFinder, peaks_from_audio


def make_segments(n=60, step=5.0):
    """A 300 second talk, one sentence every 5 seconds. Sentence 30-39 (150-200 s) is excited."""
    segs = []
    for i in range(n):
        if 30 <= i < 40:
            text = f"Wow, no way! Did you see that, number {i}!"
        else:
            text = f"This is a calm sentence number {i}."
        segs.append({"start": i * step, "end": i * step + step - 0.3, "text": text})
    return segs


DURATION = 300.0


def fake_llm(answer):
    calls = []

    def llm(prompt, *, system=None, images=None, json=False, max_tokens=None, temperature=None):
        calls.append(prompt)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else __import__("json").dumps(answer)

    llm.calls = calls
    return llm


def check_rules(moments, duration=DURATION, lo=20, hi=60, count=5):
    assert len(moments) <= count
    for m in moments:
        assert 0 <= m.start < m.end <= duration + 1e-6
        assert lo - 1e-6 <= m.end - m.start <= hi + 1e-6
    for i, a in enumerate(moments):
        for b in moments[i + 1:]:
            assert min(a.end, b.end) <= max(a.start, b.start)
    assert [m.score for m in moments] == sorted((m.score for m in moments), reverse=True)


def test_good_answer_is_used_and_snapped():
    llm = fake_llm([
        {"start": "02:31", "end": "03:05", "score": 90, "reason": "excited reaction", "safe": True},
        {"start": "00:10", "end": "00:40", "score": 60, "reason": "calm", "safe": True},
    ])
    f = MomentFinder(llm)
    out = f.find(make_segments(), DURATION, count=2)
    check_rules(out, count=2)
    assert f.used_ai and all(m.used_ai for m in out)
    best = out[0]
    assert best.score == 90 and best.reason == "excited reaction"
    assert abs(best.start - 150) < 1 and best.start in {s["start"] for s in make_segments()}  # clean sentence start
    assert best.hook.startswith("Wow")
    assert llm.calls


def test_overlapping_answers_keep_the_best():
    llm = fake_llm([
        {"start": "02:30", "end": "03:05", "score": 80, "reason": "a"},
        {"start": "02:40", "end": "03:15", "score": 95, "reason": "b"},
    ])
    out = MomentFinder(llm).find(make_segments(), DURATION, count=2)
    check_rules(out, count=2)
    ai = [m for m in out if m.used_ai]
    assert len(ai) == 1 and ai[0].reason == "b"


def test_out_of_range_and_bad_lengths():
    llm = fake_llm([
        {"start": "10:00", "end": "10:40", "score": 99, "reason": "after the end"},
        {"start": "03:00", "end": "02:00", "score": 99, "reason": "backwards"},
        {"start": "00:30", "end": "05:00", "score": 70, "reason": "far too long"},
        {"start": "04:00", "end": "04:03", "score": 70, "reason": "far too short"},
        {"start": "04:50", "end": "06:00", "score": 70, "reason": "runs past the end"},
        {"start": "02:00", "end": "02:40", "score": 50, "reason": "unsafe", "safe": False},
    ])
    out = MomentFinder(llm).find(make_segments(), DURATION, count=5)
    check_rules(out)
    reasons = [m.reason for m in out]
    assert "after the end" not in reasons and "backwards" not in reasons and "unsafe" not in reasons
    assert "far too long" in reasons and "far too short" in reasons


def test_garbage_answer_falls_back():
    for bad in ["I cannot do that.", "{not json", "[1, 2, 3]", "", '{"moments": "none"}']:
        f = MomentFinder(fake_llm(bad))
        out = f.find(make_segments(), DURATION, count=3)
        assert out and not f.used_ai and f.last_error
        assert all(not m.used_ai for m in out)
        check_rules(out, count=3)


def test_failing_llm_falls_back():
    f = MomentFinder(fake_llm(RuntimeError("quota")))
    out = f.find(make_segments(), DURATION, count=3)
    assert out and not f.used_ai and "quota" in f.last_error
    check_rules(out, count=3)


def test_fenced_json_and_dict_answer():
    answer = "```json\n" + json.dumps({"moments": [{"start": 150, "end": 185, "score": 88, "reason": "x"}]}) + "\n```"
    f = MomentFinder(fake_llm(answer))
    out = f.find(make_segments(), DURATION, count=1)
    assert f.used_ai and out[0].score == 88


def test_ai_gives_too_few_so_rules_fill_up():
    llm = fake_llm([{"start": 150, "end": 185, "score": 88, "reason": "x"}])
    out = MomentFinder(llm).find(make_segments(), DURATION, count=3)
    check_rules(out, count=3)
    assert len(out) == 3 and out[0].used_ai and any(not m.used_ai for m in out)


def test_no_llm_fallback_ranks_excited_part_first():
    out = MomentFinder(None).find(make_segments(), DURATION, count=3)
    check_rules(out, count=3)
    assert not any(m.used_ai for m in out)
    top = out[0]
    assert top.start < 200 and top.end > 150          # overlaps the excited stretch
    assert "excited" in top.reason


def test_fallback_uses_peaks():
    segs = make_segments()
    for s in segs:   # all calm: the loud sound decides
        s["text"] = "Just a calm sentence here."
    out = MomentFinder(None).find(segs, DURATION, count=1, peaks=[(60.0, 1.0), (62.0, 0.9)])
    assert out[0].start - 5 <= 60 <= out[0].end


def test_long_transcript_uses_windows():
    segs = make_segments(n=720)           # 3600 s
    llm = fake_llm([])
    f = MomentFinder(llm, window_seconds=1200, overlap_seconds=60)
    out = f.find(segs, 3600, count=3)
    assert len(llm.calls) == 3            # 3 windows
    assert out and not f.used_ai
    check_rules(out, duration=3600, count=3)


def test_window_start_is_checked():
    # an answer for 50:00 that the first window cannot have seen is ignored (the window covers 0-21 minutes)
    segs = make_segments(n=720)
    llm = fake_llm([{"start": "50:00", "end": "50:40", "score": 99, "reason": "invented"}])
    out = MomentFinder(llm, max_windows=1).find(segs, 3600, count=2)
    assert all(m.reason != "invented" for m in out)


def test_edge_inputs():
    f = MomentFinder(fake_llm([]))
    assert f.find([], 100) == []
    assert f.find(make_segments(), DURATION, count=0) == []
    assert f.find([{"start": "x"}, None], DURATION) == []
    assert f.find(make_segments(), 5) is not None   # a wrong, too small duration is repaired


def test_readme_quick_start():
    llm = fake_llm([{"start": "02:30", "end": "03:05", "score": 90, "reason": "big reaction"}])
    finder = MomentFinder(llm)
    for m in finder.find(make_segments(), DURATION, count=2):
        assert m.as_dict()["hook"]


def _write_wav(path, seconds=60, rate=8000, loud_at=(30,)):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for sec in range(seconds):
            amp = 20000 if sec in loud_at else 1500
            for i in range(rate):
                frames += struct.pack("<h", int(amp * math.sin(i * 0.3)))
        w.writeframes(bytes(frames))


def test_peaks_from_audio(tmp_path):
    p = tmp_path / "a.wav"
    _write_wav(p)
    pk = peaks_from_audio(str(p))
    assert pk and pk[0][0] == 30.0 and 0 < pk[0][1] <= 1


def test_peaks_from_audio_fails_soft(tmp_path):
    assert peaks_from_audio(str(tmp_path / "missing.wav")) == []
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    assert peaks_from_audio(str(bad)) == []


# ---- options added for apps with their own rules
def _long_segments(n=40):
    return [{"start": i * 5.0, "end": i * 5.0 + 4.5, "text": "That was amazing! Really, I did not expect it."} for i in range(n)]


def _ai_answer(*items):
    return json.dumps(list(items))


def test_criteria_hints_and_ai_hook_reach_the_prompt_and_result():
    seen = []

    def llm(prompt, **kw):
        seen.append(prompt)
        return _ai_answer({"start": "00:10", "end": "00:40", "score": 88, "hook": "He did WHAT", "reason": "big payoff", "safe": True})
    f = MomentFinder(llm, criteria="Only pick clutch plays.", top_up=False)
    out = f.find(_long_segments(), 200, count=2, min_seconds=15, max_seconds=58, hints=[(12, "sound jumps (laughter)")])
    assert "Only pick clutch plays." in seen[0] and "sound jumps (laughter)" in seen[0] and "Good: a hook" not in seen[0]
    assert len(out) == 1 and out[0].hook == "He did WHAT" and out[0].used_ai


def test_min_score_drops_weak_ai_moments_and_top_up_can_be_switched_off():
    llm = lambda p, **k: _ai_answer({"start": "00:10", "end": "00:40", "score": 40, "reason": "meh", "safe": True})
    assert MomentFinder(llm, top_up=False).find(_long_segments(), 200, count=2, min_score=60) == []
    assert len(MomentFinder(llm, top_up=True).find(_long_segments(), 200, count=2, min_score=60)) >= 1     # rule-based ones fill in


def test_failing_ai_gives_nothing_when_top_up_is_off():
    def llm(p, **k):
        raise RuntimeError("down")
    f = MomentFinder(llm, top_up=False)
    assert f.find(_long_segments(), 200, count=2) == [] and "RuntimeError" in f.last_error


def test_parallel_windows_and_time_budget():
    import time
    calls = []

    def llm(p, **k):
        calls.append(1)
        time.sleep(0.05)
        return _ai_answer({"start": "00:10", "end": "00:40", "score": 80, "reason": "ok", "safe": True})
    segs = [{"start": i * 5.0, "end": i * 5.0 + 4.5, "text": "Wow what a moment, really."} for i in range(500)]     # 2500 s: 3 windows
    out = MomentFinder(llm, workers=3, window_seconds=1000, top_up=False).find(segs, 2500, count=5)
    assert len(calls) == 3 and out
    slow = MomentFinder(lambda p, **k: time.sleep(2) or "[]", workers=2, time_budget=0.2, window_seconds=1000, top_up=False)
    t0 = time.time()
    assert slow.find(segs, 2500, count=3) == [] and time.time() - t0 < 1.5 and "time budget" in slow.last_error
