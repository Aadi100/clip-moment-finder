# clip-moment-finder

Find the best moments in a long video for short clips (Shorts, Reels, TikTok).

- An AI (any provider) reads the timestamped transcript and proposes moments.
- Code checks every answer: inside the video, right length, no overlaps, best first, start and end moved to a clean sentence or pause.
- No AI, or the AI fails? A rule-based ranking is used (talking speed, excited and laughing words, question hooks, loud sound).
- Standard library only. `numpy` is optional (faster loudness reading).

## Install

    pip install git+https://github.com/Aadi100/clip-moment-finder

## Quick start

    from clip_moment_finder import MomentFinder, peaks_from_audio

    segments = [{"start": 0.0, "end": 4.7, "text": "Welcome back."},
                {"start": 5.0, "end": 9.7, "text": "Wow, no way! Did you see that?"}]  # your transcript
    finder = MomentFinder(llm)                    # llm = any callable, see below
    moments = finder.find(segments, duration=300, count=5, min_seconds=20, max_seconds=60)
    for m in moments:
        print(m.start, m.end, m.score, m.hook, m.reason, m.used_ai)

`peaks` is optional. Make a WAV (`ffmpeg -i video.mp4 -vn -ac 1 -ar 16000 audio.wav`), then
`finder.find(..., peaks=peaks_from_audio("audio.wav"))`. Loud seconds raise the score in the fallback and are shown to the AI.

Each moment has `start, end, score (0-100), reason, hook (first sentence), used_ai`. `finder.used_ai` and `finder.last_error`
tell you what happened. `MomentFinder(None)` (or `finder.fallback(...)`) never calls an AI.

## Plug in any AI

`llm(prompt, *, system=None, images=None, json=False, max_tokens=None, temperature=None) -> str`

With llm-router:

    from llm_router import Router, gemini, deepseek, anthropic
    llm = Router([gemini(), deepseek(), anthropic()])

With a plain function around any SDK:

    llm = lambda prompt, **kw: my_sdk.chat(prompt, system=kw.get("system"))   # must return the answer text

Keys are read from environment variables by your SDK. This package never stores or prints one.

## Notes

- Long transcripts are split into 20-minute windows with 60 seconds overlap (at most 5 windows, spread over the video).
- A moment the AI marks `safe: false` is dropped.
- If the AI gives fewer good moments than `count`, the rule-based ranking fills the rest (those have `used_ai=False`).

## Tests

    python -m pytest -q

Uses a fake `llm`; no network, no paid calls.

## Claude Code / other tools

`skills/clip-moment-finder/SKILL.md` is the checklist for good short clips (plain text, paste it into any tool's rules).
`agents/clip-scout.md` is an agent that runs transcribe, find, check, refine.
