---
name: clip-moment-finder
description: Use when you must pick the best moments from a long video (stream, podcast, game, interview) to cut into short clips, or check whether a chosen clip is good. Works with the clip_moment_finder library or by hand.
---

# Choosing short-clip moments

## Steps
1. Get a transcript with times: `[{"start","end","text"}]` in seconds. Optional: a WAV of the sound for loudness peaks.
2. Ask for moments: `MomentFinder(llm).find(segments, duration, count=5, min_seconds=20, max_seconds=60, peaks=...)`.
   By hand: read the transcript and list candidates with start, end, a score and a reason.
3. Check each moment with the checklist below. Reject or fix the ones that fail.
4. Return a ranked list: start, end, score, hook, reason.

## Checklist for a good short clip
- [ ] Hook in the first 3 seconds: a question, a bold claim, a shout, or a surprise. No "hi guys", no intro.
- [ ] One idea only. A stranger understands it without the rest of the video.
- [ ] Setup, then payoff. The clip ends 1 to 3 seconds after the payoff or reaction, not right at the peak.
- [ ] Clean start: begins at the start of a sentence, never mid-word or mid-sentence.
- [ ] Clean end: ends at the end of a sentence or in a pause.
- [ ] Something happens: funny, surprising, emotional, a conflict, a clutch play, a quotable line.
- [ ] Not a menu, waiting, ad, long explanation or dead air.
- [ ] Safe: nothing sexual, hateful or graphically violent.
- [ ] Length fits the platform.

## Length targets
- YouTube Shorts: 20 to 45 s (max 60 s; 15 to 35 s keeps people to the end).
- TikTok: 15 to 40 s.
- Instagram Reels: 15 to 30 s.
- Highlights for a longer format: 60 to 90 s.

## Rules
- Times must come from the transcript. Never invent a time.
- Clips must not overlap each other and must stay inside the video.
- Best first. Give a short reason for every pick.
- If the AI fails, use the rule-based ranking (talk speed, excited words, laughter, question hooks, loud sound) and say so.
