"""Loudness peaks from a WAV file. Standard library only (wave, array); numpy is used when installed.

To get a WAV from a video, run for example:  ffmpeg -i video.mp4 -vn -ac 1 -ar 16000 audio.wav
Everything fails soft: a missing file, another format or too little sound gives [] (no peaks).
"""
import array
import math
import wave
from typing import List, Tuple

try:  # optional, only makes it faster
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None


def _per_second_db(path: str) -> List[float]:
    """Loudness in dB of every second of a 16-bit WAV. [] if it cannot be read."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                return []
            rate, ch = w.getframerate(), w.getnchannels()
            if rate <= 0:
                return []
            out: List[float] = []
            while True:
                raw = w.readframes(rate)
                if not raw:
                    break
                nbytes = len(raw) - len(raw) % 2
                if nbytes == 0:
                    break
                if _np is not None:
                    x = _np.frombuffer(raw[:nbytes], dtype="<i2").astype("float64") / 32768.0
                    if ch > 1:
                        x = x[: x.size - x.size % ch].reshape(-1, ch).mean(axis=1)
                    rms = float(_np.sqrt((x * x).mean())) if x.size else 0.0
                else:
                    a = array.array("h")
                    a.frombytes(raw[:nbytes])
                    if a.itemsize != 2:
                        return []
                    step = max(1, ch) * 4  # look at about every 4th sample: fast enough and accurate enough
                    vals = a[::step]
                    rms = math.sqrt(sum((v / 32768.0) ** 2 for v in vals) / len(vals)) if vals else 0.0
                out.append(20 * math.log10(rms + 1e-5))
            return out
    except Exception:
        return []


def peaks_from_audio(path: str, want: int = 20, min_gap: int = 15, edge: int = 3) -> List[Tuple[float, float]]:
    """Loud, standing-out seconds of a WAV file: [(second, strength 0..1)] strongest first.

    A second counts when it is much louder than the sound around it (a shout or laughter in normal talk).
    Seconds at least `min_gap` apart. Returns [] when the file is missing, not 16-bit WAV, too short or flat.
    """
    db = _per_second_db(path)
    n = len(db)
    if n < 20 or max(db) - min(db) < 8:
        return []
    spike = []
    for i in range(n):
        lo, hi = max(0, i - 7), min(n, i + 8)
        near = sorted(db[lo:hi])
        med = near[len(near) // 2]
        spike.append(max(0.0, min(30.0, db[i] - med)))
    top = max(spike)
    if top < 3:
        return []
    work = [s / top for s in spike]
    for i in list(range(min(edge, n))) + list(range(max(0, n - edge), n)):
        work[i] = 0.0
    out: List[Tuple[float, float]] = []
    while len(out) < want:
        i = max(range(n), key=work.__getitem__)
        if work[i] < 0.35:
            break
        out.append((float(i), round(work[i], 3)))
        for j in range(max(0, i - min_gap), min(n, i + min_gap + 1)):
            work[j] = 0.0
    return out
