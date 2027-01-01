"""Song analysis for H3 Music Video: tempo, beats, downbeats, sections and
where someone is singing. numpy and scipy only, no model.

Times are in seconds from the start of the file, and everything analyse()
returns is plain floats, lists and strings, so it goes straight into
project.json.

    beats      onset strength (log mel flux), a tempo that may drift or jump,
               then the usual dynamic-programming beat tracker (Ellis 2007),
               each beat moved onto the attack it belongs to
    downbeats  4/4 assumed; the beat of the bar with the most bass and the
               most chord changes. shift_downbeat() moves the guess
    sections   novelty over a beat-by-beat self-similarity matrix, snapped to
               downbeats. The labels are hints, not facts
    vocal      level of the separated vocal stem (or the lyric word times)
"""

import math

import numpy as np

from .mv_vocals import mel_filters

SR = 22050          # everything here is analysed at this rate
HOP = 220           # about 10 ms
N_FFT = 1024
FPS = SR / float(HOP)
BEATS_PER_BAR = 4


# ---------------------------------------------------------------- basics

def fit(wave, n):
    """`wave` cut or padded with silence to exactly n samples (last axis)."""
    n = max(0, int(n))
    have = wave.shape[-1]
    if have >= n:
        return wave[..., :n]
    pad = [(0, 0)] * (wave.ndim - 1) + [(0, n - have)]
    return np.pad(wave, pad)


def resample(wave, rate, new_rate, n=None):
    """float32 `wave` (..., samples) at new_rate, exactly n samples long (the
    nearest whole number for the same length when n is None)."""
    wave = np.asarray(wave, np.float32)
    rate, new_rate = int(rate), int(new_rate)
    if n is None:
        n = int(round(wave.shape[-1] * new_rate / float(rate)))
    if rate != new_rate and wave.shape[-1]:
        from scipy.signal import resample_poly
        g = math.gcd(rate, new_rate)
        wave = resample_poly(wave, new_rate // g, rate // g, axis=-1)
    return np.ascontiguousarray(fit(wave, n), np.float32)


def _mono(wave):
    wave = np.asarray(wave, np.float32)
    if wave.ndim > 1:
        wave = wave.mean(axis=0)
    return np.nan_to_num(wave)


def _magnitudes(x, n_fft, hop):
    """|STFT| as (frames, bins), frame i centred on sample i*hop."""
    x = np.pad(x, (n_fft // 2, n_fft // 2))
    count = 1 + max(0, len(x) - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    out = np.zeros((count, n_fft // 2 + 1), np.float32)
    for a in range(0, count, 2048):
        b = min(count, a + 2048)
        idx = np.arange(a, b)[:, None] * hop + np.arange(n_fft)
        out[a:b] = np.abs(np.fft.rfft(x[idx] * win, axis=1))
    return out


# ---------------------------------------------------------- vocal activity

def _frame_db(x, rate, hop_s=0.01, win_s=0.03):
    hop, win = max(1, int(rate * hop_s)), max(2, int(rate * win_s))
    power = np.concatenate([[0.0], np.cumsum(np.square(x, dtype=np.float64))])
    centres = np.arange(0, len(x), hop) + hop // 2
    a = np.clip(centres - win // 2, 0, len(x))
    b = np.clip(centres + win // 2, 0, len(x))
    mean = (power[b] - power[a]) / np.maximum(1, b - a)
    return 10.0 * np.log10(np.maximum(mean, 1e-12)), hop / float(rate)


def _runs(flags):
    """[(first, after_last)] of the True runs."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(np.int8),
                                                   [0]])))
    return list(zip(edges[0::2], edges[1::2]))


def merge_spans(spans, gap=0.0):
    """Sorted, with overlaps and gaps of at most `gap` seconds joined."""
    out = []
    for s, e in sorted((float(s), float(e)) for s, e in spans):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def vocal_activity(stem, rate, mix=None):
    """[[start, end]] seconds where the vocal stem holds a voice. The level is
    judged against the stem's own loud parts, and against the mix when given,
    so the bleed a separator leaves does not count as singing."""
    x = _mono(stem)
    if len(x) == 0:
        return []
    db, step = _frame_db(x, rate)
    top = float(np.percentile(db, 99.0))
    if top < -55.0:
        return []
    floor = max(top - 30.0, -55.0)
    if mix is not None:
        m = _mono(mix)
        if len(m):
            mdb, _ = _frame_db(m, rate)
            floor = max(floor, float(np.percentile(mdb, 95.0)) - 32.0)
    loud = db > floor
    spans = []
    # keep a run that drops a little below the floor (hysteresis)
    for a, b in _runs(db > floor - 6.0):
        if loud[a:b].any():
            first = a + int(np.argmax(loud[a:b]))
            last = b - int(np.argmax(loud[a:b][::-1]))
            spans.append((first * step, last * step))
    dur = len(x) / float(rate)
    return [[round(max(0.0, s - 0.03), 3), round(min(dur, e + 0.05), 3)]
            for s, e in merge_spans(spans, 0.35) if e - s >= 0.15]


# ---------------------------------------------------------------- onsets

def _onsets(x):
    """(onset strength, the low end's onset strength), one value per frame."""
    mag = _magnitudes(x, N_FFT, HOP)
    fb = mel_filters(SR, N_FFT, 40).astype(np.float32)
    mel = mag @ fb.T
    peak = float(mel.max()) or 1.0
    # squashed only a little: more, and hi-hats count as much as the drums and
    # the tempo comes out doubled
    logm = np.log1p(30.0 * mel / peak)
    flux = np.maximum(0.0, np.diff(logm, axis=0, prepend=logm[:1]))
    env = flux.mean(axis=1)
    low = flux[:, :5].mean(axis=1)          # up to about 250 Hz
    return env, low


def _tempo_path(env):
    """The beat period in frames at every frame: autocorrelation in 8 s
    windows, then the cheapest path through them, so a tempo change is
    followed and a single odd window is not."""
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
    n = len(env)
    env = gaussian_filter1d(env, 1.0)
    env = env - uniform_filter1d(env, int(FPS) | 1)
    lo, hi = int(FPS * 60 / 220), int(math.ceil(FPS * 60 / 50))
    lags = np.arange(lo, hi + 1)
    prior = np.exp(-0.5 * (np.log2(60.0 * FPS / lags / 130.0) / 0.6) ** 2)
    win, step = int(8 * FPS), int(FPS)
    centres = list(range(0, n, step)) or [0]
    score = np.zeros((len(centres), len(lags)))
    for i, c in enumerate(centres):
        a = max(0, min(c - win // 2, n - win))
        seg = env[a:a + win]
        seg = seg - seg.mean()
        size = 1 << int(math.ceil(math.log2(max(2 * len(seg), 2 * hi + 2))))
        spec = np.fft.rfft(seg, size)
        acf = np.fft.irfft(spec * np.conj(spec), size)[:hi + 2]
        if acf[0] <= 1e-12:
            continue
        # fewer terms at longer lags, so compare them per term
        acf = acf / acf[0] * len(seg) / np.maximum(1, len(seg)
                                                   - np.arange(len(acf)))
        score[i] = np.clip(acf[lags], 0.0, 1.5) * prior
    jump = 6.0 * np.log2(lags[:, None] / lags[None, :].astype(float)) ** 2
    jump = np.minimum(jump, 1.0)        # a real change costs once, not more
    total = score[0].copy()
    back = np.zeros(score.shape, np.int32)
    for i in range(1, len(centres)):
        options = total[None, :] - jump
        back[i] = np.argmax(options, axis=1)
        total = score[i] + options[np.arange(len(lags)), back[i]]
    k = int(np.argmax(total))
    path = np.zeros(len(centres))
    for i in range(len(centres) - 1, -1, -1):
        best = float(lags[k])
        if 0 < k < len(lags) - 1:           # parabola through the peak
            y0, y1, y2 = score[i, k - 1], score[i, k], score[i, k + 1]
            curve = y0 - 2 * y1 + y2
            if curve < -1e-9:
                best += float(np.clip(0.5 * (y0 - y2) / curve, -0.5, 0.5))
        path[i] = best
        k = int(back[i, k])
    return np.interp(np.arange(n), centres, path)


def _track(env, period, tightness=100.0):
    """Ellis' dynamic programming: beat frames that sit on strong onsets about
    `period` frames apart."""
    from scipy.ndimage import gaussian_filter1d
    n = len(env)
    spread = float(env.std())
    if n < 2 or spread <= 1e-9:
        return np.zeros(0, int)
    local = gaussian_filter1d(env / spread, 1.0)
    total = np.zeros(n)
    back = np.full(n, -1)
    started = False
    quiet = 0.01 * float(local.max())
    for t in range(n):
        p = period[t]
        near, far = max(1, int(round(p * 0.5))), int(round(p * 2.0))
        first, last = max(0, t - far), t - near
        best, at = 0.0, -1
        if last >= first:
            prev = np.arange(first, last + 1)
            cand = total[first:last + 1] - tightness * np.log((t - prev) / p) ** 2
            j = int(np.argmax(cand))
            best, at = float(cand[j]), int(prev[j])
        total[t] = local[t] + (best if at >= 0 else 0.0)
        if not started and local[t] < quiet:
            back[t] = -1
        else:
            back[t] = at
            started = True
    peaks = np.flatnonzero((total[1:-1] > total[:-2])
                           & (total[1:-1] >= total[2:])) + 1
    if not len(peaks):
        return np.zeros(0, int)
    strong = peaks[total[peaks] >= 0.5 * np.median(total[peaks])]
    t = int(strong[-1])
    beats = []
    while t >= 0:
        beats.append(t)
        t = int(back[t])
    beats = np.array(beats[::-1], int)
    # drop the beats the tracker ran on through silence at both ends
    level = np.array([local[max(0, b - 2):b + 3].max() for b in beats])
    keep = np.flatnonzero(level > 0.3 * math.sqrt(float(np.mean(level ** 2))))
    return beats[keep[0]:keep[-1] + 1] if len(keep) else np.zeros(0, int)


def _refine(times, x):
    """Each beat moved to the steepest rise of level within 45 ms, when there
    is a clear one. The onset frames are 10 ms apart and run early."""
    hop, win = SR // 1000, SR // 200            # 1 ms steps, 5 ms window
    high = np.diff(x, prepend=x[:1]) + 0.3 * x  # attacks live up high
    power = np.concatenate([[0.0], np.cumsum(np.square(high, dtype=np.float64))])
    at = np.arange(0, max(1, len(x) - win), hop)
    level = np.sqrt(np.maximum(0.0, power[np.minimum(at + win, len(x))]
                               - power[at]) / win)
    rise = np.maximum(0.0, np.diff(level, prepend=0.0))
    reach = 45
    found = []
    for t in times:
        c = int(round(t * SR / hop))
        a, b = max(0, c - reach), min(len(rise), c + reach + 1)
        if b <= a:
            found.append(None)
            continue
        j = a + int(np.argmax(rise[a:b]))
        base = level[max(0, j - 40):j + 40]
        if rise[j] > 0.1 * float(base.max() or 1.0) and rise[j] > 1e-4:
            # the window's leading edge reached the attack
            found.append((at[j] + win - hop * 0.5) / float(SR))
        else:
            found.append(None)
    moves = [f - t for f, t in zip(found, times) if f is not None]
    usual = float(np.median(moves)) if moves else 0.0
    out = [f if f is not None else t + usual for f, t in zip(found, times)]
    return [max(0.0, float(v)) for v in out]


# ------------------------------------------------------- per-beat features

def _beat_features(x, edges):
    """(timbre, chroma) rows, one per span of `edges` (seconds)."""
    n_fft, hop = 4096, SR // 20
    mag = _magnitudes(x, n_fft, hop)
    fb = mel_filters(SR, n_fft, 24).astype(np.float32)
    timbre = np.log1p(10.0 * (mag @ fb.T))
    freqs = np.arange(n_fft // 2 + 1) * SR / float(n_fft)
    use = (freqs > 55.0) & (freqs < 2000.0)
    pitch = np.round(12 * np.log2(freqs[use] / 440.0)).astype(int) % 12
    chroma = np.zeros((len(mag), 12), np.float32)
    for k in range(12):
        chroma[:, k] = (mag[:, use][:, pitch == k] ** 2).sum(axis=1)
    T, C = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        i = min(len(mag) - 1, int(round(a * SR / hop)))
        j = max(i + 1, int(round(b * SR / hop)))
        T.append(timbre[i:j].mean(axis=0))
        C.append(chroma[i:j].mean(axis=0))
    T, C = np.array(T, float), np.array(C, float)
    C /= np.maximum(1e-9, np.linalg.norm(C, axis=1, keepdims=True))
    return T, C


def _downbeat_phase(beats, low, chroma):
    """Which of the first four beats starts a bar. `chroma` row i is the sound
    from beat i to the next."""
    n = len(beats)
    if n < 8:
        return 0
    frames = np.clip(np.round(np.array(beats) * FPS).astype(int), 0,
                     len(low) - 1)
    bass = np.array([low[max(0, f - 5):f + 6].max() for f in frames])
    change = np.zeros(n)
    change[1:n] = 1.0 - np.sum(chroma[1:n] * chroma[:n - 1], axis=1)
    bass = bass / (bass.mean() + 1e-9)
    change = change / (change.mean() + 1e-9)
    worth = [0.6 * bass[k::4].mean() + change[k::4].mean() for k in range(4)]
    return int(np.argmax(worth))


def shift_downbeat(analysis, by):
    """A copy of the analysis with the bar lines `by` beats later."""
    out = dict(analysis)
    beats = list(analysis.get("beats") or [])
    downs = analysis.get("downbeats") or []
    if not beats:
        return out
    first = 0
    if downs:
        first = int(np.argmin(np.abs(np.array(beats) - float(downs[0]))))
    phase = (first + int(by)) % BEATS_PER_BAR
    out["downbeats"] = beats[phase::BEATS_PER_BAR]
    return out


# ---------------------------------------------------------------- sections

def _novelty(S, half):
    """Foote's checkerboard along the diagonal of the similarity matrix."""
    n = len(S)
    ramp = np.arange(-half, half) + 0.5
    taper = np.exp(-0.5 * (ramp / (half * 0.6)) ** 2)
    kernel = np.outer(np.sign(ramp) * taper, np.sign(ramp) * taper)
    padded = np.pad(S, half, mode="edge")
    return np.array([np.sum(padded[i:i + 2 * half, i:i + 2 * half] * kernel)
                     for i in range(n)])


def _boundaries(timbre, chroma, downs_i, vocal_beats):
    """Beat numbers where a new section starts (0 not included)."""
    n = len(timbre)
    if n < 16:
        return []
    z = (timbre - timbre.mean(axis=0)) / (timbre.std(axis=0) + 1e-6)
    f = np.concatenate([z / math.sqrt(z.shape[1]), chroma], axis=1)
    f /= np.maximum(1e-9, np.linalg.norm(f, axis=1, keepdims=True))
    half = max(4, min(16, n // 4))
    nov = _novelty(f @ f.T, half)
    nov = np.maximum(0.0, nov)
    bar = float(nov.std()) * 0.5 + float(nov.mean())
    picks = []
    for i in np.argsort(-nov):
        if nov[i] <= bar:
            break
        if 8 <= i <= n - 8 and all(abs(i - p) >= 8 for p in picks):
            picks.append(int(i))
    # the voice coming in after a long stretch without it
    quiet = 0
    for i in range(n):
        if vocal_beats[i] < 0.2:
            quiet += 1
            continue
        if quiet >= 8 and all(abs(i - p) >= 8 for p in picks) and i <= n - 8:
            picks.append(i)
        quiet = 0
    out = []
    for p in sorted(picks):
        if len(downs_i):
            near = int(downs_i[np.argmin(np.abs(downs_i - p))])
            if abs(near - p) <= 2:
                p = near
        if p > 0 and (not out or p - out[-1] >= 4):
            out.append(p)
    return out


def _lyric_tokens(words, start, end):
    out = []
    for w in words or []:
        if start <= (float(w["start"]) + float(w["end"])) / 2.0 < end:
            t = "".join(c for c in str(w["w"]).lower() if c.isalnum())
            if t:
                out.append(t)
    return out


def _labels(spans, vocal, sound, energy, words):
    """intro, verse, chorus, bridge, instrumental or outro for each span."""
    count = len(spans)
    share = []
    for a, b in spans:
        sung = sum(max(0.0, min(b, e) - max(a, s)) for s, e in vocal)
        share.append(sung / max(1e-6, b - a))
    labels = [None] * count
    for i in range(count):
        if share[i] < 0.15:
            labels[i] = ("intro" if i == 0 else
                         "outro" if i == count - 1 else "instrumental")
    sung = [i for i in range(count) if labels[i] is None]
    grams = []
    for a, b in spans:
        t = _lyric_tokens(words, a, b)
        grams.append(set(zip(t, t[1:], t[2:])))
    repeats = {}
    for i in sung:
        again = 0.0
        for j in sung:
            if j == i:
                continue
            words_alike = (len(grams[i] & grams[j])
                           / float(max(1, min(len(grams[i]), len(grams[j])))))
            alike = float(np.dot(sound[i], sound[j]))
            if words_alike > 0.4 or (not grams[i] and alike > 0.9):
                again = max(again, words_alike + alike)
        repeats[i] = again
    top = float(np.median([energy[i] for i in sung])) if sung else 0.0
    chorus = {i for i in sung if repeats[i] > 0 and energy[i] >= top}
    if chorus:          # every section that says the same words is a chorus
        for i in sung:
            for j in list(chorus):
                if len(grams[i] & grams[j]) > 0.4 * max(1, min(len(grams[i]),
                                                               len(grams[j]))):
                    chorus.add(i)
    for i in sung:
        if i in chorus:
            labels[i] = "chorus"
        elif (chorus and repeats[i] == 0 and i > min(chorus)
              and i < count - 1 and i > count // 2
              and any(c < i for c in chorus) and any(c > i for c in chorus)):
            labels[i] = "bridge"
        else:
            labels[i] = "verse"
    return labels


# ----------------------------------------------------------------- analyse

def vocal_spans(mix, rate, stem=None, words=None):
    """[[start, end]] of the singing: the analysis' "vocal"."""
    duration = np.shape(mix)[-1] / float(rate) if rate else 0.0
    vocal = []
    if stem is not None:
        vocal = vocal_activity(stem, rate, mix=mix)
    if words:
        told = [(w["start"], w["end"]) for w in words]
        vocal = merge_spans([tuple(v) for v in vocal] + told, 0.35)
    return [[round(float(max(0.0, s)), 3), round(float(min(duration, e)), 3)]
            for s, e in vocal if min(duration, e) > max(0.0, s)]


def analyse(mix, rate, stem=None, words=None):
    """The analysis dict of the build spec. `mix` and `stem` are (2, samples)
    at `rate`; `words` are lyric words with start and end."""
    rate = int(rate)
    full = _mono(mix)
    duration = len(full) / float(rate) if rate else 0.0
    words = list(words or [])
    vocal = vocal_spans(mix, rate, stem, words)

    x = resample(full, rate, SR) if len(full) else full
    beats, downs, tempo = [], [], 0.0
    low = np.zeros(1)
    if len(x) > SR and float(np.abs(x).max()) > 1e-4:
        env, low = _onsets(x)
        frames = _track(env, _tempo_path(env))
        for t in _refine([f / FPS for f in frames], x):
            if t < duration and (not beats or t - beats[-1] > 0.15):
                beats.append(float(t))
        if len(beats) > 1:
            tempo = 60.0 / float(np.median(np.diff(beats)))

    edges = [0.0] + beats + [duration]
    spans = [(0.0, duration)]
    sound, energy = [np.zeros(1)], [0.0]
    if len(beats) >= 4:
        timbre, chroma = _beat_features(x, [b for b in beats] + [duration])
        phase = _downbeat_phase(beats, low, chroma)
        downs = beats[phase::BEATS_PER_BAR]
        vocal_beats = [
            sum(max(0.0, min(b, e) - max(a, s)) for s, e in vocal)
            / max(1e-6, b - a)
            for a, b in zip(edges[1:-1], edges[2:])]
        picks = _boundaries(timbre, chroma,
                            np.arange(phase, len(beats), BEATS_PER_BAR),
                            vocal_beats)
        marks = [0] + picks + [len(beats)]
        times = [0.0] + [beats[p] for p in picks] + [duration]
        spans = list(zip(times[:-1], times[1:]))
        sound, energy = [], []
        for a, b in zip(marks[:-1], marks[1:]):
            v = np.concatenate([timbre[a:b].mean(axis=0) / 10.0,
                                chroma[a:b].mean(axis=0)])
            sound.append(v / max(1e-9, np.linalg.norm(v)))
            energy.append(float(timbre[a:b].mean()))

    sections = []
    if duration > 0:
        for (a, b), label in zip(spans, _labels(spans, vocal, sound, energy,
                                                words)):
            sections.append({"start": round(float(a), 3),
                             "end": round(float(b), 3), "label": label})
    return {"tempo": round(float(tempo), 2),
            "beats": [round(float(b), 3) for b in beats],
            "downbeats": [round(float(b), 3) for b in downs],
            "sections": sections,
            "vocal": vocal}
