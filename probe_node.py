"""Seam probe nodes: measure a join without leaving the graph.

H3 Chain Seam Probe and Nexus's Check joins, which score every join of a
saved chain with the same measurements, are further down. What follows is
about the node for one join.

seam_probe.py and level_step.py answer the two questions that matter at a
join, but both work on rendered files and both have to infer where the
seam is. That inference is the source of the constant ~8ms lag the CLI
probe reports: anchoring on a file's end rather than on the frame the
picture actually ends at is off by exactly the audio grid overhang, which
is a third of a step.

This node does not have to infer anything. It takes clip A as the same
latent you already pin from, and clip B before the trim, so the seam is
at a known sample and the pinned span is given rather than guessed. It
decodes A's audio and applies match_tail itself, which matters: comparing
against an untrimmed clip A would move the anchor by the overhang and
hand back a very convincing lag that is purely an artifact. Doing it
inside the node means that cannot be got wrong from the canvas.

Wire it inline: the audio VAE decode feeds this node, and this node feeds
the trim. The audio output is the input unchanged, so dropping it into an
existing chain changes nothing about the render.

    clip_a_latent      the same latent wired into Motion Context's
                       context_latent
    audio_vae          the same audio VAE
    clip_b_untrimmed   this clip's audio off the VAE decode, before trim
    trim_frames        from Motion Context, the same value the trim gets
    geiru_drop         from Motion Context. With it on, clip A ends 17
                       frames early: that is where B carries on from

Reported per join:

    lag_ms    how far B's reconstruction of the pinned span runs behind
              A's original. Positive means B is late.
    corr      normalised cross-correlation over the pinned span. 1.0 is
              identical shape, ~0 is unrelated. Low corr means the model
              is imitating rather than continuing.
    broadband RMS step across the cut, normalised to [0, 1].
    floor     the same for the 10th-percentile short-window RMS, which
              tracks the bed under the content. This is the one that
              catches a clip inventing its own silence.

Thresholds in the summary are the ones documented in the two scripts, not
new judgments. Numbers are always reported; the labels are a reading aid.

One limitation to know before trusting a lag figure. Cross-correlation
cannot tell a true alignment from one a whole cycle away, so on strongly
periodic content a lag larger than half a period reads as the nearest
alias instead: a 60 ms offset on material with an 18 ms period comes back
as -12.7 ms, confidently and at high correlation. Beat-driven music is
exactly this case. The tracker follows continuity between windows so a
drift cannot cycle-hop mid-span, and the first window takes the global
peak rather than assuming zero, which is what lets a uniform whole-step
offset be seen at all. But a large uniform offset on periodic content is
not something the method can resolve. Read a small lag as reliable and a
large one as "at least this much, possibly plus a whole number of
cycles".
"""

import logging

import numpy as np

# nodes.py, and with it torch, is imported inside the nodes: Nexus's Check
# joins uses the measurements below, and they need numpy alone.

_LOG = logging.getLogger("h3_motion_context")

# from seam_probe.py: a match below this is not credible enough to track
CORR_CREDIBLE = 0.6
MATCH_BAD = 0.3         # and below this it is another sound
LAG_OK = 12.0           # ms, half an audio step
# from level_step.py
FLOOR_CLEAN, FLOOR_MARGINAL = 0.25, 0.50
BROADBAND_OK = 0.40


def _mono(waveform):
    """Any [.., C, L] or [.., L, C] audio tensor -> mono float64 numpy.

    The audio VAE's decode output orientation is not something to assume,
    so the channel axis is identified by being the short one rather than
    by position. Audio is thousands of samples long and at most a handful
    of channels wide, so this is unambiguous in practice.
    """
    a = waveform
    if hasattr(a, "detach"):
        a = a.detach()
    if hasattr(a, "cpu"):
        a = a.cpu()
    a = np.asarray(a, dtype=np.float64)
    while a.ndim > 2:
        a = a[0]
    if a.ndim == 2:
        axis = 0 if a.shape[0] <= a.shape[1] else 1
        a = a.mean(axis=axis)
    return a


def _norm_xcorr(win, ref):
    """Slide `win` across `ref`; return normalised correlation curve."""
    win = win - win.mean()
    ref = ref - ref.mean()
    wn = np.sqrt((win ** 2).sum())
    if wn < 1e-12:
        return None
    corr = np.correlate(ref, win, mode="valid")
    csum = np.concatenate(([0.0], np.cumsum(ref ** 2)))
    seg = csum[len(win):] - csum[:-len(win)]
    denom = wn * np.sqrt(np.maximum(seg, 1e-12))
    return corr / denom


def _tracked_peak(ncc, expect_idx):
    """Pick the alignment closest to the previous window's, among local
    maxima within 10% of the best. Music is periodic, so the global argmax
    can hop a whole cycle between windows and read as drift."""
    best = float(ncc.max())
    i = np.arange(1, len(ncc) - 1)
    peaks = i[(ncc[i] >= ncc[i - 1]) & (ncc[i] >= ncc[i + 1]) &
              (ncc[i] >= 0.9 * best)]
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(ncc))])
    pick = int(peaks[np.argmin(np.abs(peaks - expect_idx))])
    return pick, float(ncc[pick])


def _rms(x):
    if len(x) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x))))


def _floor_level(x, sr, win_ms=20.0, pct=10.0):
    """A low percentile of short-window RMS: the bed under the content."""
    win = max(1, int(round(win_ms / 1000.0 * sr)))
    n = len(x) // win
    if n < 3:
        return _rms(x)
    trimmed = x[:n * win].reshape(n, win)
    levels = np.sqrt(np.mean(np.square(trimmed), axis=1))
    return float(np.percentile(levels, pct))


def _step_ratio(a, b):
    denom = a + b
    if denom <= 1e-12:
        return 0.0
    return abs(a - b) / denom


def _db(a, b):
    if a <= 1e-12 or b <= 1e-12:
        return float("inf")
    return abs(20.0 * np.log10(a / b))


def continuation(a, b, sr, span, window_ms=50.0, search_ms=40.0):
    """B's first `span` samples should reconstruct A's last `span`. None
    when nothing could be compared. lag is None when no window matched
    well enough to trust an alignment."""
    win = max(1, int(round(window_ms / 1000.0 * sr)))
    hop = max(1, int(round(0.025 * sr)))  # one audio latent step
    search = max(1, int(round(search_ms / 1000.0 * sr)))
    a_tail_start = len(a) - span

    lags, corrs = [], []
    t, prev_lag = 0, None
    while t + win <= span:
        centre = a_tail_start + t
        lo = max(0, centre - search)
        hi = min(len(a), centre + win + search)
        ref = a[lo:hi]
        if len(ref) <= win:
            break
        ncc = _norm_xcorr(b[t:t + win], ref)
        if ncc is None:
            t += hop
            continue
        # positive lag = B is LATE, matching an earlier part of A
        if prev_lag is None:
            # Nothing to track from yet, so take the global peak. Not
            # zero: assuming the first window is aligned makes a join
            # that is uniformly offset by a whole audio step read as
            # the nearest cycle alias instead, which for periodic
            # content can be a fraction of the real number. That is
            # exactly the failure this probe exists to find.
            pick = int(np.argmax(ncc))
            corr = float(ncc[pick])
        else:
            expect = (centre - prev_lag) - lo
            pick, corr = _tracked_peak(ncc, expect)
        lag = centre - (lo + pick)
        lags.append(lag / sr * 1000.0)
        corrs.append(corr)
        if corr > CORR_CREDIBLE:
            prev_lag = lag
        t += hop

    if not corrs:
        return None
    corrs = np.array(corrs)
    strong = np.array(lags)[corrs > CORR_CREDIBLE]
    pegged = np.abs(strong) >= (search / sr * 1000.0 - 1.0)
    got = {"match": float(corrs.mean()), "windows": len(corrs),
           "strong": len(strong), "pegged": int(pegged.sum()),
           "lag": None, "lag_min": None, "lag_max": None}
    if len(strong):
        got.update(lag=float(strong.mean()), lag_min=float(strong.min()),
                   lag_max=float(strong.max()))
    return got


def level(a, b, sr, span=0):
    """The delivered join: A's tail against B's first sound after the held
    span. None when there is too little of either."""
    b_delivered = b[span:]
    n = min(int(0.5 * sr), len(a), len(b_delivered))
    if n < int(0.05 * sr):
        return None
    left, right = a[-n:], b_delivered[:n]
    loud = _rms(left), _rms(right)
    bed = _floor_level(left, sr), _floor_level(right, sr)
    return {"volume": _step_ratio(*loud), "volume_db": _db(*loud),
            "background": _step_ratio(*bed), "background_db": _db(*bed),
            "ms": n / sr * 1000.0}


# ---------------------------------------------------------------------------
# a whole chain: one row per join, for the chain node and for Nexus
# ---------------------------------------------------------------------------

GOOD, CHECK, BAD, UNMEASURED = "Good", "Check", "Bad", "Not measured"
SILENT = 1e-3           # -60 dB: nothing to hear, so nothing to compare
MATCH_MS = 10.0         # a saved join sits within a third of an audio step
# end_match reads 20 ms, and music or a low rumble from another take can match
# so little by chance: up to 0.85 in trials, where the same sound gave 0.99.
END_SAME = 0.85
BEAT_NOTE = ("Music with a steady beat can show a timing offset that is not "
             "there. Trust a small offset, listen to a large one.")
UNREAD = "Clip %d could not be read."


def verdict(match, lag, volume, background,
            apart="The sound does not carry on from the clip before.",
            partly="The sound carries on only partly.", same=CORR_CREDIBLE):
    """(Good, Check or Bad, why in plain words). match and lag may be None.
    apart and partly: what to say of a low match and of a doubtful one. same:
    the match from which it counts as the same sound."""
    found = []
    if match is None:
        pass
    elif match < MATCH_BAD:
        found.append((2, apart))
    elif match < same:
        found.append((1, partly))
    if background >= FLOOR_MARGINAL:
        found.append((2, "The background sound jumps at the cut."))
    elif background >= FLOOR_CLEAN:
        found.append((1, "The background sound changes at the cut."))
    if volume > BROADBAND_OK:
        found.append((1, "The volume jumps at the cut."))
    if lag is not None and abs(lag) > LAG_OK:
        found.append((1, "The sound is %.0f ms too %s."
                      % (abs(lag), "late" if lag > 0 else "early")))
    if not found:
        return GOOD, "The sound carries on."
    found.sort(key=lambda f: -f[0])
    return (BAD if found[0][0] == 2 else CHECK), " ".join(
        why for _, why in found)


def silent(wave):
    return _rms(wave) < SILENT


def silent_sides(clip, before, after):
    """A sentence for each side of the cut into `clip` with nothing to hear.
    Two mean there is nothing to compare; one is a step to score."""
    return [said % k for said, k, wave in (
        ("Clip %d is silent just before the cut.", clip - 1, before),
        ("Clip %d goes silent at the cut.", clip, after))
        if len(wave) and silent(wave)]


def end_match(join, tail, sr):
    """How well a clip's own sound of the moment before its cut matches the
    end of the clip before it, up to MATCH_MS either way: 1 is the same
    sound. None when it can't be compared."""
    search = int(round(MATCH_MS * sr / 1000.0))
    n = len(join)
    if n < 2 * search or len(tail) < n + search:
        return None
    ref = np.concatenate([tail[-(n + search):], np.zeros(search)])
    # past the clip's end there is nothing to match: count only the overlap
    shared = np.minimum(n, n + search - np.arange(2 * search + 1))

    def sums(x):
        return np.concatenate(([0.0], np.cumsum(x)))
    # each overlap by its own mean: a low rumble's drifts within 20 ms, and
    # one mean for all of it scored the same sound as low as 0.67
    ours, theirs = sums(join)[shared], sums(ref)
    theirs = theirs[n:] - theirs[:-n]
    ours2, theirs2 = sums(join ** 2)[shared], sums(ref ** 2)
    theirs2 = theirs2[n:] - theirs2[:-n]
    corr = np.correlate(ref, join, mode="valid") - ours * theirs / shared
    norm = np.sqrt(np.maximum(ours2 - ours ** 2 / shared, 0)
                   * np.maximum(theirs2 - theirs ** 2 / shared, 0))
    return float(np.max(corr / np.maximum(norm, 1e-12)))


def recorded(found, n):
    """{clip: (held frames, Geiru drop)} as each clip's file records them,
    None where it doesn't. A missing held length is the one the chain's
    other clips agree on, as Chain Upscale reads it."""
    from . import upscale_plan as plan
    got = {}
    for k in range(1, n + 1):
        try:
            got[k] = plan.latent_pin(found[k]), plan.latent_drop(found[k])
        except (OSError, ValueError):
            got[k] = None, None
    known = {held for k, (held, _) in got.items() if k > 1 and held}
    if len(known) == 1:
        agreed = known.pop()
        for k in range(2, n + 1):
            if got[k][0] is None:
                got[k] = agreed, got[k][1]
    return got


def mixed(labels):
    """What a chain mixes that it should not. Clip 1's Geiru drop counts too:
    its video is cut by it."""
    from .upscale_plan import _clip_list
    out = []
    held = sorted({h for k, (h, _) in labels.items() if k > 1 and h})
    if len(held) > 1:
        out.append("The clips hold different numbers of frames (%s). Keep it "
                   "the same for every clip of a chain."
                   % ", ".join(map(str, held)))
    drops = {k: d for k, (_, d) in labels.items() if d is not None}
    on = [k for k, d in drops.items() if d]
    off = [k for k, d in drops.items() if not d]
    if on and off:
        out.append("Geiru drop is on for %s and off for %s, so the joins "
                   "between them don't line up. Keep it the same for every "
                   "clip of a chain." % (_clip_list(on), _clip_list(off)))
    return out


def chain_notes(found, n):
    """Why some or all of the chain has no joins to show."""
    out = []
    if any(k > n for k in found):
        out.append("Clip %d %s, so %s checked."
                   % (n + 1, "could not be read" if n + 1 in found
                      else "is missing",
                      "no join is" if n < 2
                      else "the joins after clip %d are not" % n))
    elif n < 2:
        out.append("There are no joins yet: %s."
                   % ("only clip 1 is made" if n else "no clips are made"))
    return out


def new_row(clip, labels):
    """The join into `clip`, not measured yet. Clips made on their own are
    answered here."""
    held, drop = labels[clip]
    row = {"clip": clip, "verdict": UNMEASURED, "why": "", "match": None,
           "lag": None, "volume": None, "background": None, "held": held,
           "drop": drop}
    if held == 0:
        row.update(verdict="Separate", why="not a continued join")
    return row


def other_take(clip):
    return ("Clip %d was probably made from a different take of clip %d. "
            "Make clip %d again." % (clip, clip - 1, clip))


def drops_apart(clip, labels):
    """Why two neighbours' videos don't meet when their Geiru drop differs."""
    drop, was = labels[clip][1], labels[clip - 1][1]
    if None in (drop, was) or drop == was:
        return None
    return ("Clip %d was made with Geiru drop %s and clip %d with it %s, so "
            "they don't meet. Use the same for both."
            % (clip, "on" if drop else "off", clip - 1,
               "on" if was else "off"))


def mark_drops(row, labels):
    """A scored join whose videos don't meet can't be Good, even when the
    whole latents do, or a short match is good by chance."""
    apart = drops_apart(row["clip"], labels)
    if not apart or row["verdict"] == UNMEASURED or apart in row["why"]:
        return
    if row["verdict"] == GOOD:
        row.update(verdict=CHECK, why=apart)
    else:
        row["why"] += " " + apart


def score(row, match, lag, step, why="", hush=(), **said):
    """Fill a row in with what was measured. why: what kept match from being
    measured. hush: silent_sides, when one side is: the step is scored then,
    whatever the match. said: verdict's own words and limit for a match."""
    got = {"match": match, "lag": lag}
    if step:
        got.update(volume=step["volume"], background=step["background"])
    got = {k: v for k, v in got.items() if v is not None}
    if not all(np.isfinite(v) for v in got.values()):
        row["why"] = "The sound in the file is damaged."
        return
    row.update(got)
    if step is None:
        row["why"] = "There is too little sound beside the cut."
    elif match is None and not hush:
        row["why"] = why
    else:
        row["verdict"], row["why"] = verdict(
            match, lag, row["volume"], row["background"], **said)
        if row["verdict"] != GOOD:
            row["why"] = " ".join([*hush, row["why"]])


def table(rows):
    """The rows as plain text in columns."""
    def num(value, how="%.2f"):
        return "-" if value is None else how % value

    def label(value):
        return "not recorded" if value is None else str(value)
    lines = [("join", "verdict", "timing", "carries on", "volume",
              "background", "held", "Geiru drop", "why")]
    for r in rows:
        lines.append(("%d to %d" % (r["clip"] - 1, r["clip"]), r["verdict"],
                      num(r["lag"], "%+.1f ms"), num(r["match"]),
                      num(r["volume"]), num(r["background"]),
                      label(r["held"]), label(r["drop"]), r["why"]))
    wide = [max(map(len, column)) for column in zip(*lines)]
    return ["  ".join(c.ljust(w) for c, w in zip(line, wide)).rstrip()
            for line in lines]


class MiniMaxH3MotionContextSeamProbe:
    """Measure a chain join: continuation quality and level step."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip_b_untrimmed": ("AUDIO", {
                    "tooltip": "This clip's sound straight off the decode, "
                               "before Trim."}),
                "trim_frames": ("INT", {
                    "default": 0, "min": 0, "max": 4096,
                    "tooltip": "Wire from Motion Context's "
                               "trim_frames."}),
            },
            "optional": {
                "clip_a_latent": ("LATENT", {
                    "tooltip": "The previous clip's latent, the same one "
                               "wired into Motion Context. Without it "
                               "nothing is measured."}),
                "audio_vae": ("VAE", {
                    "tooltip": "The H3 audio VAE, to decode the previous "
                               "clip's sound."}),
                "fps": ("FLOAT", {
                    "default": 24.0, "min": 1.0, "max": 240.0,
                    "step": 0.001,
                    "tooltip": "Must match Create Video."}),
                "window_ms": ("FLOAT", {
                    "default": 50.0, "min": 5.0, "max": 500.0,
                    "step": 1.0,
                    "tooltip": "Length of each window of sound compared. "
                               "The default suits most clips."}),
                "search_ms": ("FLOAT", {
                    "default": 40.0, "min": 5.0, "max": 500.0,
                    "step": 1.0,
                    "tooltip": "How far either way to look for a timing "
                               "offset. Raise it if the report says a window "
                               "is pegged at the search limit."}),
                # An input only and last, so saved workflows keep their
                # widget values.
                "geiru_drop": ("INT", {
                    "forceInput": True,
                    "tooltip": "Wire from Motion Context's geiru_drop. When "
                               "on, the join is 17 frames before the "
                               "previous clip's real end."}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    OUTPUT_TOOLTIPS = (
        "The sound, unchanged. Wire it on to Trim.",
        "The measurements, for a Preview Text node.",
    )
    FUNCTION = "probe"
    CATEGORY = "conditioning/minimax"
    OUTPUT_NODE = True
    DESCRIPTION = ("Measures a join: does the new clip's sound carry on "
                   "from the previous one, and does the volume jump at the "
                   "cut. The report goes to a text preview. The sound "
                   "passes through unchanged.")

    def probe(self, clip_b_untrimmed, trim_frames, clip_a_latent=None,
              audio_vae=None, fps=24.0, window_ms=50.0, search_ms=40.0,
              geiru_drop=None):
        from .nodes import _drop_frames
        passthrough = clip_b_untrimmed
        sr = int(clip_b_untrimmed["sample_rate"])
        b = _mono(clip_b_untrimmed["waveform"])
        drop = _drop_frames(geiru_drop)
        span_s = max(0, int(trim_frames)) / float(fps)
        span = int(round(span_s * sr))

        lines = ["H3 seam probe",
                 "clip B (untrimmed): %.4fs at %d Hz" % (len(b) / sr, sr),
                 "pinned span: %d frames = %.4fs = %d samples"
                 % (int(trim_frames), span_s, span)]

        if span <= 0:
            lines += ["", "trim_frames is 0, so there is no pinned span "
                          "and nothing to measure. Wire it from the "
                          "Motion Context node."]
            return self._finish(passthrough, lines)
        if len(b) < span:
            lines += ["", "clip B is shorter than the pinned span. This "
                          "is the TRIMMED audio; wire the VAE decode "
                          "output instead."]
            return self._finish(passthrough, lines)
        if clip_a_latent is None or audio_vae is None:
            missing = "clip_a_latent" if clip_a_latent is None else "audio_vae"
            lines += ["", "no %s wired: measuring the join needs the "
                          "previous clip's latent and the audio VAE to "
                          "decode it." % missing]
            return self._finish(passthrough, lines)

        try:
            a, raw, frames = self._clip_a_audio(clip_a_latent, audio_vae,
                                                sr, fps, drop)
        except ValueError as exc:
            lines += ["", str(exc)]
            return self._finish(passthrough, lines)

        pad = len(a) - len(raw)
        lines.append("clip A: %d frames%s, decoded %.4fs, tail-matched to "
                     "%.4fs (%s %d samples)"
                     % (frames, " without the %d of Geiru drop" % drop
                        if drop else "", len(raw) / sr, len(a) / sr,
                        "padded" if pad > 0 else "trimmed" if pad < 0
                        else "exact", abs(pad)))
        lines.append("")
        if len(a) < span:
            lines.append("clip A is shorter than the pinned span, so "
                         "there is nothing to compare against.")
            return self._finish(passthrough, lines)
        lines += self._continuation(a, b, sr, span, window_ms, search_ms)
        if pad > 0 and len(raw) >= span:
            # Padding lengthened the array without moving the content, so
            # the two anchors sit `pad` samples apart and one of them is
            # wrong. Measuring both says which: a lag that vanishes
            # against the raw end is an anchoring artifact, one that
            # survives both is in the render.
            alt = self._continuation(raw, b, sr, span, window_ms,
                                     search_ms)
            lines += ["", "cross-check: same audio anchored on the raw "
                          "decode instead of the padded end"]
            lines += ["  " + ln for ln in alt[1:]]
            lines.append("  the padding is %.2f ms, so these two should "
                         "differ by that much. Whichever reads near zero "
                         "is the true alignment."
                         % (pad / sr * 1000.0,))
        lines.append("")
        lines += self._level(a, b, sr, span)
        return self._finish(passthrough, lines)

    @staticmethod
    def _clip_a_audio(latent, audio_vae, sr, fps, drop=0):
        """Decode clip A's audio and return (tail-matched, raw, frames).

        The tail is the only part that gets read, and its position is
        what the whole measurement is anchored on, so it has to sit
        exactly where the delivered clip's does. H3 rounds its audio grid
        to the nearest step, so a raw decode is up to a third of a step
        long or short; leaving that in would shift every reported lag by
        the same amount and look exactly like a real finding. The head
        trim is not applied because it does not move the tail.

        The raw decode comes back too, because tail-matching a SHORT clip
        pads it, and padding moves the end of the array without moving
        the content. On those clips the two arrays disagree about where
        the anchor is by exactly the overhang, so the probe measures
        against both and reports the difference rather than picking one
        and hoping.

        drop is the Geiru drop: B was made from the frames before clip A's
        last `drop`, and the delivered clip A is cut there.
        """
        from .mv_audio import fit
        from .nodes import _pixel_frames, _streams_from_latent
        parts = _streams_from_latent(latent)
        if len(parts) < 2:
            raise ValueError(
                "clip_a_latent has no audio stream. Wire the sampler "
                "output of an H3 AV graph, not a video-only latent.")
        video, audio = parts[0], parts[1]
        if video.ndim == 4:
            video = video.unsqueeze(0)
        frames = _pixel_frames(int(video.shape[2])) - drop
        if frames <= 0:
            raise ValueError("clip A is too short for a Geiru drop of %d "
                             "frames." % drop)
        if audio.ndim == 3:
            audio = audio.unsqueeze(0)
        decoded = audio_vae.decode(audio[:1])
        a = _mono(decoded)
        vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
        if vae_sr != sr:
            raise ValueError(
                "clip A decodes at %d Hz but clip B is %d Hz. Not "
                "comparable." % (vae_sr, sr))
        return fit(a, int(round(frames / float(fps) * sr))), a, frames

    def _continuation(self, a, b, sr, span, window_ms, search_ms):
        """continuation() in words."""
        got = continuation(a, b, sr, span, window_ms, search_ms)
        out = ["continuation over the pinned span"]
        if got is None:
            out.append("  window longer than the span; nothing analysed")
            return out
        out.append("  mean corr   %.3f   (%d/%d windows above %.1f)"
                   % (got["match"], got["strong"], got["windows"],
                      CORR_CREDIBLE))
        if got["strong"]:
            out.append("  lag         %+.2f ms mean, %+.2f to %+.2f "
                       "(credible windows only)"
                       % (got["lag"], got["lag_min"], got["lag_max"]))
            if got["pegged"]:
                out.append("  %d window(s) pegged at the search limit; the "
                           "real lag is outside it. Raise search_ms."
                           % got["pegged"])
        else:
            out.append("  lag         not reported: no window correlated "
                       "well enough to trust an alignment")
        if got["match"] < MATCH_BAD:
            out.append("  reading: the pinned audio is not being continued "
                       "at all. Check that context_latent is wired on "
                       "Motion Context, and its latent output into the "
                       "sampler.")
        elif got["match"] < CORR_CREDIBLE:
            out.append("  reading: weak. The model is imitating the tail "
                       "rather than continuing it.")
        elif got["strong"] and abs(got["lag"]) > LAG_OK:
            out.append("  reading: locked but offset by more than half an "
                       "audio step. Placement, not continuation.")
        else:
            out.append("  reading: clean continuation.")
        return out

    def _level(self, a, b, sr, span):
        """level() in words."""
        got = level(a, b, sr, span)
        out = ["level step across the delivered cut"]
        if got is None:
            out.append("  too little audio either side of the cut to "
                       "measure")
            return out
        bb, fl = got["volume"], got["background"]
        out.append("  broadband   %.3f  (%.1f dB)   %s"
                   % (bb, got["volume_db"],
                      "ok" if bb < BROADBAND_OK else "high"))
        out.append("  floor       %.3f  (%.1f dB)   %s"
                   % (fl, got["background_db"],
                      "clean" if fl < FLOOR_CLEAN
                      else "marginal" if fl < FLOOR_MARGINAL
                      else "audible step"))
        out.append("  measured over %.0f ms either side" % got["ms"])
        if fl >= FLOOR_MARGINAL and bb < BROADBAND_OK:
            out.append("  reading: the music matches but the bed underneath "
                       "restarts at the cut. Check that clip A is the clip "
                       "this one was continued from.")
        out.append("  note: the floor figure reads the quiet moments "
                   "between content, so wall to wall music with no rests "
                   "gives it nothing to measure and it collapses onto the "
                   "broadband number.")
        return out

    @staticmethod
    def _finish(passthrough, lines):
        report = "\n".join(lines)
        for line in lines:
            _LOG.info("h3_motion_context: %s", line)
        return {"ui": {"text": [report]},
                "result": (passthrough, report)}


class MiniMaxH3ChainSeamProbe:
    """Every join of a saved chain in one table.

    Reads the clips Save Latent wrote, so it works on chains made long ago.
    Each join is measured the way the Seam Probe measures one: the next
    clip's sound over its held frames against the same moment of the clip
    before, and the step at the cut. Only the sound is read and decoded, one
    clip at a time.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio_vae": ("VAE", {
                    "tooltip": "The H3 audio VAE, to decode the clips' "
                               "sound."}),
                "chain_folder": ("STRING", {
                    "default": "h3_context",
                    "tooltip": "The chain's folder under ComfyUI's output "
                               "folder, the same one Save Latent writes to. "
                               "For a Nexus chain: Nexus/ and its name."}),
            },
            "optional": {
                "fps": ("FLOAT", {
                    "default": 24.0, "min": 1.0, "max": 240.0,
                    "step": 0.001,
                    "tooltip": "Must match Create Video: it decides where "
                               "the cut is."}),
                "latent_path": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Wire from Save Latent, so the check waits "
                               "until the new clip is saved. It changes "
                               "nothing else."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    OUTPUT_TOOLTIPS = ("The table, for a Preview Text node.",)
    FUNCTION = "check"
    CATEGORY = "conditioning/minimax"
    OUTPUT_NODE = True
    DESCRIPTION = ("Scores the sound of every join in a saved chain: Good, "
                   "Check or Bad, with the numbers. Renders nothing and "
                   "changes nothing. It does not look at the picture.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")     # the clips behind the folder name change

    def check(self, audio_vae, chain_folder, fps=24.0, latent_path=None):
        from . import upscale_plan as plan
        from .nodes import _under_output
        folder = _under_output(chain_folder)
        kind, found = plan.chain_kind(folder)
        if kind == "upscale":
            raise ValueError(
                "h3_motion_context: %s holds upscaled clips. Choose the "
                "low-res chain's folder." % chain_folder)
        if not found:
            raise FileNotFoundError(
                "h3_motion_context: no saved clips in %r under ComfyUI's "
                "output folder." % chain_folder)
        n = plan.chain_length(found)
        labels = recorded(found, n)
        rows = self._rows(found, n, labels, audio_vae, float(fps))
        lines = ["H3 chain seam probe: %s, %d clip%s"
                 % (chain_folder, n, "" if n == 1 else "s"),
                 "This checks the sound only, not the picture at the cut."]
        lines += chain_notes(found, n) + mixed(labels)
        if rows:
            lines += [""] + table(rows) + ["", BEAT_NOTE]
        report = "\n".join(lines)
        _LOG.info("h3_motion_context: %s", report)
        return {"ui": {"text": [report]}, "result": (report,)}

    @staticmethod
    def _rows(found, n, labels, audio_vae, fps):
        from . import upscale_plan as plan
        rows, before = [], None
        for k in range(2, n + 1):
            row = new_row(k, labels)
            rows.append(row)
            held, drop = labels[k]
            if held == 0:
                before = None
                continue
            if held is None:
                before = None
                try:
                    plan.latent_pin(found[k])
                    row["why"] = ("Clip %d does not record how many frames "
                                  "it holds. Wire trim_frames into Save "
                                  "Latent's pin_frames." % k)
                except (OSError, ValueError):
                    row["why"] = UNREAD % k
                continue
            if before is None:
                before = _clip_audio(found[k - 1], audio_vae)
            this = _clip_audio(found[k], audio_vae)
            _score_wired(row, before, this, held, drop or 0, fps)
            mark_drops(row, labels)
            before = this
        return rows


def _clip_audio(path, audio_vae):
    """(mono sound, rate, frames) of a saved clip, or None when its file
    can't be read. Its picture is never loaded."""
    from safetensors import safe_open
    from .nexus_bridge import first
    from .nodes import _pixel_frames
    try:
        with safe_open(path, "pt") as f:
            steps = f.get_slice("video").get_shape()[-3]
            # a copy, so that Save Latent can replace the file on Windows
            audio = f.get_tensor("audio").clone()
    except Exception as e:      # safetensors has an error of its own
        _LOG.warning("h3_motion_context: %s could not be read: %s", path, e)
        return None
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    got = first("VAEDecodeAudio", samples={"samples": audio[:1]},
                vae=audio_vae)
    return (_mono(got["waveform"]), int(got["sample_rate"]),
            _pixel_frames(int(steps)))


def _score_wired(row, before, this, held, drop, fps):
    """A join of a wired chain, from both clips' whole sound."""
    from .mv_audio import fit
    k = row["clip"]
    for clip, got in ((k - 1, before), (k, this)):
        if got is None:
            row["why"] = UNREAD % clip
            return
    (a, sr, frames), (b, _, _) = before, this
    span = int(round(held / fps * sr))
    a = fit(a, int(round((frames - drop) / fps * sr)))
    for clip, wave in ((k - 1, a), (k, b)):
        if len(wave) < span or not len(wave):
            row["why"] = ("Clip %d is shorter than the %d frames held%s."
                          % (clip, held, " and the Geiru drop" if drop
                             and clip < k else ""))
            return
    half = int(0.5 * sr)
    hush = silent_sides(k, a[-half:], b[span:span + half])
    if len(hush) == 2:
        row["why"] = "It is silent on both sides of the cut."
        return
    got = continuation(a, b, sr, span)
    score(row, got and got["match"], got and got["lag"],
          level(a, b, sr, span), "The held sound is silent.", hush,
          apart=other_take(k))


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3MotionContextSeamProbe": MiniMaxH3MotionContextSeamProbe,
    "MiniMaxH3ChainSeamProbe": MiniMaxH3ChainSeamProbe,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3MotionContextSeamProbe": "H3 Motion Context Seam Probe",
    "MiniMaxH3ChainSeamProbe": "H3 Chain Seam Probe",
}
