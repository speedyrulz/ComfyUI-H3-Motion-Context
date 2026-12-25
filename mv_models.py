"""The two models H3 Music Video can use, where they live and how they get
there.

    vocals   MelBand RoFormer (Kimberley Jensen's vocal model), MIT
    lyrics   HeartTranscriptor, a Whisper fine-tune for sung words, Apache-2.0

Both sit in ComfyUI/models/h3_music_video/. Nothing is fetched by itself:
download() runs only when the user presses the button, takes only an id from
MODELS, and every file is pinned to one revision and checked by size and
SHA-256 before it gets its real name.
"""

import gc
import hashlib
import logging
import os
import threading
import urllib.parse
import urllib.request

SUBDIR = "h3_music_video"
HOSTS = ("huggingface.co", "hf.co")     # hf.co: where large files redirect to
CHUNK = 1 << 20


class Cancelled(RuntimeError):
    """The user pressed Cancel during a download."""


def _files(repo, revision, prefix, rows):
    base = "https://huggingface.co/%s/resolve/%s/%s" % (repo, revision, prefix)
    return [{"name": name, "url": base + name, "size": size, "sha256": sha}
            for name, size, sha in rows]


MODELS = {
    "vocals": {
        "label": "Vocal separator (MelBand RoFormer)",
        "licence": "MIT",
        "dir": "vocals_kj",
        "files": _files(
            "AEmotionStudio/roformer-models",
            "d323194290f8488ea51814143806609bfbd7a1e5",
            "mel_band_roformer/vocals_kj/",
            (("config.yaml", 1721, "f63f38eb1e6e40a7db0dade714a5ae2575"
              "55dd8748f4e774eae8679275a81926"),
             ("model.safetensors", 912885624, "03bfc70b43df1f3e92ed1e582e8b18"
              "983f8d4adcd1a7d2133ada3b2f371b3095"))),
    },
    "lyrics": {
        "label": "Lyrics transcriber (HeartTranscriptor)",
        "licence": "Apache-2.0",
        "dir": "heart_transcriptor",
        "files": _files(
            "HeartMuLa/HeartTranscriptor-oss",
            "938790159503acdc0d13f040fa38df84bb7d0d91",
            "",
            (("added_tokens.json", 34604, "9715fd2243b6f06a5858b5e32950d285"
              "3f73dd5bc201aafcf76f5082a2d8acd1"),
             ("config.json", 1328, "1cf4e023d6cc6801eebc0c2009c7daf6ade83932"
              "bb96a19611c496549a17f323"),
             ("generation_config.json", 3727, "4b7ebbbe7a99573c12749a53e5d119"
              "e56a4110d6c44c4336ce33d1fd405ca846"),
             ("merges.txt", 493869, "2df2990a395e35e8dfbc7511e08c12d56018d8d0"
              "4691e0133e5d63b21e154dc6"),
             ("normalizer.json", 52666, "bf1c507dc8724ca9cf9903640dacfb69dae2"
              "f00edee4f21ceba106a7392f26dd"),
             ("preprocessor_config.json", 184990, "9b5cd03a36fbb8a627c64d98a5"
              "b5b126ead95a77720723944487311f0110b666"),
             ("special_tokens_map.json", 2194, "e67ae3a0aaa99abcd9f187138e12d"
              "b1f65c16a14761c50ef10eef2c174a7a691"),
             ("tokenizer.json", 2480466, "27fc476bfe7f17299480be2273fc0608e4d"
              "5a99aba2ab5dec5374b4482d1a566"),
             ("tokenizer_config.json", 282683, "2a4c4281cf9f51ac6ccc406fdc711"
              "a087afe6530f671fa7b80953edc498275ce"),
             ("vocab.json", 835550, "8f680bba319e01a653d2e8a5dbc17a9157179e05"
              "76e6ce74ce0c06356c6e24f9"),
             ("model.safetensors", 3055544304, "9e09145b687c26330da96ad2d7ca1"
              "fe542d46247700a43a3156b924a6b6e6a07"))),
    },
}

_cancel = threading.Event()
_busy = threading.Lock()
_progress = {}          # id -> bytes on disk while it downloads


def _spec(model_id):
    spec = MODELS.get(model_id) if isinstance(model_id, str) else None
    if spec is None:
        raise ValueError("[Music Video] Unknown model: %r" % (model_id,))
    return spec


def folder(model_id):
    """Where the model's files belong, there or not."""
    import folder_paths
    return os.path.join(folder_paths.models_dir, SUBDIR, _spec(model_id)["dir"])


def _have(directory, f):
    try:
        return os.path.getsize(os.path.join(directory, f["name"])) == f["size"]
    except OSError:
        return False


def status():
    """{id: {label, licence, size, installed, missing, downloading, done,
    dir}}; done and size are bytes."""
    out = {}
    for model_id, spec in MODELS.items():
        directory = folder(model_id)
        missing = [f["name"] for f in spec["files"] if not _have(directory, f)]
        done = sum(f["size"] for f in spec["files"]
                   if f["name"] not in missing)
        out[model_id] = {
            "label": spec["label"], "licence": spec["licence"],
            "size": sum(f["size"] for f in spec["files"]),
            "installed": not missing, "missing": missing,
            "downloading": model_id in _progress,
            "done": _progress.get(model_id, done), "dir": directory}
    return out


def path(model_id):
    """The model's folder, or an error that says what to press."""
    spec = _spec(model_id)
    directory = folder(model_id)
    if not all(_have(directory, f) for f in spec["files"]):
        raise FileNotFoundError(
            "[Music Video] %s is not installed. Press Download on the H3 Music "
            "Video node, or put its files in %s." % (spec["label"], directory))
    return directory


def cancel():
    """Stop the download that is running."""
    _cancel.set()


def _trusted(url):
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(
        host == h or host.endswith("." + h) for h in HOSTS)


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _trusted(newurl):
            raise ValueError("[Music Video] The download was redirected off "
                             "Hugging Face, so it was stopped.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url):
    if not _trusted(url):
        raise ValueError("[Music Video] Not a Hugging Face address: %s" % url)
    opener = urllib.request.build_opener(_Redirects())
    request = urllib.request.Request(
        url, headers={"User-Agent": "ComfyUI-H3-Motion-Context"})
    return opener.open(request, timeout=60)


def _fetch(f, directory, tick):
    """One file into `.part`, checked, then given its name."""
    final = os.path.join(directory, f["name"])
    part = final + ".part"
    digest, got = hashlib.sha256(), 0
    try:
        with _open(f["url"]) as src, open(part, "wb") as out:
            while True:
                if _cancel.is_set():
                    raise Cancelled("[Music Video] Download cancelled.")
                block = src.read(CHUNK)
                if not block:
                    break
                got += len(block)
                if got > f["size"]:
                    break
                digest.update(block)
                out.write(block)
                tick(len(block))
        if got != f["size"] or digest.hexdigest() != f["sha256"]:
            raise ValueError("[Music Video] %s did not arrive intact. Press "
                             "Download again." % f["name"])
        os.replace(part, final)
    finally:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                logging.warning("[Music Video] could not remove %s", part)


def download(model_id, report=None):
    """Fetch what is missing of one model; returns its folder."""
    spec = _spec(model_id)
    if not _busy.acquire(blocking=False):
        raise RuntimeError("[Music Video] A model is already downloading.")
    try:
        _cancel.clear()
        directory = folder(model_id)
        os.makedirs(directory, exist_ok=True)
        total = float(sum(f["size"] for f in spec["files"]))
        missing = [f for f in spec["files"] if not _have(directory, f)]
        _progress[model_id] = int(total) - sum(f["size"] for f in missing)
        told = [-1]

        def tick(n):
            _progress[model_id] += n
            step = int(1000 * _progress[model_id] / total)
            if report and step != told[0]:
                told[0] = step
                report(_progress[model_id] / total,
                       "Downloading %s: %.0f of %.0f MB"
                       % (spec["label"], _progress[model_id] / 1e6,
                          total / 1e6))

        for f in missing:
            _fetch(f, directory, tick)
        return directory
    finally:
        _progress.pop(model_id, None)
        _busy.release()


def make_room(size, device):
    """Ask ComfyUI to move its own cached models off `device` to fit ours."""
    if getattr(device, "type", str(device).split(":")[0]) == "cpu":
        return
    try:
        from comfy import model_management
        model_management.free_memory(size, device)
    except Exception as e:      # outside ComfyUI, or a core that changed
        logging.info("[Music Video] could not free memory first: %s", e)


def release():
    """Give back what a model held, after the last reference to it is gone."""
    gc.collect()
    try:
        from comfy import model_management
        model_management.soft_empty_cache()
    except Exception as e:
        logging.info("[Music Video] could not empty the cache: %s", e)
