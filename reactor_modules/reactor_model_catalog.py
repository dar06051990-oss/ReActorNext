"""Local model catalog and on-demand download support for ReActorNext."""
from pathlib import Path
import os
import tempfile
import threading
import urllib.request
import json
from tqdm import tqdm

_DOWNLOAD_LOCK = threading.RLock()

def log(message):
    print("[ReActorNext models] " + str(message), flush=True)

HF = "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/"
GF = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/"
CF = "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/"
FACE = "https://github.com/xinntao/facexlib/releases/download/"
NSFW = "https://huggingface.co/AdamCodd/vit-base-nsfw-detector/resolve/main/"
# Model files are downloaded only if missing. Existing files are not overwritten.
SWAPPERS = [
    ("insightface", "inswapper_128.onnx", HF + "inswapper_128.onnx"),
    ("reswapper", "reswapper_128.onnx", HF + "reswapper_128.onnx"),
    ("reswapper", "reswapper_256.onnx", HF + "reswapper_256.onnx"),
    ("reswapper", "reswapper_256-1567500.onnx", HF + "reswapper_256-1567500.onnx"),
    *[("hyperswap", f"hyperswap_{v}_256.onnx", "https://huggingface.co/facefusion/models-3.3.0/resolve/main/" + f"hyperswap_{v}_256.onnx")
      for v in ("1a", "1b", "1c")],
]
RESTORERS = [
    ("GFPGAN", "GFPGANv1.3.pth", GF + "GFPGANv1.3.pth"),
    ("GFPGAN", "GFPGANv1.4.pth", GF + "GFPGANv1.4.pth"),
    ("Codeformer", "codeformer-v0.1.0.pth", CF + "codeformer.pth"),
]
HELPERS = [
    ("GFPGAN", "detection_Resnet50_Final.pth", FACE+"v0.1.0/detection_Resnet50_Final.pth"),
    ("GFPGAN", "parsing_parsenet.pth", FACE+"v0.2.2/parsing_parsenet.pth"),
    ("GFPGAN", "parsing_bisenet.pth", FACE+"v0.2.0/parsing_bisenet.pth"),
]
def model_candidates(folder, name, root):
    folders = [root/folder]
    if folder in ("insightface","reswapper","hyperswap"):
        folders += [root/"insightface", root/"reswapper", root/"hyperswap"]
    elif folder in ("GFPGAN","Codeformer"):
        folders += [root/"GFPGAN", root/"Codeformer", root/"facerestore_models",
                    root/"reactor"/"facerestore_models"]
    if folder in ("GFPGAN", "Codeformer"):
        try:
            from modules import shared
            opts = getattr(shared, "cmd_opts", None)
            for attr in ("gfpgan_models_path", "codeformer_models_path"):
                value = getattr(opts, attr, None)
                if value:
                    folders.append(Path(value))
        except (ImportError, AttributeError):
            pass
    names = [name]
    if name == "codeformer-v0.1.0.pth":
        names.append("codeformer.pth")
    return list(dict.fromkeys(directory/n for directory in folders for n in names))

def download_atomic(url, destination, validator=None, min_size=1):
    destination = Path(destination)
    if destination.is_file():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name+".", suffix=".part", dir=destination.parent)
    os.close(fd)
    tmp = Path(temporary)
    try:
        log("Downloading "+destination.name)
        request = urllib.request.Request(url, headers={"User-Agent":"ReActorNext/1.0.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            total = int(response.headers.get("Content-Length", "0") or "0")
            count = 0
            with tmp.open("wb") as stream, tqdm(total=total or None, unit="B", unit_scale=True,
                                                  desc=destination.name) as bar:
                while True:
                    data = response.read(1024*1024)
                    if not data:
                        break
                    stream.write(data)
                    count += len(data)
                    bar.update(len(data))
            if count < min_size or (total and count != total):
                raise IOError("Incomplete or unexpected download length")
        if validator:
            validator(tmp)
        if destination.exists():
            return False
        os.replace(tmp, destination)
        return True
    finally:
        if tmp.exists():
            tmp.unlink()

def validate_onnx(path):
    import onnx
    model = onnx.load(str(path), load_external_data=False)
    if not model.graph.node:
        raise ValueError("Invalid ONNX graph")

def validate_pth(path):
    import torch
    # Explicit safe non-mmap load, including the old GFPGAN format.
    state = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=False)
    if not isinstance(state, dict) or not state:
        raise ValueError("Invalid checkpoint")
    del state

def ensure_model(folder, name, url, root, validator, min_size):
    candidates = model_candidates(folder, name, root)
    existing = next((p for p in candidates if p.is_file()), None)
    if existing is not None:
        if existing.stat().st_size < min_size:
            raise RuntimeError("Existing model looks incomplete; not overwriting: "+str(existing))
        return False
    # A previous Forge mmap error could have quarantined an intact checkpoint.
    if name.endswith(".pth"):
        for candidate in candidates:
            old = candidate.with_name(candidate.name+".corrupted")
            if old.is_file():
                try:
                    validator(old)
                    if old.stat().st_size < min_size:
                        raise ValueError("Checkpoint too small")
                    if not candidate.exists():
                        old.rename(candidate)
                        log("Recovered local checkpoint: "+str(candidate))
                        return True
                except Exception as exc:
                    log("Cannot recover "+str(old)+": "+str(exc))
    return download_atomic(url, candidates[0], validator, min_size)


def find_known_model(root, name, entries):
    """Return the matching local file or fetch precisely one known model."""
    root = Path(root)
    with _DOWNLOAD_LOCK:
        for folder, filename, url in entries:
            if filename.casefold() != str(name).casefold():
                continue
            validator = validate_onnx if filename.endswith(".onnx") else validate_pth
            minimum = 100*1024*1024 if filename.endswith(".onnx") else 10*1024*1024
            ensure_model(folder, filename, url, root, validator, minimum)
            return next((p for p in model_candidates(folder, filename, root) if p.is_file()), None)
    return None

def ensure_content_model(directory):
    """Acquire missing content-check model files before the existing check."""
    directory = Path(directory)
    with _DOWNLOAD_LOCK:
        for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
            validator = None
            if name.endswith(".json"):
                validator = lambda p: json.loads(p.read_text(encoding="utf-8"))
            elif name.endswith(".safetensors"):
                def validator(p):
                    from safetensors import safe_open
                    with safe_open(str(p), framework="pt", device="cpu") as f:
                        if not list(f.keys()):
                            raise ValueError("Empty content-check checkpoint")
            download_atomic(NSFW+name, directory/name, validator,
                            1024*1024 if name.endswith(".safetensors") else 1)
