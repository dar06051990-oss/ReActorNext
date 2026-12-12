"""ReActor-local face restoration for Forge, with explicit model selection.

Uses Forge's safe Spandrel checkpoint loader and facexlib alignment, but
does not use its legacy GFPGAN/CodeFormer wrappers or silently ignore inference
errors. Native registered restorers remain available for compatibility.
"""
import inspect
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.reactor_logger import logger

_LOCK = threading.RLock()
_cached_key = None
_cached_model = None


def _model_dirs():
    from scripts.reactor_globals import MODELS_PATH
    from modules import shared

    root = Path(MODELS_PATH)
    dirs = [root / "GFPGAN", root / "Codeformer",
            root / "facerestore_models", root / "reactor" / "facerestore_models"]
    opts = getattr(shared, "cmd_opts", None)
    for attr in ("gfpgan_models_path", "codeformer_models_path"):
        value = getattr(opts, attr, None)
        if value:
            dirs.insert(0, Path(value))
    return list(dict.fromkeys(dirs))


def _family(name):
    name = str(name).casefold()
    if name.startswith("gfpgan"):
        return "GFPGAN"
    if name.startswith("codeformer"):
        return "CodeFormer"
    return None


def local_models():
    files = {}
    for folder in _model_dirs():
        if not folder.is_dir():
            continue
        try:
            for path in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
                if (path.is_file() and path.suffix.casefold() in (".pth", ".safetensors")
                        and _family(path.name)):
                    files.setdefault(path.name.casefold(), path)
        except OSError as exc:
            logger.warning("Cannot list face restoration models in %s: %s", folder, exc)
    return files


def _native_restorers():
    from modules import shared
    return {str(r.name()): r for r in getattr(shared, "face_restorers", [])
            if str(r.name()).casefold() != "none"}


def restore_choices():
    # Keep old family names accepted by resolve_restorer for API/config
    # compatibility, but display actual installed file names only.
    files = local_models()
    native = _native_restorers()
    from reactor_modules.reactor_model_catalog import RESTORERS
    names = [p.name for p in files.values()]
    known = {name.casefold() for name in names}
    for _, name, _ in RESTORERS:
        if name.casefold() not in known and not (name == "codeformer-v0.1.0.pth" and "codeformer.pth" in known):
            names.append(name)
    names.extend(name for name in native
                 if name.casefold() not in ("gfpgan", "codeformer")
                 and name.casefold() not in {n.casefold() for n in names})
    return ["None"] + sorted(names, key=str.casefold)


def default_restore_choice(choices):
    return "None"


def resolve_restorer(selection):
    if selection is None or str(selection).casefold() in ("none", ""):
        return None
    label = str(selection)
    files = local_models()
    path = files.get(label.casefold())
    if path is None and label.casefold() in ("gfpgan", "codeformer"):
        preferred = (
            ("gfpganv1.4.pth", "gfpganv1.3.pth", "gfpganv1.4.safetensors",
             "gfpganv1.3.safetensors")
            if label.casefold() == "gfpgan" else
            ("codeformer-v0.1.0.pth", "codeformer.pth",
             "codeformer-v0.1.0.safetensors", "codeformer.safetensors")
        )
        path = next((files[k] for k in preferred if k in files), None)
        if path is None:
            family = _family(label)
            path = next((p for p in files.values() if _family(p.name) == family), None)
    if path is not None:
        return LocalFaceRestorer(path)
    from reactor_modules.reactor_model_catalog import RESTORERS
    if label.casefold() in ("gfpgan", "codeformer"):
        label = "GFPGANv1.4.pth" if label.casefold() == "gfpgan" else "codeformer-v0.1.0.pth"
    if any(name.casefold() == label.casefold() for _,name,_ in RESTORERS):
        return DeferredFaceRestorer(label)
    for name, restorer in _native_restorers().items():
        if name.casefold() == label.casefold():
            return restorer
    logger.error("Selected face restoration model not found: %s", label)
    return None


def _read_local_checkpoint(path):
    """Use a file-local loader; never inherit Forge's global mmap policy."""
    import torch
    path = Path(path)
    if path.suffix.casefold() == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as f:
            state = {key: f.get_tensor(key) for key in f.keys()}
    else:
        # Passing Path rather than a str also avoids Forge patch_basic's
        # blanket rename-on-error behavior for positional string filenames.
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=False)
    if not isinstance(state, dict) or not state:
        raise ValueError("Invalid or empty restoration checkpoint")
    # Standard GFPGAN prefers EMA weights; CodeFormer uses params_ema too.
    for key in ("params_ema", "state_dict", "params"):
        if isinstance(state.get(key), dict) and state[key]:
            return state[key]
    if len(state) == 1:
        only = next(iter(state.values()))
        if isinstance(only, dict) and only:
            return only
    return state


def _load_model(path):
    global _cached_key, _cached_model
    import torch
    import spandrel

    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key == _cached_key and _cached_model is not None:
        return _cached_model
    _cached_key = _cached_model = None
    if _family(path.name) == "CodeFormer":
        try:
            import spandrel_extra_arches
        except ImportError as exc:
            raise RuntimeError("CodeFormer needs spandrel_extra_arches in this Forge environment") from exc
        # Multiple restorers and extensions share Spandrel's process-wide
        # registry. Re-registering a previously loaded architecture must
        # not prevent loading CodeFormer after a model switch.
        spandrel_extra_arches.install(ignore_duplicates=True)
    logger.status("ReActor local checkpoint: %s | mmap=False", path)
    state = _read_local_checkpoint(path)
    descriptor = spandrel.ModelLoader(device=torch.device("cpu")).load_from_state_dict(state)
    model = descriptor.model.eval().float()
    _cached_key, _cached_model = key, model
    logger.status("ReActor restoration weights loaded: %s", path)
    return model


def _create_helper(device):
    try:
        from modules.face_restoration_utils import create_face_helper
    except ImportError:
        from facexlib.utils.face_restoration_helper import FaceRestoreHelper
        return FaceRestoreHelper(upscale_factor=1, face_size=512,
                                 crop_ratio=(1, 1), det_model="retinaface_resnet50",
                                 save_ext="png", use_parse=True, device=device)
    return create_face_helper(device)


class DeferredFaceRestorer:
    def __init__(self, selection):
        self.selection = selection

    def name(self):
        return self.selection

    def restore(self, np_image, w=0.5):
        from scripts.reactor_globals import MODELS_PATH
        from reactor_modules.reactor_model_catalog import find_known_model, RESTORERS
        path = find_known_model(MODELS_PATH, self.selection, RESTORERS)
        if path is None:
            raise FileNotFoundError(self.selection)
        return LocalFaceRestorer(path).restore(np_image, w=w)

class LocalFaceRestorer:
    def __init__(self, path):
        self.path = Path(path)

    def name(self):
        return self.path.name

    def restore(self, np_image, w=0.5):
        import cv2
        import torch
        from modules import devices

        if np_image.ndim != 3 or np_image.shape[2] != 3 or np_image.dtype != np.uint8:
            raise ValueError("Expected a uint8 RGB image for face restoration")
        family = _family(self.path.name)
        if not family:
            raise ValueError("Unsupported face restoration architecture")
        device = getattr(devices, "device_codeformer" if family == "CodeFormer"
                         else "device_gfpgan", None)
        if device is None:
            device = devices.get_optimal_device()
        with _LOCK:
            net = _load_model(self.path)
            helper = None
            try:
                # Match Forge's restoration memory preparation when available.
                try:
                    from modules_forge.utils import prepare_free_memory
                except ImportError:
                    prepare_free_memory = None
                if prepare_free_memory is not None:
                    prepare_free_memory()
                net.to(device=device, dtype=torch.float32)
                helper = _create_helper(device)
                helper.clean_all()
                helper.read_image(np.ascontiguousarray(np_image[..., ::-1]))
                helper.get_face_landmarks_5(only_center_face=False, resize=640,
                                            eye_dist_threshold=5)
                helper.align_warp_face()
                count = len(helper.cropped_faces)
                logger.status("ReActor restoration: %s | device=%s | detected faces=%d",
                              self.path.name, device, count)
                if count == 0:
                    raise RuntimeError("Face restoration detector found no faces")
                for crop in helper.cropped_faces:
                    # facexlib supplies BGR uint8, network consumes RGB in [-1,1].
                    rgb = np.ascontiguousarray(crop[..., ::-1])
                    inp = torch.from_numpy(rgb).to(device=device, dtype=torch.float32)
                    inp = inp.permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
                    with torch.no_grad():
                        if family == "CodeFormer":
                            output = net(inp, w=float(w), adain=True)
                        else:
                            output = net(inp, return_rgb=False)
                    if isinstance(output, (tuple, list)):
                        output = output[0]
                    if (not torch.is_tensor(output) or output.ndim != 4
                            or output.shape[0] != 1 or output.shape[1] != 3
                            or not torch.isfinite(output).all().item()):
                        raise RuntimeError("Invalid face restoration network output")
                    arr = output[0].detach().float().clamp(-1, 1)
                    arr = ((arr + 1.0) * 127.5).round().to(torch.uint8)
                    arr = arr.permute(1, 2, 0).cpu().numpy()
                    restored = np.ascontiguousarray(arr[..., ::-1])
                    if restored.shape[:2] != crop.shape[:2]:
                        restored = cv2.resize(restored, (crop.shape[1], crop.shape[0]),
                                              interpolation=cv2.INTER_CUBIC)
                    helper.add_restored_face(restored)
                helper.get_inverse_affine(None)
                result = helper.paste_faces_to_input_image()
                if result is None or result.ndim != 3 or result.shape[2] != 3:
                    raise RuntimeError("Face restoration could not paste the restored face")
                if result.shape[:2] != np_image.shape[:2]:
                    result = cv2.resize(result, (np_image.shape[1], np_image.shape[0]),
                                        interpolation=cv2.INTER_LINEAR)
                return np.ascontiguousarray(result[..., ::-1], dtype=np.uint8)
            finally:
                if helper is not None:
                    helper.clean_all()
                # Retain only one restoration network on CPU, not VRAM.
                net.to(device=torch.device("cpu"))
                del helper
                if hasattr(devices, "torch_gc"):
                    devices.torch_gc()


def apply_restoration(image, restorer, visibility=1.0, codeformer_weight=0.5):
    """Call the actually selected object and log whether pixels changed."""
    if restorer is None:
        return image
    visibility = float(np.clip(float(visibility), 0.0, 1.0))
    if visibility == 0:
        logger.status("ReActor restoration skipped: visibility=0")
        return image
    original = np.array(image.convert("RGB"), dtype=np.uint8)
    label = str(restorer.name())
    logger.status("Restoring face with %s | visibility=%.2f", label, visibility)
    try:
        method = restorer.restore
        if _family(label) == "CodeFormer":
            params = inspect.signature(method).parameters
            if "w" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD
                                    for p in params.values()):
                result = method(original.copy(), w=float(codeformer_weight))
            else:
                result = method(original.copy())
        else:
            result = method(original.copy())
        result = np.asarray(result)
        if result.shape != original.shape or result.dtype != np.uint8:
            raise RuntimeError("Face restorer returned invalid image shape or dtype")
        delta = np.abs(result.astype(np.int16) - original.astype(np.int16))
        changed = np.any(delta != 0, axis=2)
        if not changed.any():
            logger.warning("ReActor restoration produced an IDENTICAL image: %s. Check model load and face detection.", label)
            return image
        logger.status("ReActor restoration applied: %s | changed pixels=%.2f%% | mean delta=%.3f",
                      label, changed.mean() * 100.0, float(delta.mean()))
        restored = Image.fromarray(result)
        return Image.blend(image.convert("RGB"), restored, visibility)
    except Exception as exc:
        # Keep the swapped image if restoration fails, but never claim success.
        import traceback
        logger.error("ReActor face restoration FAILED (%s): %s", label, exc)
        traceback.print_exc()
        return image
