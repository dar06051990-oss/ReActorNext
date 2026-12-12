"""ReActorNext automatic setup. Run by Forge's extension installer."""
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import json

from packaging.requirements import Requirement
from packaging.version import Version
from tqdm import tqdm

BASE = Path(__file__).resolve().parent
try:
    from modules.paths_internal import models_path
except ImportError:
    try:
        from modules.paths import models_path
    except ImportError:
        models_path = "models"

ROOT = Path(models_path).resolve()
PROTECTED = ("torch", "torchvision", "torchaudio", "xformers", "triton",
             "triton-windows", "sageattention", "flash-attn", "comfy-kitchen",
             "comfy-aimdo", "numpy", "spandrel")

def log(message):
    print("[ReActorNext setup] " + str(message), flush=True)

def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None

def probe(code):
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, errors="replace")
    if result.returncode:
        return False, result.stderr.strip()
    return True, result.stdout.strip()

def package_ok(requirement):
    req = Requirement(requirement)
    value = installed(req.name)
    return value is not None and (not req.specifier or
        req.specifier.contains(value, prereleases=True))

def run_installer(args, uv=None, check=True):
    uv = shutil.which("uv") if uv is None else uv
    cmd = ([uv, "pip", args[0], "--python", sys.executable] + list(args[1:])
           if uv else [sys.executable, "-m", "pip", *args])
    if not uv and args[0] == "uninstall":
        cmd.insert(4, "-y")
    log(" ".join(str(x) for x in cmd))
    return subprocess.run(cmd, check=check)

def install_packages(requirements, repair=False):
    requirements = list(requirements)
    if not requirements:
        return
    before = {name: installed(name) for name in PROTECTED}
    uv = shutil.which("uv")
    with tempfile.TemporaryDirectory(prefix="reactor-setup-") as directory:
        constraint = Path(directory)/"constraints.txt"
        constraint.write_text("\n".join(f"{n}=={v}" for n,v in before.items()
                                       if v is not None), encoding="utf-8")
        args = ["install", "--constraint", str(constraint)]
        if repair:
            # Only repair requested packages, not their entire dependency tree.
            args += ["--no-deps"]
            if uv:
                for req in requirements:
                    args += ["--reinstall-package", Requirement(req).name]
            else:
                args += ["--force-reinstall"]
        run_installer(args + requirements, uv=uv)
    after = {name: installed(name) for name in PROTECTED}
    changes = {n:(before[n],after[n]) for n in before if before[n] is not None and before[n]!=after[n]}
    if changes:
        raise RuntimeError("Protected environment packages changed: " + str(changes))

def ort_providers():
    ok, output = probe("import torch; import onnxruntime as ort; "
                       "import json; print(json.dumps(ort.get_available_providers()))")
    if not ok:
        log("ONNX Runtime import failed: "+output)
        return []
    try:
        return json.loads(output.splitlines()[-1])
    except (ValueError, IndexError):
        return []

def gpu_requirement(cuda):
    major = int(str(cuda).split(".")[0])
    if major >= 13:
        return "onnxruntime-gpu==1.32.0"
    if major == 12:
        return "onnxruntime-gpu>=1.19,<1.27"
    raise RuntimeError("Automatic ONNX CUDA setup is supported for CUDA 12/13; "
                       "keep your compatible installed provider for other CUDA versions.")

def setup_runtime(cuda):
    providers = ort_providers()
    if not cuda:
        if "CPUExecutionProvider" not in providers:
            if installed("onnxruntime-gpu"):
                raise RuntimeError("Existing GPU ONNX Runtime is broken; not installing an overlapping CPU package.")
            install_packages(["onnxruntime"])
        if "CPUExecutionProvider" not in ort_providers():
            raise RuntimeError("CPU ONNX provider unavailable")
        return
    gpu_ver = installed("onnxruntime-gpu")
    cpu_ver = installed("onnxruntime")
    if "CUDAExecutionProvider" in providers and not cpu_ver:
        return
    # CPU/GPU distributions share files. Install GPU before removing CPU so
    # a failed wheel resolution never removes the only working installation.
    requirement = gpu_requirement(cuda)
    if gpu_ver:
        v = Version(gpu_ver)
        if (int(str(cuda).split(".")[0])>=13 and v>=Version("1.27")) or (
                int(str(cuda).split(".")[0])==12 and v<Version("1.27")):
            requirement = "onnxruntime-gpu==" + gpu_ver
    if not package_ok(requirement):
        install_packages([requirement])
    if installed("onnxruntime"):
        run_installer(["uninstall", "onnxruntime"])
        install_packages([requirement], repair=True)
    elif "CUDAExecutionProvider" not in ort_providers():
        install_packages([requirement], repair=True)
    providers = ort_providers()
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError("CUDAExecutionProvider not available after ONNX Runtime setup: "+str(providers))
    log("ONNX Runtime providers: "+str(providers))

def setup_dependencies():
    import torch
    cuda = torch.version.cuda if torch.cuda.is_available() else None
    # Do not replace an already importable OpenCV implementation.
    requirements = [
        "albumentations>=1.4.4", "onnx>=1.20.1", "insightface",
        "spandrel", "spandrel-extra-arches", "facexlib", "transformers",
        "safetensors",
    ]
    install_packages(req for req in requirements if not package_ok(req))
    ok, message = probe("import cv2; assert hasattr(cv2, 'CV_8U')")
    if not ok:
        log("OpenCV needs repair: "+message)
        # Multiple OpenCV wheels have overlapping files. Repair only if broken.
        names = [name for name in ("opencv-python", "opencv-python-headless",
                 "opencv-contrib-python", "opencv-contrib-python-headless") if installed(name)]
        target = next((name+"=="+installed(name) for name in names), "opencv-python")
        if not package_ok(target):
            install_packages([target])
        if names:
            run_installer(["uninstall", *names])
        install_packages([target], repair=True)
        if not probe("import cv2; assert hasattr(cv2, 'CV_8U')")[0]:
            raise RuntimeError("OpenCV import still broken")
    # InsightFace may install the CPU package, so resolve ONNX last.
    setup_runtime(cuda)
    ok, message = probe("import torch, cv2, insightface, onnxruntime, spandrel, facexlib; "
                        "import spandrel_extra_arches; "
                        "spandrel_extra_arches.install(ignore_duplicates=True)")
    if not ok:
        raise RuntimeError("Dependency check failed: "+message)
    device_path = BASE/"last_device.txt"
    previous = device_path.read_text(encoding="utf-8").strip() if device_path.exists() else ""
    if previous not in ("CPU","CUDA") or (previous=="CUDA" and not cuda):
        device_path.write_text("CUDA" if cuda else "CPU", encoding="utf-8")

def main():
    setup_dependencies()
    if os.environ.get("REACTOR_SKIP_MODEL_DOWNLOADS") != "1":
        from reactor_modules.reactor_model_catalog import find_known_model, SWAPPERS
        try:
            find_known_model(ROOT, "inswapper_128.onnx", SWAPPERS[:1])
        except Exception as exc:
            log("Base model unavailable: "+str(exc)+". It can be retried on first use.")

if __name__ == "__main__":
    main()
