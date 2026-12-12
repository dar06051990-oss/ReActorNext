# ReActorNext 1.0.1

An experimental Forge Neo fork of Gourieff's ReActor, based on the
locally tested forge.4 restoration fix and forge.5 dependency installer.
Upstream attribution and license are retained in LICENSE and README_UPSTREAM.md.

## Install / upgrade
Close Forge. Remove the old extension from Forge's extensions directory
(or move/rename it outside that directory); do not load both versions
at once because they share API routes and script modules.
Extract the contents of this archive into extensions/ReActorNext.
Start Forge normally without --skip-install.

The existing models directories and models/reactor/faces are unchanged.
API routes /reactor/* and legacy restoration aliases remain supported.
The UI title changes to ReActorNext, so some saved UI component values
may need to be selected again. Restoration defaults to None.

## Downloads
Startup installs/checks dependencies, and downloads only missing InSwapper
128. Other supported model names appear in dropdowns without downloading.
A missing selected swap or restoration checkpoint downloads at first actual
use, not on opening the UI. Existing models are reused, including models
in the old directories. Missing auxiliary files are obtained when needed.
The original supplied source contained a no-op content classifier;
this version implements a local classifier with the original threshold
and obtains its required files only when processing an image.
No model weights are bundled. Upstream model licenses apply.
REACTOR_SKIP_MODEL_DOWNLOADS=1 skips the base-model prefetch at startup.

## Restoration
GFPGAN v1.3, GFPGAN v1.4, CodeFormer and additional compatible local
checkpoints are listed by filename. Duplicate family names are not shown.
Legacy PyTorch weights load with weights_only=True and mmap=False;
Spandrel extra registration ignores duplicates. The local restoration
diagnostics and previous experimental ReSwapper/HyperSwap adapters remain.

## Dependency handling
Uses uv if available, pip otherwise. Existing working CUDA ONNX Runtime
is kept; CPU/GPU collisions are repaired as needed. CUDA 13 repair uses
1.32.0, CUDA 12 uses a compatible range as in forge.5. Installed PyTorch
and acceleration packages are constrained to their current versions.

## Testing
Python syntax and isolated fixture tests for startup base-only downloads,
lazy catalog listing, single-model downloads, reuse, invalid paths,
restoration aliases and default selection have passed. Actual download
endpoints, clean Windows installation, UI migration and GPU inference
were not exercised in this build. Do not use this simultaneously with the
old ReActor extension. Not an official upstream release.
