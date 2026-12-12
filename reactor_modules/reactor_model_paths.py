"""Shared face-swap discovery for the UI, API and runtime."""
import os


def list_swap_models(root):
    paths = {}
    for folder, prefix in (("insightface", None), ("reswapper", "reswapper"),
                           ("hyperswap", "hyperswap")):
        directory = os.path.join(root, folder)
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory), key=str.casefold):
            path = os.path.join(directory, name)
            if not os.path.isfile(path):
                continue
            lower = name.lower()
            if prefix is None:
                if not lower.endswith((".onnx", ".pth")):
                    continue
            elif not (lower.startswith(prefix) and lower.endswith(".onnx")):
                continue
            # Existing insightface location wins if identical names appear twice.
            paths.setdefault(name.casefold(), path)
    result = list(paths.values())
    result.sort(key=lambda p: (
        os.path.basename(p).casefold() != "inswapper_128.onnx",
        os.path.basename(p).casefold()))
    return result


def resolve_swap_model(root, selection):
    if not selection or selection == "None":
        return None
    selection = os.fspath(selection)
    if os.path.isabs(selection) and os.path.isfile(selection):
        return selection
    # The existing Forge script constructs an insightface absolute path even
    # for the new model choices. Resolve a missing such path by its basename.
    default = os.path.join(root, "insightface")
    if os.path.isabs(selection):
        if os.path.normcase(os.path.normpath(os.path.dirname(selection))) != os.path.normcase(os.path.normpath(default)):
            return None
    elif os.path.basename(selection) != selection:
        return None
    filename = os.path.basename(selection).casefold()
    return next((p for p in list_swap_models(root)
                 if os.path.basename(p).casefold() == filename), None)

def swap_model_choices(root):
    from reactor_modules.reactor_model_catalog import SWAPPERS
    paths = {os.path.basename(p).casefold(): os.path.basename(p)
             for p in list_swap_models(root)}
    for _, name, _ in SWAPPERS:
        paths.setdefault(name.casefold(), name)
    return sorted(paths.values(), key=lambda n: (n.casefold() != "inswapper_128.onnx", n.casefold()))


def ensure_swap_model(root, selection):
    resolved = resolve_swap_model(root, selection)
    if resolved:
        return resolved
    if not selection:
        return None
    from reactor_modules.reactor_model_catalog import find_known_model, SWAPPERS
    selection = os.fspath(selection)
    # Forge supplies an absolute insightface path for UI selections.
    if os.path.isabs(selection):
        expected = os.path.normcase(os.path.normpath(os.path.join(root, "insightface")))
        if os.path.normcase(os.path.normpath(os.path.dirname(selection))) != expected:
            return None
    elif os.path.basename(selection) != selection:
        return None
    path = find_known_model(root, os.path.basename(selection), SWAPPERS)
    return str(path) if path else None
