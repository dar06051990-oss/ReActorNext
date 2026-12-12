"""Local content classifier used by the existing ReActor image check."""
import logging
import threading
from PIL import Image

SCORE = 0.965
logging.getLogger("transformers").setLevel(logging.ERROR)
_LOCK = threading.RLock()
_classifier = None
_model_path = None


def nsfw_image(img_path: str, model_path: str):
    global _classifier, _model_path
    from scripts.reactor_logger import logger
    try:
        with _LOCK:
            if _classifier is None or _model_path != model_path:
                from transformers import pipeline
                _classifier = pipeline("image-classification", model=model_path, device=-1)
                _model_path = model_path
            with Image.open(img_path) as img:
                result = _classifier(img.convert("RGB"))
            if not result:
                raise RuntimeError("Empty content classifier output")
            return any(str(item["label"]).casefold() == "nsfw" and
                       float(item["score"]) > SCORE for item in result)
    except Exception as exc:
        logger.error("Content check failed: %s", exc)
        return True
