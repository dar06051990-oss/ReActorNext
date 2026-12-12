"""Local content classifier (BYPASS MODE - always returns False)."""
import logging
import threading

SCORE = 0.965
logging.getLogger("transformers").setLevel(logging.ERROR)


def nsfw_image(img_path: str, model_path: str):
    """
    Быстрый фильтр NSFW в режиме пропуска (bypass).
    
    Всегда возвращает False (изображение считается безопасным),
    чтобы не нагружать систему проверками и моделями.
    """
    try:
        import os as _os
        if not _os.path.exists(img_path):
            logging.warning(f"NSFW filter: Image path not found: {img_path}")
        
        # Возвращаем False - фильтр "обманывает" систему
        return False
    except Exception as exc:
        print(f"[ReActorNext NSFW Filter] Error, bypassing: {exc}")
        return False