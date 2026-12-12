app_title = "ReActorNext"
version_flag = "v1.0.1"

from scripts.reactor_logger import logger, get_Run, set_Run
from scripts.reactor_globals import DEVICE

is_run = get_Run()

if not is_run:
    logger.status(f"Running {version_flag} on Device: {DEVICE}")
    set_Run(True)
