from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from .paths import LOGS_ROOT, ensure_dir, resolve_repo_path


def configure_logging(
    name: str,
    *,
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
    console: bool = True,
) -> tuple[logging.Logger, Path]:
    resolved_log_dir = resolve_repo_path(log_dir) if log_dir is not None else LOGS_ROOT
    if resolved_log_dir is None:
        resolved_log_dir = LOGS_ROOT
    ensure_dir(resolved_log_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = resolved_log_dir / f"{name}_{timestamp}.log"

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    logger.info("logging to %s", log_path)
    return logger, log_path
