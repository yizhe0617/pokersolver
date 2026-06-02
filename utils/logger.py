"""
utils/logger.py
統一日誌模組
"""

import logging
import os
from pathlib import Path


def setup_logger(name: str = "poker_advisor", log_file: str = "logs/poker_advisor.log",
                 level: str = "INFO") -> logging.Logger:
    """設定並回傳 logger"""
    # 確保日誌目錄存在
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 避免重複加 handler
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s | %(message)s",
        datefmt="%H:%M:%S"
    )

    # 控制台輸出
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # 檔案輸出
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# 全域 logger（其他模組可直接 from utils.logger import logger）
logger = setup_logger()
