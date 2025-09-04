import logging
import os
from pathlib import Path

def get_logger(name=None, log_file_name='global.log', level=logging.INFO):
    log_dir = Path(os.path.dirname(os.path.dirname(__file__))) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / log_file_name
    logger = logging.getLogger(name)
    if not any(isinstance(h, logging.FileHandler) and h.baseFilename == str(log_file) for h in logger.handlers):
        handler = logging.FileHandler(log_file)
        formatter = logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
