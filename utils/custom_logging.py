# Custom logging module to avoid shadowing the built-in logging
import logging
import os

def get_logger(name=None, log_file_name='global.log', level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s')
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        # File handler
        if log_file_name:
            log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
            os.makedirs(log_dir, exist_ok=True)
            fh = logging.FileHandler(os.path.join(log_dir, log_file_name))
            fh.setFormatter(formatter)
            logger.addHandler(fh)
    return logger