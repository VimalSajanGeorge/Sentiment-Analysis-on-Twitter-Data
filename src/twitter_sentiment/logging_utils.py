"""
Logging utilities for the twitter_sentiment project.
A proper get_logger function will be implemented in a later story.
"""

import logging


def get_logger(name: str) -> logging.Logger:
    """
    Return a logger instance for the given name.
    This is a minimal placeholder implementation and may be extended later.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
