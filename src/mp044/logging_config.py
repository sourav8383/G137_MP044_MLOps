"""Stage 3: JSON logging. One JSON line per prediction, written to stdout (never to a file).

Only model inputs that are not personal (counts, prices, cluster) are logged; the
service never receives names or phone numbers, so nothing personal can leak.
"""
import json
import logging
import sys
from datetime import datetime, timezone

LOGGER_NAME = "mp044"
_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Turn a log record (plus anything passed with `extra=`) into one JSON line."""

    def format(self, record):
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update({k: v for k, v in record.__dict__.items() if k not in _RESERVED})
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level=logging.INFO, force=False):
    """Attach the JSON stdout handler to the 'mp044' logger. Safe to call twice."""
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers and not force:
        return logger
    for h in list(logger.handlers):
        logger.removeHandler(h)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
