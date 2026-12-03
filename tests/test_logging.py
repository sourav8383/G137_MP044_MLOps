import json
import logging

from mp044.logging_config import JsonFormatter, setup_logging


def test_formatter_writes_one_valid_json_line_with_extra_fields():
    record = logging.LogRecord("mp044.api", logging.INFO, "f.py", 1, "prediction", (), None)
    record.prediction = 807.3
    record.endpoint = "/predict"
    line = JsonFormatter().format(record)
    assert "\n" not in line
    data = json.loads(line)
    assert data["message"] == "prediction" and data["prediction"] == 807.3
    assert data["level"] == "INFO" and "timestamp" in data


def test_setup_logging_prints_json_to_stdout_not_a_file(capsys):
    setup_logging(force=True)
    logging.getLogger("mp044.api").info("prediction", extra={"event": "prediction", "prediction": 1.5})
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and json.loads(out[0])["event"] == "prediction"
    assert not any(isinstance(h, logging.FileHandler) for h in logging.getLogger("mp044").handlers)
