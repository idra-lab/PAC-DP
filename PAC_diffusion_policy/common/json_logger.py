import json
import numbers


class JsonLogger:
    """Append one line of numeric training metrics per step."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.file = open(self.path, 'a', buffering=1)
        return self

    def __exit__(self, *exc_info):
        self.file.close()

    def log(self, data):
        metrics = {
            key: int(value) if isinstance(value, numbers.Integral) else float(value)
            for key, value in data.items() if isinstance(value, numbers.Real)
        }
        self.file.write(json.dumps(metrics) + '\n')
