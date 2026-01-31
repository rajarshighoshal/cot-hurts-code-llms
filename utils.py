import os
import json


def load_checkpoint(filename):
    if not os.path.exists(filename):
        # Return empty dict to start with empty json
        return {}
    with open(filename, "r") as f:
        return json.load(f)


def save_checkpoint(filename, data):
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)
