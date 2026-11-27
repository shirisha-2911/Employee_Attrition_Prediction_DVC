import yaml
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
PARAMS_PATH = BASE_DIR / "params.yaml"


def load_params():
    with open(PARAMS_PATH, "r") as file:
        params = yaml.safe_load(file)

    return params