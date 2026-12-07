"""Where the data lives. Standard library only, so the course package may use it.

The repository is self-contained: code finds itself relative to this file, and
every data file is found under ONE directory, taken from (in order)
  1. the environment variable HALISAHA_DATA,
  2. the line HALISAHA_DATA=... in config.env at the repository root,
  3. <repository>/data.
A relative value is taken relative to the repository root.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def config_value(key, default=None):
    value = os.environ.get(key)
    if value:
        return value
    cfg = REPO / "config.env"
    if cfg.is_file():
        for line in cfg.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == key:
                    return v.strip().strip('"').strip("'")
    return default


def data_root():
    p = Path(config_value("HALISAHA_DATA", "data")).expanduser()
    return p if p.is_absolute() else REPO / p
