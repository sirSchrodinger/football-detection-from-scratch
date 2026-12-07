"""Where the product's data lives (standard library only).

Product data is kept apart from the course's research silo on purpose
(docs/MASTER_PLAN.md §1 principle 6, §9): the product root holds only licensed
or consented data. The root comes from HALISAHA_DATA (environment, or
config.env at the repository root), default <repository>/data.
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
