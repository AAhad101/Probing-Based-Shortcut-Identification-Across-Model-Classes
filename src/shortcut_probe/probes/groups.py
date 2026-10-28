"""Probe groups: which probe types are concatenated into one detector's input.

A group file (configs/probe_groups/*.json) defines one experiment: a set of named groups,
each listing probe types ('types') or whole knowledge tiers ('tiers'). One detector is
trained per (family, group, variant, head). Types that do not exist for a family are
dropped, and a group left empty for a family is skipped for it.
"""

import json
from pathlib import Path

from shortcut_probe.data.config import PROJECT_ROOT
from shortcut_probe.probes.generate import PROBE_KINDS, kinds_for, load_probe_config

GROUPS_DIR = PROJECT_ROOT / "configs" / "probe_groups"


def load_groups(path: str | Path) -> dict:
    """{name, description, headline, groups: {group: {types | tiers, heavy}}}; `path` may be a
    bare experiment name (e.g. 'tiers') for configs/probe_groups/<name>.json."""
    path = Path(path)
    if not path.suffix:
        path = GROUPS_DIR / f"{path}.json"
    spec = json.loads(path.read_text())
    groups = spec["groups"]
    for name, g in groups.items():
        if ("types" in g) == ("tiers" in g):
            raise ValueError(f"{path}: group {name!r} needs exactly one of 'types' or 'tiers'")
        unknown = set(g.get("types", [])) - set(PROBE_KINDS)
        if unknown or not set(g.get("tiers", [])) <= {0, 1, 2}:
            raise ValueError(f"{path}: group {name!r} has unknown types/tiers {sorted(unknown) or g.get('tiers')}")
    if spec.get("headline") is not None and spec["headline"] not in groups:
        raise ValueError(f"{path}: headline {spec['headline']!r} is not a group")
    return spec


def group_kinds(group: dict, family: str) -> list[str]:
    """The probe types of `group` that exist for `family`, in config order."""
    if "tiers" in group:
        return kinds_for(family, tuple(group["tiers"]))
    types = load_probe_config()
    return [k for k in group["types"] if family in types[k]["families"]]
