"""Generate the fixed mapping set once and write it to configs/mappings.yaml.

Run again only if you change `classes`, `num_mappings` or `seed` in configs/data.yaml
-- regenerating changes what every mapping_id means, so do it before building the zoo.
"""

import argparse

from shortcut_probe.data.config import load_config
from shortcut_probe.data.mappings import generate_mappings, is_mutually_deranged, save_mappings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to data.yaml (default: configs/data.yaml)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing mappings file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg.mappings_file.exists() and not args.force:
        raise SystemExit(f"{cfg.mappings_file} already exists; pass --force to overwrite it")

    mappings = generate_mappings(cfg.num_classes, cfg.num_mappings, cfg.seed)
    assert is_mutually_deranged(mappings)
    save_mappings(cfg.mappings_file, mappings, cfg.seed)

    print(f"wrote {len(mappings)} mappings to {cfg.mappings_file}")
    print("class:      " + " ".join(f"{c:>2}" for c in range(cfg.num_classes)))
    for k, row in enumerate(mappings):
        print(f"mapping {k}:  " + " ".join(f"{v:>2}" for v in row))


if __name__ == "__main__":
    main()
