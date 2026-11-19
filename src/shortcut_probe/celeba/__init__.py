"""CelebA real-shortcut zoo: frozen-backbone heads + a fine-tuned subset, probed like the MNIST zoo.

Pipeline (scripts/celeba/*, slurm/celeba/*):
  1. prepare    attribute counts + feasibility of every (mapping, rho), probe images   (prepare.py)
  2. features   one pass over all 202,599 images: frozen backbone features + probe features (extract_features.py)
  3. pilot      heads on a wide rho grid, 3 pilot seeds -> choose rho_grid           (train_zoo.py --part pilot)
  4. heads      backbone x head zoo on cached features                               (train_zoo.py --part heads)
  5. finetune   fine-tuned subset (ResNet-50, optionally ViT-B/16)                    (train_zoo.py --part finetune)
  6. meta       descriptors -> tune detectors on dev seeds -> score locked test seeds once (meta.py)

Modules: config (configs/celeba.yaml), attrs (CelebA label files), splits (mappings, rho subsampling,
group metrics), images (JPEG reading from the zip or a folder), backbones, features, probes, heads,
finetune, zoo (specs + runners), descriptors (gather records for the detector in shortcut_probe.detector).

Every model records its spec (kind, mapping_id, rho, seed), test metrics and its log-probabilities on
the fixed probe sets at training time, so descriptors never need the fine-tuned weights again.
"""

from shortcut_probe.celeba.config import CelebAConfig, load_config

__all__ = ["CelebAConfig", "load_config"]
