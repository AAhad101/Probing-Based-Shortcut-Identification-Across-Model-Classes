"""Write 3 example probes per (family, type) as upscaled PNGs for the slides."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.probes.generate import make_probes, kinds_for

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
b = DatasetBuilder()
def save(a, p):
    Image.fromarray(a).resize((168, 168), Image.NEAREST).save(p)
for fam in ("colour", "lsb"):
    for kind in kinds_for(fam):
        x = make_probes(kind, fam, None, b)
        idx = {'cue_only': [0, 6, 17], 'cue_partial': [0, 6, 12]}.get(kind, [0, 1, 2])
        for j, i in enumerate(idx):
            save(x[i], out / f"{fam}_{kind}_{j}.png")
            if fam == "lsb":
                save(((x[i] & 1) * 255).astype(np.uint8), out / f"{fam}_{kind}_{j}_bits.png")
        print(fam, kind, x.shape)
