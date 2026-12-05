from snake3d.config import CatMouseConfig
from snake3d.evolve import load_genome
from pathlib import Path
for cfg, path in [
    (CatMouseConfig(body_model="chain", n_segments=8), "artifacts/evolution_catmouse/best_genome.npz"),
    (CatMouseConfig(body_model="chain", n_segments=8), "artifacts/coevolution_catmouse/cat_best_genome.npz"),
    (CatMouseConfig(), "artifacts/evolution_catmodel_v1/best_genome.npz"),
    (CatMouseConfig(), "artifacts/evolution_catmouse/best_genome.npz"),
]:
    try:
        w, b = load_genome(path, cfg)
        print("OK   ", path, "under", cfg.body_model, w.shape)
    except ValueError as exc:
        print("REJECT", path, "under", cfg.body_model, "->", str(exc)[:110])
