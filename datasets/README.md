# datasets/ — not included; regenerate with vpgen

A training dataset is a set of rendered multi-line viewpoints plus copies of the LUT and a
photosphere mask. Generate it from the corona cube + LUT (build those first — see `data/README.md`).

```bash
python scripts/run_benchmark.py --spec <vpgen_config>.yaml
```

We recommend testing first with `vpgen_multiline_smoke.yaml`, which generates 256x256 images, 30 views, 4 channels, but you may further modify the dataset config block as follows:

The `vpgen:` block in the config controls image size (`spatial_H`/`spatial_W`), field of view
(`fov_rsun`), viewpoint count (`n_lon`), and observer distance (`obs_r`). Output lands in
`datasets/<name>/` as `viewpoints_gt/vp_*.npz`, copied `ccoef_LUT.npy` / `grid_vals.npz` /
`psi_fields.npz`, `mask.npy`, and `stats_dict.pkl`.

We further note that all benchmark specs will save some stats and manifests in `runs_benchmarks/`, but the dataset will be saved under `datasets/`.

**Paper dataset:** If you want to generate the dataset used in the paper, use `--spec vpgen_multiline.yaml`, which uses the yaml in `configs/benchmarks/vpgen_multiline.yaml`. 256×256 images, 3000 evenly-spaced longitudes, 4 channels, seed 12648430
(`datasets/master_datasets_multiline/res256__seed-12648430__eb4c3af3`). The trailing hash is
content-derived; after regenerating, point each benchmark spec's `dataset_dir` at your new folder.

Note: `scripts/run_vpgen.py` is a deprecated way of generating the dataset: it probably still works, but I would recommend using `run_benchmark.py` instead.

**Held-out scene and quadrature datasets:** two more master sets, each `vpgen_multiline.yaml` with one change:
- `--spec vpgen_multiline_cr2290.yaml`: the held-out scene CR2290 (`LUT_dir: data/LUT/v2_cr2290`, built in
  `data/README.md` step 3), same camera, 3000 views and step 1/256
  (`datasets/master_datasets_multiline_cr2290/res256_cr2290__seed-12648430__251eab4f`).
- `--spec vpgen_multiline_step1024.yaml`: the paper's scene CR2283 rendered at step 1/1024 instead of 1/256, for the
  quadrature-mismatch test (`datasets/master_datasets_multiline_step1024/res256_v2_step1024__seed-12648430__17ebc197`).

Both set `vpgen.ray_chunk: 8192`, which renders each view in chunks of 8192 rays. The renderer's dense
(rays x steps) sample tensors grow as 1/step_size, so at 1/1024 a whole 256x256 view in one call needs far more GPU
memory. Chunking does not change any ray's result. Leave `ray_chunk` unset to render each view in one call, as the
paper's set was rendered.
