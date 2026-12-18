# Synthetic Scrolls 3D (SS3D)

Synthetic 3D blocks of rolled papyrus that look like micro-CT scans of the Herculaneum scrolls (~9 µm per voxel),
**with the exact geometry of every sheet**, and the code to make them and to train a sheet tracer with them.

![overview](figures/ss3d_overview.png)

On Hugging Face:
- dataset (480 blocks of 96³ voxels): https://huggingface.co/datasets/vincentl065/synthetic-scrolls-3d
- painter weights: https://huggingface.co/vincentl065/ss3d-painter
- **Prism** (tracer trained on SS3D + ATLAS-15k labels): https://huggingface.co/vincentl065/prism
- **SS3D-zero** (same tracer, SS3D only): https://huggingface.co/vincentl065/ss3d-zero

Code under MIT; blocks and weights under CC BY-NC 4.0.

![from geometry to block](figures/geometry_to_block.png)

## How a block is made

1. **Geometry** (`geometry/make_geometry.py`): a smooth 3D field Φ(z, y, x) whose integer level sets are the sheets.
   It is deformed by folds, faults, tears, crushed zones and air pockets, and every gap between two neighbouring sheets
   either opens (thin slit) or stays fused. Classes: `tidy` (continuous sheets), `fused` (compact), `medium`, `loose`.
   Spacing and openings are calibrated on PHerc1545.
   ```
   python geometry/make_geometry.py maps.npz 24 96 <seed> - tidy
   ```
2. **Painting** (`painter/`): a 3D diffusion model turns the material map and the sheet traces into a CT-looking block,
   in the style of a given scroll. Weights: `ss3d-painter.safetensors` (link above).
   ```
   STYLE=PHerc0306B STEPS=24 python painter/paint_blocks.py ss3d-painter.safetensors synth maps.npz blocks.npz 24 0
   ```
   **Fast version**: `ss3d-painter-3step.safetensors` is the same painter distilled to 3 network passes per block (about 16 times less network time;
   blocks about 3 % less sharp, and Prism traces them the same way: numbers and pictures on the painter's page).
   ```
   DISTILLED=3 STYLE=PHerc0306B python painter/paint_blocks.py ss3d-painter-3step.safetensors synth maps.npz blocks.npz 24 0
   ```
   To distil a painter yourself (three rounds, 24 → 12 → 6 → 3 steps, about 45 min per round on one RTX 3090, using the published blocks as data):
   ```
   python painter/distill_painter.py ss3d-painter.safetensors <dataset>/data
   ```

### Training the painter yourself

The painter is trained **from scratch** (no starting weights) on real cubes from the public scans:

1. `painter/prep_cubes.py` reads `painter/painter_scrolls.json` (the 12 scrolls used: PHerc1545, 0211, 0813, 0826, 0175A, 0306B, 0846A, 0846B, 0814, 0841, 1447, 1218) and downloads whole 128³ chunks
   of each scan, **excluding the jury's reserved zone** (top of the chunk < limit − 256 for scrolls that have a limit).
   Note: the chunk choice uses Python's `hash()`, set `PYTHONHASHSEED` to make it repeatable.
2. `painter/sheet_maps.py` draws the sheet map of every real cube with Qual's `atlas-mini-h-3d-ink-prize` (MIT; surfaces allowed for the prize only):
   recto band > 0.5 → 3D sheet surfaces + distance map; cubes where the map is poor (much papyrus far from any sheet, crumbs) are dropped.
   Needs `PYTHONPATH=villa/dinovol:prize/recipe` (ScrollPrize/villa and Qual's recipe).
3. `painter/train_painter.py`: EDM diffusion loss on 32 × 96 × 96 pieces, `BATCH=4 LR=2e-4 MINUTES=150` → 17,348 steps, about 2.5 h on one GPU (the released weights are the EMA of that run).
   `painter/finetune_painter_hard.py` optionally fine-tunes it on hard (compact, crushed) real cubes (not used for the released blocks).

## Sheet tracer (`tracer/`)

- `dino_model.py`: the public, self-supervised DINOvol backbone of the Vesuvius Challenge (frozen) with the decoder
  architecture of atlas-mini-h (MIT, by Qual), **initialised at random**: no ATLAS weights are loaded. Outputs the sheet band
  and the sheet orientation (normal, defined up to its sign).
- `prep_a15k.py`: builds training cubes from the public ATLAS-15k surface labels (only surfaces marked `3DINK_PRIZE_ALLOWED`,
  the 6 scrolls of the hand-traced segments excluded).
- `train_tracer.py`: training (ATLAS-15k cubes + SS3D blocks), with options for fine-tuning the last 4 backbone blocks (`UNFREEZE0`),
  the background lesson (`LBG`, dark areas far from any traced sheet must stay black) and the orientation head (`LNORM`, `HEAD_ONLY`).
  `train_small_unet.py` is the same recipe with a small 3D U-Net.
- `eval_normals.py`: orientation error around 6 hand-traced segments (6 scrolls). `segment_profile.py`: response profile across those segments.
- `predict_slice.py`: runs a tracer on a whole slice of a public scroll; `tools/slice_measures.py` counts merges, line length, line ends and background on it.

Recipe of Prism, the sheet tracer (the last step adds the 10x weight beside each sheet):
```
BLOCKS="ss3d_blocks" LCONT=8 PPOS=6 PCOMPACT=0.3 python tracer/train_tracer.py d_ss3d2 ss3d,a15k 12000 0
BLOCKS="ss3d_blocks" LCONT=8 PPOS=6 PCOMPACT=0.3 LBG=0.5 BG_THRESH=0.5 BG_DIST=8 BG_EROSION=1 \
  START=models/d_ss3d2.pt UNFREEZE0=1 LR=5e-4 LR_BACKBONE=1e-4 python tracer/train_tracer.py d_dgf3 ss3d,a15k 8000 0
LNORM=0.5 HEAD_ONLY=1 LR=1.5e-3 START=models/d_dgf3.pt python tracer/train_tracer.py d_final3 ss3d,a15k 3000 0
BLOCKS="ss3d_blocks" LCONT=8 PPOS=6 PCOMPACT=0.3 LBG=0.5 BG_THRESH=0.5 BG_DIST=8 BG_EROSION=1 LSEP=10 CROP=96 BATCH=2 LNORM=0.5 \
  START=models/d_final3.pt UNFREEZE0=1 LR=3e-4 LR_BACKBONE=5e-5 python tracer/train_tracer.py d_v2 ss3d,a15k 6000 0
```

## Tools (`tools/`)

Flattened sheet surfaces to compare papyrus fibres,
the measures on a whole slice and the overview figure.

## Results so far

Mean over a whole slice of 6 scrolls (PHerc1545, 0191, 0257, 0343, 0358, 1203; none of them in Prism's training data):

| Tracer | Merges of two sheets per 1,000 px of line (lower is better) | Line length N50, px (higher is better) | Grey in air pockets, 0-255 (lower is better) | Orientation error (median) |
|---|---|---|---|---|
| DINOvol, ATLAS-15k labels only (frozen backbone) | 20.4 | 96 | 89 | — |
| **SS3D-zero**: DINOvol, SS3D only (480 blocks, no real label at all) | 7.8 | 151 | 1 | — |
| **Prism**: ATLAS-15k labels + SS3D, fine-tuned, 10x weight on voxels beside each sheet (`LSEP=10`) | **0.7** | 268 | **3** | 8.7° |
| ATLAS (reference, same overlapping tiles) | 9.9 | 199 | 12 | 7.0° |
| WSM v2 (reference, phase lines) | 2.4 | 352 | 12 | — |

![SS3D-zero vs real labels](figures/ss3d_zero_vs_real_labels.png)

![Prism, ATLAS, WSM v2 on PHerc1545](figures/prism_atlas_wsm_merges.png)

### Whole slices of 6 scrolls

![6 scrolls](figures/six_scrolls_benchmark.png)

| Scroll | Merges per 1,000 px of line (Prism / ATLAS / WSM v2) | Line length N50, px | Line ends per 1,000 px | Grey in air pockets (0-255) | Grey outside the scroll |
|---|---|---|---|---|---|
| PHerc1545 | 0.5 / 3.9 / 0.7 | 315 / 266 / 362 | 21 / 23 / 15 | 4 / 16 / 17 | 12 / 16 / 6 |
| PHerc0191 | 0.7 / 7.2 / 1.5 | 311 / 219 / 435 | 28 / 29 / 14 | 2 / 10 / 9 | 16 / 15 / 5 |
| PHerc0257 | 1.3 / 22.8 / 6.8 | 109 / 52 / 157 | 52 / 36 / 26 | 4 / 15 / 21 | 13 / 21 / 7 |
| PHerc0343 | 0.8 / 16.0 / 3.8 | 209 / 108 / 296 | 36 / 43 / 21 | 2 / 13 / 14 | 15 / 37 / 17 |
| PHerc0358 | 0.4 / 3.4 / 0.4 | 352 / 319 / 455 | 19 / 20 / 14 | 2 / 9 / 5 | 16 / 20 / 5 |
| PHerc1203 | 0.5 / 6.2 / 1.0 | 312 / 230 / 410 | 23 / 28 / 15 | 2 / 10 / 9 | 13 / 18 / 5 |

Whole slice of each scroll, none of them in Prism's training data; same overlapping tiles and same line extraction (skeleton of the response above half the model's own median line response) for every model. WSM v2 sheets are the integer levels of its winding phase, drawn at the same line width and brightness as the others (`wsm_format.py`). Prism merges far less than ATLAS on all 6 scrolls and keeps the blackest air pockets on all 6. Against WSM v2 the merge count depends on how its lines are drawn: at the common line width used here Prism is lower on 5 of 6 scrolls; with WSM's raw, thinner phase lines (no blur) WSM gets 0.3 / 0.8 / 4.9 / 2.0 / 0.15 / 0.5 on 1545 / 0191 / 0257 / 0343 / 0358 / 1203, so each is lower on 3 scrolls (Prism clearly on 0257 and 0343, WSM clearly on 1545 and 0358); WSM v2 draws the longest lines (highest N50, fewest line ends) on all 6, with Prism second on all 6, and WSM v2 is the cleanest outside the scroll on 5 of 6.

How it is measured: nobody hand-labelled these slices, so these are counts on each model's predicted lines, not a score against ground truth. A merge is a branching point of a line: usually two neighbouring sheets touching, but a real sheet can also split (delamination) and noise branches too. N50: half of all line length sits in unbroken, unbranched pieces at least this long. One slice per scroll, one training seed per recipe. ATLAS-15k has labels elsewhere on PHerc1545.

## Open directions

- **Geometry first.** SS3D alone still merges about 10x more than Prism, and 1,152 more varied blocks did not beat 480: what matters is the realism of the hard cases (very tight sheets, crushed zones, contacts between sheets), not the number of blocks. Matching the geometry statistics (sheet spacing, curvature, share of contacts) to real labels is the obvious next step.
- **A painter trained directly on unlabelled real cubes**, so that nothing depends on ATLAS anymore.
- **Documentation**: how to generate a block, train the tracer and redo the measures; code comments in English (in progress).

## Honest notes

- The painter learned what real scans look like from real cubes of 12 scrolls (PHerc1545 included, none of the 5 other scrolls of the comparison).
- The tracer uses no teacher model, but the **painter** learned what real scans look like from real cubes whose sheet maps
  came from ATLAS (`atlas-mini-h-3d-ink-prize`, MIT). The synthetic geometry and its labels are exact and independent of ATLAS.
- Everything in the code is in English: file names, comments, console messages, options, variable and function names.
- Paths: data is expected under `data/` (see the environment variables `A15K`, `A15K_SET`, `DINOVOL_DIR`, `ATLAS_MINI_H_DIR`, `PAUSE_FILE`).

## Licence

MIT for the code. CC BY-NC 4.0 for the blocks and the weights (they derive from the Vesuvius Challenge scans).
