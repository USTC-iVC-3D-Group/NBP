<h1 align="center">Next Bit Prediction: A Unified Lossless and Lossy Point Cloud Geometry Compression Framework</h1>

<p align="center">
  Bojun Liu · Yangzhi Ma · Li Li · Dong Liu · Zhu Li · Houqiang Li
</p>

<h3 align="center">IEEE TPAMI 2026</h3>

<h4 align="center">
  <a href="https://ieeexplore.ieee.org/abstract/document/11328862/">Paper</a> ·
  <a href="ERRATA.md">Table I correction</a> ·
  <a href="#pretrained-models">Pretrained models</a>
</h4>

<p align="center">
  <img src="assets/fig3.png" alt="Figure 3 from the paper. Occupancy probability estimation, density alignment and disentangled probability estimation." width="100%">
  <br><em>Figure 3. The unified NBP framework for lossless and lossy geometry coding.</em>
</p>

**Next Bit Prediction (NBP)** uses the same probability estimates to encode geometry losslessly or predict details during lossy reconstruction. This repository includes training, arithmetic coding, standalone decoding and evaluation for dense point clouds and LiDAR scans.

> [!IMPORTANT]
> **Table I correction.** Three lossless CR Gain percentages were calculated incorrectly. See the [corrected entries and recalculated averages](ERRATA.md). The reported bpp values are unchanged.

## Overview

- **Occupancy Probability Estimation (OPE)** predicts the eight child occupancy bits of each parent voxel in sequence. One model handles all octree levels and rate points for dense geometry.
- **Disentangled Probability Estimation (DPE)** models the number of points in each coarse LiDAR voxel and the remaining XYZ bits. The residual network uses point rank within the voxel as a fourth coordinate.

The codec operates on **sets of integer XYZ coordinates**. It discards attributes, point ordering and duplicate multiplicity. Dense and Cartesian LiDAR presets support exact geometry reconstruction. Spherical conversion introduces quantization even at the highest rate.

## Installation

The reference setup uses Linux, Python 3.10, PyTorch 2.4.0 with CUDA 12.1, MinkowskiEngine 0.5.4 and torchac 0.9.3. Run the following commands from the repository root.

```bash
conda env create -f environment.yml
conda activate nbp
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
```

Build [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine#installation) with a CUDA toolkit matching PyTorch. The authors' validation environment uses a locally built 0.5.4 installation. A compatible C++ compiler and Ninja are also needed when [torchac](https://github.com/fab-jul/torchac) first builds its extension.

```bash
export OMP_NUM_THREADS=4
python -c "import torch, MinkowskiEngine, torchac"
python -m unittest discover -s tests -v
```

The CPU tests use synthetic point sets and small networks. They do not require downloaded weights or datasets. The commands below use CUDA by default.

## Pretrained models

The Hugging Face release under `liubj01/NBP` is pending. Training and evaluation with local weights are available now. Set `--weights` to the directory containing the model folders. The default is `weights/`.

| Input | Configuration | Weight directory | OPE bits | Residual bits |
| --- | --- | --- | ---: | ---: |
| 8iVFB and Owlii | `configs/dense.yaml` | `dense/` | All | — |
| Ford Cartesian | `configs/ford/cartesian.yaml` | `ford/cartesian/` | 13 | 5 |
| Ford spherical | `configs/ford/spherical.yaml` | `ford/spherical/` | 11 | 6 |
| KITTI Cartesian | `configs/kitti/cartesian.yaml` | `kitti/cartesian/` | 14 | 4 |
| KITTI spherical | `configs/kitti/spherical.yaml` | `kitti/spherical/` | 12 | 5 |

**Dense geometry** needs only `dense/occupancy.pth`. This single checkpoint has 1,248,497 parameters and serves both datasets, including all lossy settings.

**LiDAR** needs `occupancy.pth`, `density.pth` and one residual checkpoint from the same directory. The full and light variants share the first two predictors.

| Variant | Cartesian residual | Spherical residual |
| --- | --- | --- |
| `nbp` (default) | `residual_k9_c64.pth` · 2 stages | `residual_k13.pth` · 4 stages |
| `nbp-light` | `residual_k5.pth` · 2 stages | `residual_k9.pth` · 2 stages |

The available Cartesian k5 weights are from epoch 220 for Ford and epoch 12 for KITTI. The [SHA-256 manifest](weights.sha256) covers all 17 files.

## Datasets

Prepare the data separately. Dense PLY files use nonnegative integer voxel coordinates. LiDAR PLY files use signed 18-bit Cartesian coordinates in millimetres. Convert raw scans to this format before running the codec.

```text
data/
├── pc_vox8_n100k/                  # ShapeNet training files, recursively read *.h5
├── 8iVFB/
│   ├── longdress_vox10_1300.ply
│   ├── loot_vox10_1200.ply
│   ├── redandblack_vox10_1550.ply
│   └── soldier_vox10_0690.ply
├── Owlii/
│   ├── basketball_player_vox11_00000200.ply
│   └── dancer_vox11_00000001.ply
├── Ford/
│   ├── Ford_01_q_1mm/
│   ├── Ford_02_q_1mm/
│   └── Ford_03_q_1mm/
└── kitti18_att/
    ├── 00/velodyne/
    ├── ...
    └── 21/velodyne/
```

ShapeNet training reads the first three columns of the HDF5 array `data` at 8-bit precision. Dense evaluation reads every PLY directly under the selected folder. Use the four 8iVFB and two Owlii frames above for Table I. The input determines the bit depth.

Ford uses sequence 01 for training and 02–03 for testing. KITTI uses 00–10 for training and the first 100 frames of each sequence 11–21 for testing. The example presets subsample sorted frames every 100 frames for Ford and 50 for KITTI. Use `--step 1` for the full split.

## Encoding and decoding

Encode a dense frame and decode it in a separate process.

```bash
python nbp_codec.py encode --config configs/dense.yaml \
  --input data/8iVFB/loot_vox10_1200.ply --output streams/loot.nbp

python nbp_codec.py decode --config configs/dense.yaml \
  --input streams/loot.nbp --output decoded/loot.ply
```

The decoder needs the bitstream, the same model files and the matching configuration and variant. Rate controls travel in the stream. Use the same inference environment on both ends because small probability differences can affect arithmetic decoding. The `NBP1` container checks the model fingerprint and payload checksum. Choose a new path for each output.

### Rate control

| Input | Settings | Operation |
| --- | --- | --- |
| Dense | `--q-level 0` | Code all occupancy bits losslessly |
| Dense | `--q-level 1 --lossless-stage 5` | Code five octants at the finest level and predict the last three |
| Dense | `--q-level 2 --lossless-stage 1` | Code one octant at the penultimate level and predict the remaining fine geometry |
| Cartesian LiDAR | `--q-level 0` | Code the full integer grid |
| Spherical LiDAR | `--q-level 1 --refine` | Drop one bit and predict the next retained bit for refinement |

For dense clouds, `--q-level` counts the finest levels using prediction. At the first such level, `--lossless-stage` selects 0–7 exact octants. All subsequent levels use prediction. With `--q-level 0`, leave the stage at zero.

For LiDAR, `--q-level` removes low bits before coding, up to the residual depth. With `--refine`, leave at least one residual bit to predict. Add `--remote` in spherical refinement mode to code the last bit for distant points.

## Evaluation

```bash
python nbp_codec.py evaluate --config configs/dense.yaml \
  --root data/8iVFB --csv outputs/8ivfb.csv

python nbp_codec.py evaluate --config configs/dense.yaml \
  --root data/Owlii --q-level 1 --lossless-stage 5 --csv outputs/owlii.csv

python nbp_codec.py evaluate --config configs/ford/cartesian.yaml \
  --root data/Ford --step 1 --csv outputs/ford.csv

python nbp_codec.py evaluate --config configs/kitti/spherical.yaml \
  --root data/kitti18_att --step 1 --variant nbp-light \
  --q-level 1 --refine --csv outputs/kitti.csv
```

Use `--limit 1` for a quick check or replace `--root` with `--input frame.ply` for a single frame. Lossless evaluation compares the original and decoded coordinate sets.

- `payload_bpp` counts the occupancy, density and residual streams, including their internal framing. This follows the experimental rate accounting.
- `file_bpp` counts every byte of the standalone file, including the header, stream lengths, checksum and any counts above the density model's three classes. Both rates divide by the input point count.
- `encode_s` and `decode_s` include geometry processing and GPU synchronization. They exclude PLY I/O, quality measurement and the first torchac build.

For D1 and D2 PSNR, install `open3d==0.19.0` and add `--pc-error /path/to/pc_error` to an evaluation command. The evaluator estimates normals using 16 neighbours. The default peak is 2ⁿ − 1 for n-bit dense geometry and 30,000 for LiDAR. Override it with `--resolution`.

## Training

Train one dense occupancy network on ShapeNet. The preset uses 30 epochs and a batch size of eight.

```bash
python train.py --config configs/dense.yaml --component occupancy \
  --root data/pc_vox8_n100k --weights outputs/weights
```

Train each LiDAR component independently. The same commands apply to KITTI with its configuration and data root.

```bash
for component in occupancy density residual; do
  python train.py --config configs/ford/cartesian.yaml --component "$component" \
    --root data/Ford --step 1 --weights outputs/weights
done
```

Select `--variant nbp-light` to train the light residual model. For a smoke test, add `--max-steps 1 --batch-size 1 --workers 0` and use a separate output directory. Each run saves the latest state dictionary after every epoch and protects existing checkpoints from being overwritten by a new run. To evaluate trained weights, specify `--weights outputs/weights`.

## Citation

```bibtex
@article{liu2026nbp,
  author  = {Liu, Bojun and Ma, Yangzhi and Li, Li and Liu, Dong and Li, Zhu and Li, Houqiang},
  title   = {Next Bit Prediction: A Unified Lossless and Lossy Point Cloud Geometry Compression Framework},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  volume  = {48},
  number  = {5},
  pages   = {5371--5387},
  doi     = {10.1109/TPAMI.2025.3650590}
}
```

## Acknowledgements

We thank the authors of [SparsePCGC](https://github.com/NJUVISION/SparsePCGC), [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) and [torchac](https://github.com/fab-jul/torchac) for their work. See [third-party dependencies](THIRD_PARTY.md) for details.
