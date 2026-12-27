<h1 align="center">Next Bit Prediction: A Unified Lossless and Lossy Point Cloud Geometry Compression Framework</h1>

<p align="center">
  Bojun Liu · Yangzhi Ma · Li Li · Dong Liu · Zhu Li · Houqiang Li
</p>

<h3 align="center">IEEE TPAMI 2026</h3>

<h4 align="center">
  <a href="https://ieeexplore.ieee.org/abstract/document/11328862/">Paper</a> ·
  <a href="ERRATA.md">Table I correction</a> ·
  <a href="https://huggingface.co/liubj01/NBP">Hugging Face</a> ·
  <a href="#pretrained-models">Download instructions</a> ·
  <a href="#rate-control">OPE stages and PCR</a>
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

Build [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine#installation) separately in the activated environment. Use a CUDA toolkit matching PyTorch and a compatible C++ compiler. We tested a locally modified build of 0.5.4. The exact build steps for upstream sources may depend on the toolchain.

From a compatible MinkowskiEngine source directory, use the project's OpenBLAS build command.

```bash
python setup.py install --blas_include_dirs="${CONDA_PREFIX}/include" --blas=openblas
```

Return to the NBP directory to check the installation. [torchac](https://github.com/fab-jul/torchac) builds its C++ extension with Ninja on first use.

```bash
export OMP_NUM_THREADS=4
python -c "import torch, MinkowskiEngine, torchac"
python -m unittest discover -s tests -v
```

The CPU tests use synthetic point sets and small networks. They do not require downloaded weights or datasets. The commands below use CUDA by default.

## Pretrained models

[Download the checkpoints from Hugging Face](https://huggingface.co/liubj01/NBP). Each file is a PyTorch state dictionary. **A dense run needs one file. A LiDAR run needs three.** The models below share weights across rate points.

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and choose the download for your experiment.

```bash
# Dense, both 8iVFB and Owlii
hf download liubj01/NBP dense/occupancy.pth --local-dir weights

# Ford Cartesian, full NBP
hf download liubj01/NBP ford/cartesian/occupancy.pth ford/cartesian/density.pth \
  ford/cartesian/residual_k9_c64.pth --local-dir weights

# KITTI spherical, NBP-light
hf download liubj01/NBP kitti/spherical/occupancy.pth kitti/spherical/density.pth \
  kitti/spherical/residual_k9.pth --local-dir weights
```

For every preset and variant, download the complete set (1.07 GB) and verify it from the repository root.

```bash
hf download liubj01/NBP --include '*.pth' --local-dir weights
sha256sum -c weights.sha256
```

Set `--weights` to the directory containing the model folders. The default is `weights/`.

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

#### Dense point clouds · OPE stages

Figure 3 illustrates OPE in 2D with four stages. In 3D, each level has **eight stages**, one per child octant (Section IV-B). One checkpoint covers all rates.

- `--q-level Q` selects a level counting from the finest (Q = 1). Q = 0 codes the whole frame losslessly.
- `--lossless-stage S` codes the first S stages of the selected level losslessly. For the remaining 8 − S stages, probability-based coordinate pruning (PCP) uses predicted probabilities and the transmitted occupancy counts to select children. **S = 0 predicts all eight stages.**
- Coarser levels are lossless. Finer levels use prediction for all eight stages. The decoder reads these settings directly from the bitstream.

| Settings | How OPE reconstructs the frame |
| --- | --- |
| `--q-level 0` (default) | All eight stages at every level are lossless |
| `--q-level 1 --lossless-stage 8` | Same lossless result |
| `--q-level 1 --lossless-stage 5` | At the finest level, code five stages and predict three |
| `--q-level 1 --lossless-stage 0` | Predict all eight stages at the finest level |
| `--q-level 2 --lossless-stage 1` | Code one stage at the penultimate level, predict the other seven and the entire finest level |

The original dense evaluation scripts use the following stage counts. Each sweep includes the lossless point and 14 lossy points.

| Sweep | Q = 1 | Q = 2 | Q = 3 |
| --- | --- | --- | --- |
| `8ivfb` | 7 through 0 | 4, 2, 1, 0 | 2, 1 |
| `owlii` | 7 through 0 | 4, 2, 1 | 2, 1, 0 |

#### LiDAR · probability-based coordinate refinement (PCR)

LiDAR uses lossless OPE for the coarse grid. Use Cartesian coordinates with `--q-level 0` and PCR off for lossless XYZ. For spherical geometry, `--q-level Q` drops Q low bits before coding. The **same three checkpoints** support both reconstruction modes.

| Mode | Example | Reconstruction |
| --- | --- | --- |
| PCR on | `--q-level 1 --refine` | Predict the last retained residual bit and use its probability to refine the coordinates |
| PCR off (default) | `--q-level 2 --no-refine` | Code all retained bits and reconstruct at the cell centre |

To compare the same number of coded residual levels, pair PCR on at Q with PCR off at Q + 1. Quantization precedes deduplication and density coding, so the two bitrates can differ. The KITTI comparison in Fig. 15 uses Q = 0–4 with PCR and 1–5 without it. Ford uses 0–5 and 1–6, respectively. The optional `--remote` flag sends the last bit for distant points in spherical refinement mode and is off in these comparisons.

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

### Evaluate a range of rates

Use `--sweep` in place of the individual rate controls. Each command loads the models once and writes one CSV row per frame and setting. The PCR sweep runs both modes for each pair.

```bash
python nbp_codec.py evaluate --config configs/dense.yaml \
  --root data/8iVFB --sweep 8ivfb --csv outputs/8ivfb-rates.csv

python nbp_codec.py evaluate --config configs/dense.yaml \
  --root data/Owlii --sweep owlii --csv outputs/owlii-rates.csv

python nbp_codec.py evaluate --config configs/kitti/spherical.yaml \
  --root data/kitti18_att --step 1 --sweep pcr --csv outputs/kitti-pcr.csv
```

### Metrics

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

If you use NBP in your research, please cite our [TPAMI 2026 paper](https://ieeexplore.ieee.org/abstract/document/11328862/).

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

If your work also uses the Space-to-Channel (S2C) context model, please cite our [TIP 2026 paper](https://ieeexplore.ieee.org/abstract/document/11578175/).

```bibtex
@article{liu2026s2c,
  author  = {Liu, Bojun and Ma, Yangzhi and Luo, Ao and Li, Li and Liu, Dong},
  title   = {Voxel-Based Point Cloud Geometry Compression With Space-to-Channel Context},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026},
  volume  = {35},
  pages   = {7105--7118},
  doi     = {10.1109/TIP.2026.3703758}
}
```

## Acknowledgements

We thank the authors of [SparsePCGC](https://github.com/NJUVISION/SparsePCGC), [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) and [torchac](https://github.com/fab-jul/torchac) for their work. See [third-party dependencies](THIRD_PARTY.md) for details.
