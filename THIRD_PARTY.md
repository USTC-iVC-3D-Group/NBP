# Third-party dependencies

NBP uses [PyTorch](https://github.com/pytorch/pytorch) and
[MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) for sparse neural networks,
[torchac](https://github.com/fab-jul/torchac) for arithmetic coding,
[NumPy](https://github.com/numpy/numpy) for geometry processing,
[PyYAML](https://github.com/yaml/pyyaml) for configuration,
[plyfile](https://github.com/dranjan/python-plyfile) for PLY files and
[h5py](https://github.com/h5py/h5py) for training data.

Optional D1/D2 evaluation uses [Open3D](https://github.com/isl-org/Open3D) for normals
and a user-supplied MPEG point cloud distortion metric executable.

These dependencies are installed separately and retain their respective licenses.
The repository does not distribute datasets, MPEG executables, or third-party source archives.
See the [paper](https://ieeexplore.ieee.org/abstract/document/11328862/) for the methods,
datasets and evaluation protocols used in the experiments.
