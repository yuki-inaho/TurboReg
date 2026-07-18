<div align="center">

 <img src="./assets/title.png" alt="TurboReg Title" width="100%" />

---

  <a href="https://arxiv.org/pdf/2507.01439" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/Paper-TurboReg-blue?logo=gitbook" alt="Paper PDF">
  </a>
  <a href="https://arxiv.org/abs/2507.01439">
    <img src="https://img.shields.io/badge/arXiv-2507.01439-b31b1b?logo=arxiv" alt="arXiv">
  </a>
  <a href="https://www.bilibili.com/video/BV1atbSzJEdv?t=158.1">
    <img src="https://img.shields.io/badge/Bilibili-TurboReg-ff69b4?logo=bilibili&logoColor=white)" alt="arXiv">
  </a>


  <a href="https://laka-3dv.github.io/">Shaocheng Yan</a> &nbsp;
  <a href="https://shipc-ai.github.io/">Pengcheng Shi</a><sup>†</sup> &nbsp;
  <a href="https://ericzzj1989.github.io/">Zhenjun Zhao</a> &nbsp;
  Kaixin Wang &nbsp;
  Kuang Cao &nbsp;
  Ji Wu &nbsp;
  <a href="https://ljy-rs.github.io/web/">Jiayuan Li</a><sup>†</sup>

<p align="center">
  <a href="https://arxiv.org/abs/2507.01439">
    <!-- <img src="./assets/pipeline.png" alt="Teaser" width=70%> -->
    <img src="./assets/pipeline2.svg" alt="Teaser" width=70%>
  </a>
  <br>
  <em>A highly efficient and robust estimator for point cloud registration (PCR), supporting both CPU and GPU platforms.</em>
</p>



</div>




## 🌀 Overview


**TurboReg** is a highly efficient and robust estimator for point cloud registration (PCR), supporting both **CPU** and **GPU** platforms. It achieves **60+ FPS** while maintaining state-of-the-art registration recall.

**Highlights**
* State-of-the-art performance on 3DMatch and KITTI datasets
* Efficient runtime (60+ FPS)
* Learning-free, parameter-friendly design


Here's a general comparison of TurboReg with existing methods:

<div align="center">


### Comparison with Existing Methods

| **Method Name** | **Venue (Year)** | **Performance (Recall)** | **CPU Efficiency** | **GPU Efficiency** |
|------------------|------------------|:------------------------:|:------------------:|:------------------:|
| SC2-PCR          | CVPR 2022        | ✅                        | ❌                  | ✅                  |
| MAC              | CVPR 2023        | ✅                        | ❌                  | ❌                  |
| FastMAC          | CVPR 2024        | ❌                        | ✅                  | ✅                  |
| **TurboReg**  🎖  | **ICCV 2025**    | ✅                        | ✅                 | ✅             (60+FPS)     |


</div>


---

## 📦 Installation

### Python API

> Note: The Python API of TurboReg is implemented in C++ and exposed via PyBind11, offering C++-level performance within Python.

#### Pixi (recommended)

The repository includes a `pixi.toml` with Python 3.11, CUDA 11.8-compatible PyTorch, Eigen, and the demo dependencies. Install the environment and build the Python extension with:

```bash
pixi install
pixi run install-python
pixi run verify-import
pixi run smoke-test
```

`pixi run verify-import` should print `cuda_available True` on a machine with a compatible NVIDIA driver. The Python extension itself is compiled as a C++ extension and does not require `nvcc`; the host CUDA toolkit is only needed for the optional CMake C++ build.

`pixi run smoke-test` runs the pytest smoke test against the checked-in `demo_data/` correspondence files.

To build the C++ library and demo from the same environment:

```bash
pixi run build-cpp
```

The default CMake task targets compute capability 8.9 (RTX 4090); edit the `CMAKE_CUDA_ARCHITECTURES` value in `pixi.toml` for another GPU.

Create a Python virtual environment and install PyTorch (with CUDA support):

```bash
# Python Enviroment
git clone https://github.com/Laka-3DV/TurboReg.git
cd TurboReg

conda create -n turboreg python=3.11
conda activate turboreg

pip install open3d tyro

# Install PyTorch (select the appropriate version for your CUDA setup from https://pytorch.org/)
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
````
Install TurboReg by running (the pixi workflow above is the reproducible repository setup):

```bash
cd bindings
pip install .
cd ..
```

You can try TurboReg with just a few lines of code:


```python
import numpy as np
import torch
import turboreg_gpu  # NOTE: torch must be imported before turboreg_gpu

# Load input correspondences
kpts_src = torch.from_numpy(np.loadtxt('demo_data/000_fpfh_kpts_src.txt')).cuda().float()
kpts_dst = torch.from_numpy(np.loadtxt('demo_data/000_fpfh_kpts_dst.txt')).cuda().float()

# Initialize TurboReg with specific parameters:
reger = turboreg_gpu.TurboRegGPU(
    6000,      # max_N: Maximum number of correspondences
    0.012,     # tau_length_consis: \tau (consistency threshold for feature length/distance)
    2000,      # num_pivot: Number of pivot points, K_1
    0.15,      # radiu_nms: Radius for avoiding the instability of the solution
    0.1,       # tau_inlier: Threshold for inlier points. NOTE: just for post-refinement (REF@PointDSC/SC2PCR/MAC)
    "IN"       # eval_metric: MetricType (e.g., "IN" for Inlier Number, or "MAE" / "MSE")
)

# Run registration
trans = reger.run_reg(kpts_src, kpts_dst)
```

### Sequential registration with VGGT initial poses

`demo_py/sequential_vggt_registration.py` refines camera-frame masked RGB-D point clouds sequentially. It uses per-frame poses from the VGGT chunk-alignment workflow as initial transforms, constructs reciprocal nearest-neighbor correspondences between adjacent frames, and passes those correspondences to TurboRegGPU. RANSAC and loop closure are not used.

```bash
pixi run install-python
pixi run python demo_py/sequential_vggt_registration.py \
  --session-dir /path/to/standardized/session \
  --vggt-alignment-dir /path/to/vggt/initial/alignment \
  --output-dir /path/to/output
```

The default guard requires at least 128 reciprocal correspondences, at least 1% correspondence-RMSE improvement, and a correction within 30 mm / 3 degrees. Rejected edges fall back to the VGGT relative pose so that one weak registration does not corrupt all following frames. Outputs include frame-wise aligned PLY files, a fused 5 mm PLY, corrected camera-to-global poses in CSV/JSON, camera-to-global and global-to-camera arrays in NPZ, and a JSON summary with edge decisions and trajectory-linearity metrics.

This workflow is appropriate when acquisition is sequential and approximately linear with no revisits. It still accumulates relative-transform error: without loop closure there is no independent constraint on the final endpoint. Use known robot motion, an endpoint reference, or a global line/axis prior when absolute long-range trajectory accuracy matters.

### Full-frame RGB-D fusion with VGGT initial poses

`demo_py/fuse_unmasked_vggt_rgbd.py` creates color point clouds from every valid pixel of RGB and RGB-aligned depth, without applying a foreground mask. It normalizes the first VGGT `camera_to_global` pose to the origin, transforms each camera-frame cloud into that coordinate frame, and fuses the result with a voxel grid.

```bash
pixi run python demo_py/fuse_unmasked_vggt_rgbd.py \
  --session-dir /path/to/standardized/session \
  --vggt-pose-npz /path/to/vggt_initial_pose_alignment.npz \
  --output-dir /path/to/output \
  --max-frames 10 \
  --voxel-size-m 0.0025
```

The inputs must provide `rgb/`, RGB-aligned `mapped_depth_dense/`, and `camera_parameters/rgb_camera_param.yaml`. The output directory contains one fused binary PLY, the normalized poses used for the fusion, and a JSON summary. Use `--max-frames 2` as a quick real-data smoke test before increasing the frame count.

Multiple corrected scene outputs can be combined into one 2.5 mm voxel PLY with bounded batch memory. This assumes that every scene's first VGGT camera represents the same physical coordinate frame.

```bash
pixi run python demo_py/merge_corrected_scenes.py \
  --registration-output-dir /path/to/scene-1/output \
  --registration-output-dir /path/to/scene-2/output \
  --output-ply /path/to/all_scenes_voxel_0025m.ply \
  --voxel-size-m 0.0025 \
  --max-clouds 100
```

To run the demo:

```bash
cd ./demo_py
python o3d_fpfh.py
```


### C++ Build Instructions

#### 🔧 Dependencies

* CMake ≥ 3.24
* LibTorch (No independent installation required; use directly within your Python virtual environment (i.e., turboreg))

> GPU version uses **LibTorch** from the Python virtual environment.
> For CPU version, you can refer to [`./turboreg_cpu/`](./turboreg_cpu/) (TBD).


```bash
mkdir build_ && cd build_ 
cmake .. -DCMAKE_PREFIX_PATH=`python -c "import torch; print(torch.utils.cmake_prefix_path)"`
make -j8

# Run C++ demo
./demo_cpp/demo_corr_fpfh
```

---

## 🧪 Experiment Reproduction

Download the processed 3DMatch correspondences from [MAC++](https://github.com/zhangxy0517/MAC-PLUS-PLUS?tab=readme-ov-file#datasets). Expected folder structure:

```sh
DIR_3DMATCH_FPFH_FCGF
.
├── 3DMatch
│   ├── all_fcgf
│       ├── 7-scenes-redkitchen
│       └── ...
│   └── all_fpfh
│       ├── 7-scenes-redkitchen
│       └── ...
```

Then, run the folloing script 

```python
# For 3DMatch + FPFH
python -m demo_py.exp_3dmatch --desc fpfh --dataname 3DMatch --dir_dataset "DIR_3DMATCH_FPFH_FCGF" --max_N 7000 --tau_length_consis 0.012 --num_pivot 2000 --radiu_nms 0.15 --tau_inlier 0.1 --metric_str "IN"

# For 3DMatch + FCGF
python -m demo_py.exp_3dmatch --desc fcgf --dataname 3DMatch --dir_dataset "DIR_3DMATCH_FPFH_FCGF" --max_N 6000 --tau_length_consis 0.012 --num_pivot 2000 --radiu_nms 0.10 --tau_inlier 0.1 --metric_str "MAE"
```


## 📈 Registration Performance (RR ↑, RE ↓, TE ↓, FPS ↑)


<div align="center">

| Dataset   | Descriptor | RR (%) | RE (°) | TE (cm) | FPS   |
| --------- | ---------- | ------ | ------ | ------- | ----- |
| 3DMatch   | FPFH       | 84.10  | 2.19   | 6.81    | 52.87 |
| 3DMatch   | FCGF       | 93.59  | 2.04   | 6.42    | 64.55 |
| 3DMatch   | Predator   | 94.89  | 2.07   | 6.04    | 63.31 |
| 3DLoMatch | FPFH       | 40.99  | 3.85   | 10.16   | 62.31 |
| 3DLoMatch | FCGF       | 59.74  | 3.76   | 10.40   | 61.43 |
| 3DLoMatch | Predator   | 73.07  | 3.28   | 9.53    | 67.68 |
| KITTI     | FPFH       | 98.56  | 0.47   | 8.96    | 68.93 |
| KITTI     | FCGF       | 98.38  | 0.40   | 8.12    | 67.81 |

</div>

## 📖 Citation

If you find this code useful for your work or use it in your project, please consider citing:
```
@article{yan2025turboreg,
  title={TurboReg: TurboClique for Robust and Efficient Point Cloud Registration},
  author={Yan, Shaocheng and Shi, Pengcheng and Zhao, Zhenjun and Wang, Kaixin and Cao, Kuang and Wu, Ji and Li, Jiayuan},
  journal={arXiv preprint arXiv:2507.01439},
  year={2025}
}
```

## 🙏 Acknowledgements

TurboReg builds upon several excellent open-source works:

* [XuyangBai/PointDSC](https://github.com/XuyangBai/PointDSC)
* [ZhiChen902/SC2-PCR](https://github.com/ZhiChen902/SC2-PCR)
* [zhangxy0517/3D-Registration-with-Maximal-Cliques](https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques)
