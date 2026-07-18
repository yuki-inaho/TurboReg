import glob
import os
import os.path as osp

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

ROOT_DIR = os.path.join(osp.dirname(osp.abspath(__file__)), "..")

include_dirs = [
    osp.join(ROOT_DIR, "./turboreg/include")
]

eigen_include_dir = os.environ.get("EIGEN3_INCLUDE_DIR")
if not eigen_include_dir:
    pixi_eigen_include_dir = osp.join(
        os.environ.get("CONDA_PREFIX", ""), "include", "eigen3"
    )
    eigen_include_dir = (
        pixi_eigen_include_dir
        if osp.isdir(pixi_eigen_include_dir)
        else "/usr/include/eigen3"
    )
if eigen_include_dir:
    include_dirs.append(eigen_include_dir)

sources = sorted(glob.glob(osp.join(ROOT_DIR, "turboreg", "src", "*.cpp")))
sources.append(osp.join(ROOT_DIR, "bindings", "pybinding.cpp"))

# TurboReg executes CUDA operators through LibTorch, but it has no custom .cu
# kernels. A CppExtension therefore avoids requiring nvcc at Python-extension
# build time; runtime registration still requires a CUDA-enabled PyTorch.
ext_modules = [
    CppExtension(
        name="turboreg_gpu",
        sources=sources,
        include_dirs=include_dirs,
        extra_compile_args={"cxx": ["-O2", "-std=c++17"]},
    )
]

setup(
    name="turboreg_gpu",
    version="1.0.0",
    author="Shaocheng Yan",
    author_email="shaochengyan@whu.edu.cn",
    description="Python bindings for TurboReg using PyTorch and pybind11",
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},  
    # PyTorch is managed by pixi for this repository and must already be
    # installed when the extension is compiled.
    install_requires=["torch>=2.4,<2.7"],
)
