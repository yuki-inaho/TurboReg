from pathlib import Path

import numpy as np
import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATA = REPO_ROOT / "demo_data"
SMOKE_SIZE = 256


@pytest.mark.smoke
def test_demo_correspondences_run_through_python_binding() -> None:
    """Run the checked-in demo correspondences through the real CUDA binding."""
    if not torch.cuda.is_available():
        pytest.skip("TurboRegGPU requires a CUDA-enabled PyTorch and GPU")

    # Keep torch imported before the extension, matching the documented API
    # usage and torch.utils.cpp_extension's loading requirements.
    try:
        import turboreg_gpu
    except ImportError:
        pytest.fail(
            "turboreg_gpu is not installed; run `pixi run install-python` first"
        )

    src_np = np.loadtxt(DEMO_DATA / "000_fpfh_kpts_src.txt")[:SMOKE_SIZE]
    dst_np = np.loadtxt(DEMO_DATA / "000_fpfh_kpts_dst.txt")[:SMOKE_SIZE]
    assert src_np.shape == (SMOKE_SIZE, 3)
    assert dst_np.shape == (SMOKE_SIZE, 3)

    src = torch.from_numpy(src_np).to(device="cuda", dtype=torch.float32)
    dst = torch.from_numpy(dst_np).to(device="cuda", dtype=torch.float32)

    estimator = turboreg_gpu.TurboRegGPU(
        SMOKE_SIZE,
        0.012,
        32,
        0.15,
        0.1,
        "IN",
    )
    transformation = estimator.run_reg(src, dst)
    torch.cuda.synchronize()

    assert isinstance(transformation, torch.Tensor)
    assert transformation.shape == (4, 4)
    assert transformation.device.type == "cpu"
    assert torch.isfinite(transformation).all().item()
