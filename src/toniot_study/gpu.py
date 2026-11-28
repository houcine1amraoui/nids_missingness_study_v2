"""Device detection. GPU (CUDA) is used where it helps:
  - KNN imputation (PyTorch, nan-euclidean distances on the GPU)
  - XGBoost model (device="cuda") and the PyTorch MLP model
scikit-learn models (dt, rf, hgb) have no CUDA support and always run on CPU.
"""
from __future__ import annotations

import functools


@functools.lru_cache(maxsize=None)
def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def cuda_available() -> bool:
    if not torch_available():
        return False
    import torch
    return bool(torch.cuda.is_available())


def resolve_device(device: str = "auto") -> str:
    """'auto' -> 'cuda' if a CUDA GPU is visible to PyTorch, else 'cpu'."""
    if device == "auto":
        return "cuda" if cuda_available() else "cpu"
    if device == "cuda" and not cuda_available():
        raise RuntimeError("device='cuda' requested but no CUDA GPU is available "
                           "(Colab: Runtime > Change runtime type > GPU)")
    return device


def device_info() -> dict:
    info = {"torch": torch_available(), "cuda": cuda_available()}
    if info["cuda"]:
        import torch
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    try:
        import xgboost
        info["xgboost"] = xgboost.__version__
    except Exception:
        info["xgboost"] = None
    return info
