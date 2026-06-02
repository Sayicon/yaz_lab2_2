"""FAZ 0 — Ortam doğrulama testleri.

Amaç: Projenin çalışması için gereken kütüphane yığınının kurulu olduğunu ve
PyTorch'un (varsa CUDA ile) sorunsuz import edildiğini garanti etmek. Bu testler
yeni bir makinede / Colab'da kurulumun eksiksiz olduğunu erken yakalar.
"""
import importlib

import pytest

# Projenin temel bağımlılıkları (import adlarıyla).
REQUIRED_MODULES = [
    "torch",
    "numpy",
    "pandas",
    "sklearn",
    "scipy",
    "matplotlib",
    "seaborn",
    "networkx",
    "pyts",          # PAA + SAX
    "Levenshtein",   # python-Levenshtein
    "hydra",         # hydra-core
    "omegaconf",
    "yaml",          # pyyaml
]


@pytest.mark.parametrize("module_name", REQUIRED_MODULES)
def test_required_module_importable(module_name):
    """Her temel bağımlılık import edilebilmeli (eksikse kurulum yapılmamış)."""
    importlib.import_module(module_name)


def test_torch_has_version():
    import torch

    assert torch.__version__, "torch sürüm bilgisi yok — kurulum bozuk olabilir."


def test_cuda_availability_is_queryable():
    """CUDA zorunlu değil; ama torch.cuda.is_available() temiz bir bool döndürmeli.

    Lokal CPU ortamı da, Colab T4 GPU ortamı da bu testi geçer.
    """
    import torch

    avail = torch.cuda.is_available()
    assert isinstance(avail, bool)


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _cuda_available(), reason="CUDA yok (CPU ortamı) — GPU testi atlanır.")
def test_cuda_basic_tensor_op():
    """CUDA varsa, GPU üzerinde temel bir tensör işlemi gerçekten çalışmalı."""
    import torch

    x = torch.tensor([1.0, 2.0, 3.0], device="cuda")
    assert torch.isclose((x + x).sum(), torch.tensor(12.0, device="cuda"))
