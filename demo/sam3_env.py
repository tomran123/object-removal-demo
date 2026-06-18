"""
Environment shims required to import the local SAM3 package on CPU/OpenVINO.

SAM3's import chain pulls in ``triton`` (a CUDA-only dependency) through
``sam3.model.edt``. On a CPU/Windows box triton is not installed, so we register
a lightweight stub in ``sys.modules`` before importing SAM3 - exactly what the
sam3-segmentation notebook does. This module makes no changes to files on disk.
"""

import importlib.machinery
import sys
import types

from demo import config


def install_triton_stub() -> None:
    """Register a minimal fake ``triton`` package so SAM3 imports succeed."""
    if "triton" in sys.modules:
        return

    class _ConstExpr:
        pass

    class _DType:
        pass

    class _AttrsDescriptor:
        pass

    def _jit(*a, **kw):
        if len(a) == 1 and callable(a[0]):
            return a[0]

        def w(f):
            return f

        return w

    def _make(name):
        m = types.ModuleType(name)
        m.__path__ = []
        # Give the stub a valid spec so importlib.util.find_spec(name) works
        # (transformers probes find_spec("triton") during its import).
        m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        sys.modules[name] = m
        return m

    triton = _make("triton")
    triton.jit = _jit
    triton.cdiv = lambda a, b: (a + b - 1) // b

    tl = _make("triton.language")
    tl.constexpr = _ConstExpr
    tl.dtype = _DType
    triton.language = tl

    tb = _make("triton.backends")
    triton.backends = tb
    tbc = _make("triton.backends.compiler")
    tbc.AttrsDescriptor = _AttrsDescriptor
    tb.compiler = tbc

    tc = _make("triton.compiler")
    triton.compiler = tc
    tcc = _make("triton.compiler.compiler")
    tc.compiler = tcc

    tr = _make("triton.runtime")
    triton.runtime = tr
    _make("triton.runtime.autotuner")
    tr.autotuner = sys.modules["triton.runtime.autotuner"]
    trj = _make("triton.runtime.jit")
    tr.jit = trj


def setup_sam3_env() -> None:
    """Wire up sys.path and install the triton stub. Safe to call repeatedly."""
    config.setup_sys_path()
    install_triton_stub()
