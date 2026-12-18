"""Builds eka_vllm_fast._C (the DF11 CUDA kernels) when torch + nvcc are available; otherwise installs the pure-Python
package and the kernels are JIT-compiled from the shipped csrc/ on first use.
Install into the vLLM environment without build isolation so the extension matches vLLM's torch:
    TORCH_CUDA_ARCH_LIST="9.0" pip install --no-build-isolation .
"""
import os

from setuptools import setup

ext_modules, cmdclass = [], {}
if os.environ.get("EKA_FAST_NO_BUILD", "0") != "1":
    try:
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension

        ext_modules = [CUDAExtension(
            name="eka_vllm_fast._C",
            sources=[
                "eka_vllm_fast/csrc/df11.cu",
                "eka_vllm_fast/csrc/dense_wgmma.cu",
                "eka_vllm_fast/csrc/bindings.cpp",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            },
        )]
        cmdclass = {"build_ext": BuildExtension}
    except Exception as e:                       # no torch / CUDA toolkit: JIT fallback at run time
        print("eka_vllm_fast: not building the CUDA extension (%r); kernels will be JIT-compiled" % (e,))

setup(ext_modules=ext_modules, cmdclass=cmdclass)
