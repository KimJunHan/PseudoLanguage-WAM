# 수정(2026-11-11): 결정적 순전파 deformable_aggregation 확장 빌드(원본 ops/setup.py 와 같은 nvcc 매크로, sm_90).
#   원본 .so·build/·egg-info 를 건드리지 않도록 이 디렉터리 안에서만 build_ext --inplace 한다(develop/install 금지).
#   사용: cd mmdet3d_plugin/ops/daf_det && MAX_JOBS=4 python setup.py build_ext --inplace --build-temp ./build_tmp
import os
import sys
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

_PFX = os.path.dirname(os.path.dirname(sys.executable))  # conda env (원본 빌드처럼 targets/x86_64-linux/include)
_INC = [os.path.join(_PFX, "targets", "x86_64-linux", "include")]
_LIB = [os.path.join(_PFX, "targets", "x86_64-linux", "lib")]
nvcc = ["-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
        "-gencode=arch=compute_90,code=sm_90"]
setup(
    name="deformable_aggregation_det_ext",
    ext_modules=[CUDAExtension("deformable_aggregation_det_ext",
                               ["src/deformable_aggregation_det.cpp", "src/deformable_aggregation_det_cuda.cu"],
                               define_macros=[("WITH_CUDA", None)], include_dirs=_INC, library_dirs=_LIB,
                               extra_compile_args={"cxx": [], "nvcc": nvcc})],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)
