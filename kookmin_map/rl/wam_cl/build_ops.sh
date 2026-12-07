#!/usr/bin/env bash
# WAM 학생(HiP-AD 확장) CUDA 확장 2 개를 이 PC(3080 Ti, sm_86)·hipad venv(torch 1.13 + CUDA 11.7)용으로 빌드.
#   (sv 컨테이너) bash rl/wam_cl/build_ops.sh
#   ops/ : 저장소 setup.py 그대로(build_ext --inplace). daf_det/ : 저장소 setup.py 가 sm_90 고정이라 같은 소스·같은 매크로로 sm_86 빌드.
set -e
export CUDA_HOME=/usr/local/cuda-11.7 PATH=/usr/local/cuda-11.7/bin:$PATH TORCH_CUDA_ARCH_LIST=8.6 FORCE_CUDA=1 MAX_JOBS=8
OPS=/workspace/sv/third_party/PseudoLanguage-WAM/mmdet3d_plugin/ops
cd $OPS && python setup.py build_ext --inplace --build-temp /tmp/wam_ops_build > /tmp/wam_ops_build.log 2>&1 || { tail -30 /tmp/wam_ops_build.log; exit 1; }
cd $OPS/daf_det && python - <<'PY' > /tmp/wam_daf_build.log 2>&1 || { tail -30 /tmp/wam_daf_build.log; exit 1; }
import sys
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
sys.argv = ["setup.py", "build_ext", "--inplace", "--build-temp", "/tmp/wam_daf_build"]
nvcc = ["-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
        "-gencode=arch=compute_86,code=sm_86"]
setup(name="deformable_aggregation_det_ext",
      ext_modules=[CUDAExtension("deformable_aggregation_det_ext",
                                 ["src/deformable_aggregation_det.cpp", "src/deformable_aggregation_det_cuda.cu"],
                                 define_macros=[("WITH_CUDA", None)], extra_compile_args={"cxx": [], "nvcc": nvcc})],
      cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)})
PY
ls -la $OPS/*.so $OPS/daf_det/*.so
