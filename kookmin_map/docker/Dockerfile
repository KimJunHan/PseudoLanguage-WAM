# HiP-AD + Autoware Universe (ROS 2 Humble) + CARLA 0.9.15 client
#
# 구성
# - base: Autoware 공식 이미지 (Ubuntu 22.04, ROS 2 Humble, /opt/autoware 에 universe 빌드 포함)
# - HiP-AD: py3.10 venv (--system-site-packages → rclpy 사용 가능), torch 1.13.0+cu117 / mmcv-full 1.7.1
#           (HiP-AD README 공식 버전). 확장 컴파일용 CUDA 11.7 toolkit 을 /usr/local/cuda-11.7 에 별도 설치
# - CARLA client: gezp/carla_ros 0.9.15 py3.10 wheel (autoware_carla_interface 요구사항)
#
# 빌드 (GPU 불필요, flash-attn 컴파일 때문에 30~60분):
#   docker build -t sv-hipad-aw:humble -f docker/Dockerfile docker/
# 실행 (CARLA 서버는 호스트/다른 컨테이너, --net=host):
#   docker run --gpus all --net=host -it \
#     -v $HOME/hipad_ckpts:/opt/HiP-AD/ckpts -v $PWD:/workspace/sv sv-hipad-aw:humble
ARG AW_TAG=universe-devel-cuda-20260420-amd64
FROM ghcr.io/autowarefoundation/autoware:${AW_TAG}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive
ARG HIPAD_COMMIT=9610ed83a89145433fe77da04a0077b42013994c
# 3080 Ti/3090 = 8.6. 다른 GPU 면 build-arg 로 변경
ARG TORCH_CUDA_ARCH_LIST="8.6"
ARG MAX_JOBS=8

# --- CUDA 11.7 toolkit (torch 1.13+cu117 확장 컴파일용; base 의 CUDA 12 와 공존) ---
RUN if ! grep -rqs "developer.download.nvidia.com/compute/cuda" /etc/apt/sources.list /etc/apt/sources.list.d/; then \
      wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
      && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb; fi \
 && apt-get update && apt-get install -y --no-install-recommends \
      git wget python3-venv python3-pip \
      cuda-nvcc-11-7 cuda-cudart-dev-11-7 cuda-libraries-dev-11-7 \
 && rm -rf /var/lib/apt/lists/*
ENV CUDA11_HOME=/usr/local/cuda-11.7

# --- CARLA 0.9.15 python (system py3.10 → autoware_carla_interface 와 venv 양쪽에서 사용) ---
RUN pip3 install --no-cache-dir \
      https://github.com/gezp/carla_ros/releases/download/carla-0.9.15-ubuntu-22.04/carla-0.9.15-cp310-cp310-linux_x86_64.whl

# --- HiP-AD venv ---
ENV VENV=/opt/hipad-venv HIPAD_ROOT=/opt/HiP-AD
RUN python3 -m venv --system-site-packages $VENV \
 && $VENV/bin/pip install --no-cache-dir -U pip wheel "setuptools<70" ninja packaging \
 && $VENV/bin/pip install --no-cache-dir torch==1.13.0+cu117 torchvision==0.14.0+cu117 \
      --extra-index-url https://download.pytorch.org/whl/cu117 \
 && $VENV/bin/pip install --no-cache-dir mmcv-full==1.7.1 \
      -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html

RUN git clone https://github.com/nullmax-vision/HiP-AD.git $HIPAD_ROOT \
 && cd $HIPAD_ROOT && git checkout $HIPAD_COMMIT \
 && sed -i 's#^project_dir = .*#project_dir = "/opt/HiP-AD"#' projects/configs/hipad_b2d_stage*.py \
 && mkdir -p ckpts data/kmeans

# requirements.txt 그대로 + 예외: pandas 1.1.5 는 py3.10 wheel 없음 → 1.3.5,
# mmcv/flash-attn 은 별도 설치, mmseg/IPython 은 requirements 에 없지만 plugin 이 import
RUN cd $HIPAD_ROOT \
 && grep -vE "^(flash-attn|mmcv-full|pandas)" requirements.txt > /tmp/req.txt \
 && printf "pandas==1.3.5\nmmsegmentation==0.30.0\nipython<8.13\ncython\n" >> /tmp/req.txt \
 && $VENV/bin/pip install --no-cache-dir -r /tmp/req.txt

# mmdet3d 1.0.0rc6:
#  - setup.py 가 빌드 시 torch 를 import → --no-build-isolation (venv 의 torch/numpy 사용)
#  - numba==0.53.0 을 하드 핀하는데 py3.10 wheel 이 없음 → py3.10 호환 numba 를 먼저 깔고
#    --no-deps 로 설치 (나머지 런타임 deps 는 requirements.txt 에서 이미 충족)
#  - CUDA 11.7 로 자체 CUDA ops 컴파일 (nvcc + venv torch 필요)
RUN cd $HIPAD_ROOT \
 && $VENV/bin/pip install --no-cache-dir "numba==0.56.4" plyfile trimesh \
 && CUDA_HOME=$CUDA11_HOME PATH=$CUDA11_HOME/bin:$PATH FORCE_CUDA=1 \
      $VENV/bin/pip install --no-cache-dir --no-build-isolation --no-deps mmdet3d==1.0.0rc6

ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
RUN cd $HIPAD_ROOT/projects/mmdet3d_plugin/ops \
 && CUDA_HOME=$CUDA11_HOME PATH=$CUDA11_HOME/bin:$PATH FORCE_CUDA=1 $VENV/bin/python setup.py develop

# torch 1.13 용 flash-attn prebuilt wheel 없음 → 소스 빌드 (sm80 코드가 sm86 에서 동작)
RUN CUDA_HOME=$CUDA11_HOME PATH=$CUDA11_HOME/bin:$PATH MAX_JOBS=$MAX_JOBS \
      FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=80 \
      $VENV/bin/pip install --no-cache-dir --no-build-isolation flash-attn==2.7.0.post2

# mmdet3d 1.0.0rc6 는 mmcv<=1.7.0 을 assert 하지만 HiP-AD 공식 버전은 mmcv-full 1.7.1.
# 1.7.0↔1.7.1 은 패치 릴리스로 ABI 호환 → 상한만 1.7.1 로 완화 (flash-attn 뒤 레이어라 캐시 보존)
RUN sed -i "s/mmcv_maximum_version = '1.7.0'/mmcv_maximum_version = '1.7.1'/" \
      $VENV/lib/python3.10/site-packages/mmdet3d/__init__.py

# --- rviz2 오버레이 플러그인 (autoware.rviz 의 planning/overlay 플러그인이 librviz_2d_overlay_plugins.so 에 의존) ---
# 학내 캡티브 포털이 http 를 가로채므로 ROS apt 저장소는 https(repo.ros2.org)로 받는다.
RUN echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros2-archive-keyring.gpg] https://repo.ros2.org/ubuntu/main jammy main" \
      > /etc/apt/sources.list.d/ros2-https.list \
 && apt-get update -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/ros2-https.list -o Dir::Etc::sourceparts=- \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ros-humble-rviz-2d-overlay-plugins ros-humble-rviz-2d-overlay-msgs \
 && rm -rf /var/lib/apt/lists/*

COPY make_anchors.py entrypoint.sh bashrc_sv.sh /opt/sv/
RUN chmod +x /opt/sv/entrypoint.sh \
 && echo "source /opt/sv/bashrc_sv.sh" >> /root/.bashrc
WORKDIR /workspace/sv
ENTRYPOINT ["/opt/sv/entrypoint.sh"]
CMD ["/bin/bash"]
