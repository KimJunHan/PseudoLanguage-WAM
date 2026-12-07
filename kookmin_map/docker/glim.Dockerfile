# GLIM + glim_ext(GNSS 제약 모듈) 이미지. 2단계 LiDAR SLAM 용.
#   docker build -t sv-glim:humble -f docker/glim.Dockerfile docker/
FROM koide3/glim_ros2:humble_cuda12.2
SHELL ["/bin/bash", "-c"]
# 캠퍼스 망은 평문 HTTP 를 가로채므로 HTTPS 미러
RUN sed -i 's#http://archive.ubuntu.com/ubuntu/#https://mirror.kakao.com/ubuntu/#; s#http://security.ubuntu.com/ubuntu/#https://mirror.kakao.com/ubuntu/#' /etc/apt/sources.list \
 && apt-get update && apt-get install -y --no-install-recommends git libgeographic-dev && rm -rf /var/lib/apt/lists/*
RUN cd /root/ros2_ws/src && git clone --depth 1 https://github.com/koide3/glim_ext.git \
 && cd /root/ros2_ws && source /opt/ros/humble/setup.bash && source install/setup.bash \
 && colcon build --packages-select glim_ext --cmake-args -DCMAKE_BUILD_TYPE=Release -DENABLE_GNSS=ON -DENABLE_FLATEARTHER=ON -DENABLE_IMUVAL=ON -DENABLE_VELSUPP=OFF -DENABLE_IMUPRED=OFF -DENABLE_GRAVITY=OFF -DENABLE_DESKEWING=ON 2>&1 | tail -n 30 \
 && ls install/glim_ext/lib | head -20
# mcap bag 읽기 (rosbag2 mcap 스토리지 플러그인)
RUN sed -i 's#http://packages.ros.org/ros2/ubuntu#https://repo.ros2.org/ubuntu/main#' /etc/apt/sources.list.d/ros2.list \
 && mkdir -p /etc/apt/disabled && mv /etc/apt/sources.list.d/koide3-*.list /etc/apt/disabled/ \
 && apt-get update && apt-get install -y --no-install-recommends ros-humble-rosbag2-storage-mcap && rm -rf /var/lib/apt/lists/*
