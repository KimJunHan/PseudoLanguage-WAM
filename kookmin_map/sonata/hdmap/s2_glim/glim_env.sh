# sv 컨테이너 안에서 GLIM(sv-glim 이미지에서 꺼낸 런타임 glim_rt/) 을 쓰기 위한 환경.  source 해서 쓴다.
#   호스트 NVIDIA 라이브러리가 2026-11-20 자동 업그레이드되어 재부팅 전까지 새 컨테이너는 GPU 를 못 받으므로,
#   GPU 를 이미 쥔 sv 컨테이너에서 실행한다 (재부팅 후에는 sv-glim 이미지를 --gpus 로 직접 써도 됨).
RT=/workspace/sv/sonata/hdmap/s2_glim/glim_rt
export LD_LIBRARY_PATH=$RT/usr/local/lib:$RT/usr/lib/x86_64-linux-gnu:$RT/usr/local/cuda/lib64:$RT/root/ros2_ws/install/glim/lib:$RT/root/ros2_ws/install/glim_ext/lib:$RT/root/ros2_ws/install/glim_ros/lib:$LD_LIBRARY_PATH
export AMENT_PREFIX_PATH=$RT/root/ros2_ws/install/glim_ros:$RT/root/ros2_ws/install/glim_ext:$RT/root/ros2_ws/install/glim:$AMENT_PREFIX_PATH
export GLIM_ROSBAG=$RT/root/ros2_ws/install/glim_ros/lib/glim_ros/glim_rosbag
export GLIM_OFFLINE_VIEWER=$RT/root/ros2_ws/install/glim_ros/lib/glim_ros/offline_viewer
