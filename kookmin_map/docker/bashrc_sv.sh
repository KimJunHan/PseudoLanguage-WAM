# docker exec 로 들어온 대화형 셸에서도 ROS 2 Humble + Autoware + HiP-AD venv 를 바로 쓰도록
source /opt/ros/humble/setup.bash
source /opt/autoware/setup.bash
source ${VENV:-/opt/hipad-venv}/bin/activate
cd /workspace/sv 2>/dev/null || true
