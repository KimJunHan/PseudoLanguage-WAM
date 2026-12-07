#!/bin/bash
# CycloneDDS 용 커널 버퍼 설정을 영구 저장 + 즉시 적용.   사용: sudo bash docker/install_sysctl.sh
set -e
cat > /etc/sysctl.d/10-cyclone-max.conf <<'CONF'
net.core.rmem_max=2147483647
net.ipv4.ipfrag_time=3
net.ipv4.ipfrag_high_thresh=134217728
CONF
sysctl -p /etc/sysctl.d/10-cyclone-max.conf
