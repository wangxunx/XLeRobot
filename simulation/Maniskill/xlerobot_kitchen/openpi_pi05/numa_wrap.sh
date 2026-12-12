#!/usr/bin/env bash
# Bind a torchrun rank (and its data-loader workers) to the NUMA node of its GPU.
# With kernel.numa_balancing=1 on this host, unbound GPU processes get their queues stalled
# for 10-30 s at a time when several GPUs work concurrently; bound memory is not scanned.
set -e
IFS=',' read -ra G <<< "${HIP_VISIBLE_DEVICES:?}"
HIP=${G[${LOCAL_RANK:?}]}
# HIP index -> NUMA node (via PCI bus, measured with tools/gpu_pick.py + /sys/bus/pci/.../numa_node)
declare -A NODE=([0]=1 [1]=0 [2]=3 [3]=2 [4]=5 [5]=4 [6]=7 [7]=6)
N=${NODE[$HIP]}
echo "[numa_wrap] rank $LOCAL_RANK HIP $HIP -> NUMA node $N (${NUMA_POLICY:-preferred})" >&2
if [ "${NUMA_POLICY:-preferred}" = "membind" ]; then
  exec numactl --cpunodebind=$N --membind=$N "$@"
else
  exec numactl --cpunodebind=$N --preferred=$N "$@"
fi
