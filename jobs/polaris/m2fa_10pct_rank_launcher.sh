#!/bin/bash
# Launch one MPI-owned Polaris training rank with node-local telemetry.

set -euo pipefail

: "${PMI_RANK:?PMI_RANK is required}"
: "${PMI_SIZE:?PMI_SIZE is required}"
: "${PMI_LOCAL_RANK:?PMI_LOCAL_RANK is required}"
: "${GEOPROOF_LOCAL_WORLD_SIZE:?GEOPROOF_LOCAL_WORLD_SIZE is required}"
: "${GEOPROOF_JOB_ROOT:?GEOPROOF_JOB_ROOT is required}"

export RANK=${PMI_RANK}
export WORLD_SIZE=${PMI_SIZE}
export LOCAL_RANK=${PMI_LOCAL_RANK}
export LOCAL_WORLD_SIZE=${GEOPROOF_LOCAL_WORLD_SIZE}
export CUDA_VISIBLE_DEVICES=0,1,2,3

[[ "${RANK}" =~ ^[0-9]+$ ]]
[[ "${WORLD_SIZE}" =~ ^[1-9][0-9]*$ ]]
[[ "${LOCAL_RANK}" =~ ^[0-9]+$ ]]
test "${WORLD_SIZE}" -eq 8
test "${LOCAL_WORLD_SIZE}" -eq 4
test "${LOCAL_RANK}" -lt "${LOCAL_WORLD_SIZE}"

gpu_telemetry_pid=
node_telemetry_pid=
hostname_short=$(hostname -s)

cleanup_node_telemetry() {
  if [[ -n "${gpu_telemetry_pid}" ]]; then
    kill "${gpu_telemetry_pid}" 2>/dev/null || true
    wait "${gpu_telemetry_pid}" 2>/dev/null || true
  fi
  if [[ -n "${node_telemetry_pid}" ]]; then
    kill "${node_telemetry_pid}" 2>/dev/null || true
    wait "${node_telemetry_pid}" 2>/dev/null || true
  fi
}

if [[ "${LOCAL_RANK}" -eq 0 ]]; then
  nvidia-smi -q > "${GEOPROOF_JOB_ROOT}/nvidia-smi-before-${hostname_short}.txt"
  cat /proc/meminfo > "${GEOPROOF_JOB_ROOT}/proc-meminfo-before-${hostname_short}.txt"
  cat /proc/net/dev > "${GEOPROOF_JOB_ROOT}/proc-net-dev-before-${hostname_short}.txt"
  nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm --format=csv -l 1 \
    > "${GEOPROOF_JOB_ROOT}/gpu-telemetry-${hostname_short}.csv" &
  gpu_telemetry_pid=$!
  vmstat -w 1 > "${GEOPROOF_JOB_ROOT}/node-vmstat-${hostname_short}.txt" &
  node_telemetry_pid=$!
  trap cleanup_node_telemetry EXIT
fi

set +e
"$@"
run_status=$?
set -e

if [[ "${LOCAL_RANK}" -eq 0 ]]; then
  cleanup_node_telemetry
  trap - EXIT
  nvidia-smi -q > "${GEOPROOF_JOB_ROOT}/nvidia-smi-after-${hostname_short}.txt"
  cat /proc/meminfo > "${GEOPROOF_JOB_ROOT}/proc-meminfo-after-${hostname_short}.txt"
  cat /proc/net/dev > "${GEOPROOF_JOB_ROOT}/proc-net-dev-after-${hostname_short}.txt"
fi

exit "${run_status}"
