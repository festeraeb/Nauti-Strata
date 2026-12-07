#!/bin/bash
# job-wide sampler: card0 VRAM and GTT used, bytes, every 2 s while <bench-unit> runs
J=<job-dir>; D=/sys/class/drm/card0/device
echo "# utc vram_used gtt_used (bytes); vram_total $(cat $D/mem_info_vram_total) gtt_total $(cat $D/mem_info_gtt_total)" >> $J/results/gpu-mem.txt
while systemctl is-active -q <bench-unit>; do echo "$(date -u +%FT%T) $(cat $D/mem_info_vram_used) $(cat $D/mem_info_gtt_used)" >> $J/results/gpu-mem.txt; sleep 2; done
