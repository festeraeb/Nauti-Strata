#!/bin/bash
# <container> disk guard for <bench-unit> (transient): <container> free < 8 GB -> stop the job and its servers. Records to results/FAILURES-raw.txt.
J=<job-dir>; S=<path>
sleep 10
while systemctl is-active -q <bench-unit>; do
  av=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  if [ "$av" -lt 8 ]; then echo "DISKGUARD $(date -u +%T): <container> free ${av} GB < 8; job stopped" | tee -a $J/results/FAILURES-raw.txt
    systemctl stop <bench-unit> <bench-unit>; env -i HOME=$S/home PATH=/usr/bin:/bin $S<path> launch --stop >/dev/null 2>&1; exit 0; fi
  sleep 10
done
