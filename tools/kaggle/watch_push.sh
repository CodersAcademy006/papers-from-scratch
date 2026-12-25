#!/bin/zsh
# queue watcher: pushes each kernel dir (in order) to the official account when a CPU slot is free.
# a push counts only if kaggle prints no "error" and the kernel then shows up RUNNING/QUEUED.
cd ~/Desktop/Project/papers-from-scratch
# ponytail: a dir is pushed only when it has a .ready file (touched after I re-run its gradcheck) and no .pushed
L=tools/kaggle/watch.log
while true; do
  for d in tools/kaggle/queue/*(N/); do
    [ -f $d/.ready ] || continue
    [ -f $d/kernel-metadata.json ] || continue
    [ -f $d/.pushed ] && continue
    id=$(python3 -c "import json;print(json.load(open('$d/kernel-metadata.json'))['id'])")
    out=$(kaggle kernels push -p $d 2>&1)
    echo "$(date +%H:%M) $d: $(echo $out | tail -1 | cut -c1-120)" >> $L
    if echo "$out" | grep -qi "error"; then break; fi   # slots full: wait, retry same order
    sleep 20; st=$(kaggle kernels status $id 2>&1 | tail -1)
    echo "$(date +%H:%M) status $id: $st" >> $L
    echo "$st" | grep -qE "RUNNING|QUEUED" && touch $d/.pushed
  done
  sleep 90
done
