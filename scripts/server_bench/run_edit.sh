#!/bin/bash
# waits for the GPU queue, then runs edit_bench.py against llama-server for each model
while ! grep -q SEAM_DONE /root/seam.log; do sleep 10; done
SRV=/root/w/llama.cpp/build/bin/llama-server
mkdir -p /root/results
for M in Qwen3-8B-Q4_K_M Qwen3-4B-Q4_K_M; do
  $SRV -m /root/w/models/$M.gguf -c 40960 -np 1 --cache-ram 0 --cache-reuse 256 -ngl 99 --port 8099 > /root/results/edit-server-$M.log 2>&1 &
  PID=$!
  until curl -s localhost:8099/health | grep -q ok; do sleep 2; done
  OUT=/root/results/edit-$M.json python3 /root/edit_bench.py
  kill $PID; wait $PID 2>/dev/null
done
echo EDIT_DONE
