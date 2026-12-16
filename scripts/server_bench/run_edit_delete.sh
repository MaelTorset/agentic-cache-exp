#!/bin/bash
while ! grep -q LL_DONE /root/ll.log; do sleep 10; done
SRV=/root/w/llama.cpp/build/bin/llama-server
for M in Qwen3-8B-Q4_K_M Qwen3-4B-Q4_K_M; do
  $SRV -m /root/w/models/$M.gguf -c 40960 -np 1 --cache-ram 0 --cache-reuse 256 -ngl 99 --port 8099 > /root/results/editdel-server-$M.log 2>&1 &
  PID=$!
  until curl -s localhost:8099/health | grep -q ok; do sleep 2; done
  MODE=delete ROUNDS=3 OUT=/root/results/editdel-$M.json python3 /root/edit_bench.py
  kill $PID; wait $PID 2>/dev/null
done
echo EDITDEL_DONE
