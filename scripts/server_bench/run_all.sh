#!/bin/zsh
# Runs every condition on a fresh llama-server, R rounds, interleaved. Needs the GPU to itself.
SRV=${SRV:-~/oss/llama-srv/build/bin/llama-server}
M=${MODEL:-~/models/bench/Qwen3-1.7B-Q8_0.gguf}
TAG=${TAG:-qwen3-1.7b}
R=${R:-3}; N=${N:-4}; P=${P:-20000}
OUT=${OUTDIR:-~/oss/prefix-bench/results}/$TAG; mkdir -p $OUT
PORT=8099
start() { $SRV -m $M -ngl 99 -fa on --port $PORT "$@" > $OUT/server-$cond-$r.log 2>&1 & SPID=$!; for i in {1..120}; do curl -sf localhost:$PORT/health >/dev/null && return; sleep 1; done; echo "server failed"; tail -5 $OUT/server-$cond-$r.log; }
stop() { kill $SPID; wait $SPID 2>/dev/null; }
for r in $(seq 1 $R); do
  for cond in stock stock-kvu stock-seq ideal; do
    case $cond in
      stock)     start -np $N -c $((N*(P+1500))); mode=concurrent ;;
      stock-kvu) start -np $N -c $((N*(P+1500))) -kvu; mode=concurrent ;;
      stock-seq) start -np $N -c $((N*(P+1500))); mode=staggered ;;
      ideal)     start -np 1 -c $((P+1500)); mode=ideal ;;
    esac
    python3 ${BENCH:-~/oss/prefix-bench/bench.py} --url http://127.0.0.1:$PORT --mode $mode --n $N --prefix-tokens $P --out $OUT/$cond-$r.json > $OUT/$cond-$r.txt 2>&1
    head -1 $OUT/$cond-$r.txt
    stop
  done
done
grep -h "KV\|kv_cache.*size\|MiB" $OUT/server-*-1.log | grep -i "kv" | sort -u | head -12
