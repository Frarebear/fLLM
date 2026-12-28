#!/bin/bash
set -u
cd /opt/data/cache/scratch/wave/helper-gpu || exit 1
cargo test --locked --release -p fllm-engine --lib --no-run 2>&1 | grep -E "Executable|error" | head -2
BIN=$(ls -t /opt/data/cache/scratch/wave/target-helper-gpu/release/build/fllm-engine/*/out/fllm_engine-* 2>/dev/null | head -1)
[ -z "$BIN" ] && BIN=$(ls -t /opt/data/cache/scratch/wave/target-helper-gpu/release/deps/fllm_engine-* 2>/dev/null | grep -v '\.' | head -1)
echo "BIN=$BIN"
fails=0
for i in $(seq 1 20); do
  out=$($BIN expert_helper gpu_expert_cache:: 2>&1 | grep -E "^test result" | head -1)
  echo "run $i: $out"
  echo "$out" | grep -q " 0 failed" || fails=$((fails+1))
done
echo "FAILURES=$fails"
