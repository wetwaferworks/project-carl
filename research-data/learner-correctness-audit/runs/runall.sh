#!/bin/bash
BIN=/tmp/m8_learner_audit/bin_ref
CK=/workspace/doom-ai-exp/project-marine-m8/Baseline-A-ep35-weights.gnck
cd /workspace/doom-ai-exp/project-marine-m8
for mode in d30 d120; do for lr in 0.0 0.00025 0.0005 0.001 0.0025; do
  d=/tmp/m8_learner_audit/runs/${mode}_lr${lr}
  rm -rf $d; mkdir -p $d
  $BIN --headless --m7-all --sensory-all --threads 2 --episodes 2 --load-weights $CK --save-dir $d --dream-mode $mode --dream-lr $lr --dream-archive-rejected 8 > $d/log.txt 2>&1 &
 done; wait; done
echo ALLDONE
