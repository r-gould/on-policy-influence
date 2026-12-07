#!/bin/bash
# Figure 3 of the paper: 8 shards of 128 seeds (each about 15 h on 8 CPU cores; run them in parallel where you can),
# merged into the 1024-seed file and plotted.
#   bash mdp/figure3.sh <out dir>
set -euo pipefail
OUT=${1:?usage: bash mdp/figure3.sh <out dir>}
SHARDS=()
for LO in 1 129 257 385 513 641 769 897; do
    D="$OUT/seeds_${LO}_$((LO + 127))"
    python -m mdp.run validate --train_seed "$LO" --n_seeds 128 --out "$D"
    SHARDS+=("$(ls "$D"/paired_validation_*n128seeds*.json | head -1)")
done
python -m mdp.merge_shards "$OUT/paired_validation_n1024.json" "${SHARDS[@]}"
python -m mdp.plot_validation --paired_json "$OUT/paired_validation_n1024.json" --out "$OUT/figure3.pdf"
