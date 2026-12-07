#!/bin/bash
# Figure 4 of the paper, from the Figure 3 shards: per shard and method, 9 bottom-K ablations and 30 reweighting
# strengths (5 methods x 39 runs x 8 shards = 1560 runs of 128 seeds; each run takes minutes to an hour on 4 cores, so
# dispatch them to a cluster in practice), then the plot.
#   bash mdp/figure4.sh <figure 3 out dir> <out dir>
set -euo pipefail
F3=${1:?usage: bash mdp/figure4.sh <figure 3 out dir> <out dir>}
OUT=${2:?usage: bash mdp/figure4.sh <figure 3 out dir> <out dir>}
METHODS="adjoint direct hessonly if tracin"
KS="1 2 4 8 16 32 64 128 256"
ALPHAS=$(python -c "print(' '.join(f'{0.05 * i:.2f}' for i in range(1, 31)))")
for LO in 1 129 257 385 513 641 769 897; do
    HI=$((LO + 127))
    PICKS=$(ls "$F3/seeds_${LO}_${HI}"/paired_validation_*n128seeds*.json | head -1)
    C="$OUT/chunk_seeds_${LO}_${HI}"
    for M in $METHODS; do
        for K in $KS; do
            python -m mdp.run intervene --picks "$PICKS" --method "$M" --bottom_k "$K" --train_seed "$LO" \
                --n_seeds 128 --out "$C/variant2_perseed_${M}_bottom${K}"
        done
        for A in $ALPHAS; do
            TAG=$(python -c "print(f'{int(round($A * 100)):03d}')")
            python -m mdp.run intervene --picks "$PICKS" --method "$M" --alpha "$A" --train_seed "$LO" \
                --n_seeds 128 --out "$C/alpha/v2_perseed_${M}_alphaN${TAG}"
        done
    done
done
python -m mdp.plot_interventions --base_dir "$OUT" --out "$OUT/figure4.pdf"
