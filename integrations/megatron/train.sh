#!/usr/bin/env bash
# Launch the upstream pretrain_gpt.py on one or two nodes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=${MEGATRON_DIR:-"$here/../../Megatron-LM"}
repo=$(cd "$repo" && pwd)
git -C "$repo" apply --reverse --check "$here/hlfr.patch" || {
    echo "Run bash integrations/megatron/setup.sh first." >&2
    exit 1
}
case ${1:-} in
    e10) rho=0 ;;
    hlfr) rho=0.001 ;;
    *) echo "Usage: bash integrations/megatron/train.sh {e10|hlfr} [smoke|qwen16]" >&2; exit 2 ;;
esac
case ${2:-smoke} in
    smoke)
        topology=(--standalone --nproc-per-node 2)
        shape=(--num-layers 2 --hidden-size 256 --ffn-hidden-size 512 --num-attention-heads 4
               --num-experts 8 --expert-model-parallel-size 2 --moe-router-topk 2
               --moe-ffn-hidden-size 256 --seq-length 512 --max-position-embeddings 512
               --global-batch-size 4 --lr-warmup-iters 1)
        data=(--mock-data --tokenizer-type NullTokenizer --vocab-size 4096)
        steps=10
        ;;
    qwen16)
        : "${MASTER_ADDR:?Set the address of node 0}" "${NODE_RANK:?Set NODE_RANK to 0 or 1}"
        [[ $NODE_RANK == 0 || $NODE_RANK == 1 ]] || exit 2
        topology=(--nnodes 2 --nproc-per-node 8 --node-rank "$NODE_RANK"
                  --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29500}")
        shape=(--pipeline-model-parallel-size 4
               --pipeline-model-parallel-layout 'Et*4|t*4|t*4|t*4|t*5|t*5|t*5|t*5L'
               --num-layers 36 --hidden-size 1024 --num-attention-heads 8
               --group-query-attention --num-query-groups 4 --kv-channels 128
               --ffn-hidden-size 3072 --qk-layernorm --num-experts 64
               --moe-layer-freq '[0]*4+[1]*32' --moe-ffn-hidden-size 384
               --moe-shared-expert-intermediate-size 384 --moe-shared-expert-gate
               --expert-model-parallel-size 4 --moe-grouped-gemm --moe-router-topk 8
               --moe-router-num-groups 8 --moe-router-group-topk 4
               --moe-router-topk-scaling-factor 2.5 --use-distributed-optimizer
               --seq-length 8192 --max-position-embeddings 8192
               --global-batch-size "${GBS:-16}" --lr-warmup-iters 300)
        : "${DATA_PREFIX:?Set indexed dataset prefix}" "${TOKENIZER_DIR:?Set local tokenizer directory}"
        [[ -r "$DATA_PREFIX.bin" && -r "$DATA_PREFIX.idx" && -d "$TOKENIZER_DIR" ]] || {
            echo "Missing .bin, .idx or tokenizer directory" >&2; exit 2
        }
        data=(--data-path "$DATA_PREFIX" --split 949,50,1
              --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_DIR")
        steps=${STEPS:-1200}
        [[ $steps =~ ^[1-9][0-9]*$ && $steps -gt 300 ]] || exit 2
        ;;
    *) echo "Unknown recipe" >&2; exit 2 ;;
esac
save=()
if [[ -n ${SAVE_DIR:-} ]]; then
    save=(--save "$SAVE_DIR/${2:-smoke}/$1/seed${SEED:-1234}" --save-interval "$steps")
fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
cmd=(python -m torch.distributed.run "${topology[@]}" "$repo/pretrain_gpt.py"
     "${shape[@]}" "${data[@]}" "${save[@]}"
     --micro-batch-size 1 --train-iters "$steps" --seed "${SEED:-1234}"
     --tensor-model-parallel-size 1 --expert-tensor-parallel-size 1
     --moe-router-score-function sigmoid --moe-router-dtype fp32
     --moe-router-load-balancing-type none --moe-aux-loss-coeff 0
     --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.001
     --moe-router-gpu-bias-update-rate "$rho" --moe-token-dispatcher-type alltoall
     --bf16 --normalization RMSNorm --norm-epsilon 1e-6 --position-embedding-type rope
     --rotary-base 1000000 --swiglu --disable-bias-linear --untie-embeddings-and-output-weights
     --no-gradient-accumulation-fusion --no-bias-swiglu-fusion --no-rope-fusion
     --lr 1.57e-4 --min-lr 1.57e-4 --lr-decay-style constant --lr-decay-iters "$steps"
     --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1 --weight-decay 0.1
     --attention-dropout 0 --hidden-dropout 0 --log-interval 1 --eval-iters 0)
if [[ ${DRY_RUN:-0} == 1 ]]; then
    python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' "${cmd[@]}"
    exit 0
fi
exec "${cmd[@]}"
