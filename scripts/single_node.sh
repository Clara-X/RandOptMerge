#!/bin/bash
#SBATCH --job-name=RandOpt
#SBATCH --output=logs/RandOpt_%j.out
#SBATCH --error=logs/RandOpt_%j.err
#SBATCH -p A100
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem=64G

# 加载所需模块
module load cuda/12.9.1              # 根据可用版本选择，也可用 cuda/13.0
module load Anaconda3/2025.06

source /opt/Software/Anaconda3/etc/profile.d/conda.sh
conda activate randopt

nvidia-smi

TP=1
GPUS_PER_NODE=4
MODEL="allenai/Olmo-3-7B-Instruct"
DATASET="countdown"
TRAIN_DATA_PATH="data/countdown/countdown.json"
TEST_DATA_PATH="data/countdown/countdown.json"

TRAIN_SAMPLES=200
TEST_SAMPLES=""
PRECISION="bfloat16"
MAX_TOKENS="1024"
POPULATION_SIZE=5000
TOP_K_RATIOS="0.04,0.01,0.05,0.1"
SIGMA_VALUES="0.0005,0.001,0.002"
NOISE_SHAPES="low_rank" #dense,low_rank
NOISE_RANKS="4,8,16"
NOISE_SEED_POLICY="legacy" #paramwise
NOISE_TARGET="2d"
EVAL_ENSEMBLE="false"
EVAL_TOP_SINGLE=10
EXPERIMENT_DIR="randopt-experiment-paper"
SEED=42
HF_TOKEN="${HF_TOKEN:-}"
RESUME_DIR="/data2/group_王翔/xjh/projects/RO/randopt-experiment-paper/countdown_20260428_100001"

NUM_ENGINES=$((GPUS_PER_NODE / TP))
(( GPUS_PER_NODE % TP == 0 )) || { echo "GPUS_PER_NODE must be divisible by TP"; exit 1; }

echo "=== Single node: GPUs=${GPUS_PER_NODE}, TP=${TP}, engines=${NUM_ENGINES} ==="

CMD="python3 randopt.py"
CMD="$CMD --dataset $DATASET --model_name $MODEL --num_engines $NUM_ENGINES --tp $TP"
CMD="$CMD --train_data_path $TRAIN_DATA_PATH --test_data_path $TEST_DATA_PATH --train_samples $TRAIN_SAMPLES"
CMD="$CMD --population_size $POPULATION_SIZE --sigma_values $SIGMA_VALUES"
CMD="$CMD --noise_shapes $NOISE_SHAPES --noise_ranks $NOISE_RANKS"
CMD="$CMD --noise_seed_policy $NOISE_SEED_POLICY --noise_target $NOISE_TARGET"
CMD="$CMD --eval_ensemble $EVAL_ENSEMBLE --eval_top_single $EVAL_TOP_SINGLE"
CMD="$CMD --precision $PRECISION --max_tokens $MAX_TOKENS --global_seed $SEED --experiment_dir $EXPERIMENT_DIR"
[[ -n "$TOP_K_RATIOS" ]] && CMD="$CMD --top_k_ratios $TOP_K_RATIOS"
[[ -n "$TEST_SAMPLES" ]] && CMD="$CMD --test_samples $TEST_SAMPLES"
[[ -n "$RESUME_DIR" ]] && CMD="$CMD --resume_dir $RESUME_DIR"

srun --cpu-bind=none -ul bash -c "
    cd /data2/group_王翔/xjh/projects/RO/
    export TRITON_CACHE_DIR=/data1/group_王翔/xjh/RO2/triton_cache_\$SLURM_JOB_ID
    export TORCH_COMPILE_CACHE_DIR=/data1/group_王翔/xjh/RO2/torch_compile_cache_\$SLURM_JOB_ID
    export VLLM_TORCH_COMPILE_CACHE_DIR=/data1/group_王翔/xjh/RO2/vllm_torch_cache_\$SLURM_JOB_ID
    mkdir -p \$TRITON_CACHE_DIR \$TORCH_COMPILE_CACHE_DIR \$VLLM_TORCH_COMPILE_CACHE_DIR

    export HF_HOME=/backup/group_王翔/xjh/huggingface
    mkdir -p \$HF_HOME
    export HF_TOKEN=$HF_TOKEN

    export CUDA_VISIBLE_DEVICES=\$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -n $GPUS_PER_NODE | awk -F, '{print \$1}' | tr -d ' ' | paste -sd,)
    echo \"Auto-selected free GPUs: \$CUDA_VISIBLE_DEVICES\"
    export VLLM_NO_USAGE_STATS=1
    export VLLM_DISABLE_COMPILE_SAMPLER=1
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export RAY_DEDUP_LOGS=1
    export RAY_LOG_TO_STDERR=0
    export VLLM_LOGGING_LEVEL=WARNING
    export VLLM_CONFIGURE_LOGGING=0
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1

    $CMD
"
