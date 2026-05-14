# run_qwen_2-7b_math.sh

set -x

# 1. 创建属于你的伪装目录
export MY_CUDA_LIB=~/.local/cuda_compat_lib
mkdir -p $MY_CUDA_LIB

# 2. 保险起见，我们把 .so 和 .so.1 都链接过去，分别满足 Linker 和 Python assert 的需求
ln -sf /usr/local/cuda/compat/lib.real/libcuda.so.1 $MY_CUDA_LIB/libcuda.so.1
ln -sf /usr/local/cuda/compat/lib.real/libcuda.so.1 $MY_CUDA_LIB/libcuda.so

# 3. 关键绝杀：使用 Triton 源码中的 VIP 环境变量
export TRITON_LIBCUDA_PATH=$MY_CUDA_LIB

# 4. 保留 LD_LIBRARY_PATH，因为 vLLM 或 PyTorch 的其他非 Triton 部分可能依然需要它
# export LD_LIBRARY_PATH=$MY_CUDA_LIB:$LD_LIBRARY_PATH

# export CUDA_VISIBLE_DEVICES=4,5,6,7
train_path=/projects/bfwr/yliu80/datasets/dapo_aime/train.parquet
test_path=/projects/bfwr/yliu80/datasets/dapo_aime/test.parquet
# test_path_2=/projects/bfwr/yliu80/datasets/numinamath/test.parquet

# optimizer hyperparameters
optimizer='sgd'
lr=5e-3
momentum=0.9

train_files="['$train_path']"
test_files="['$test_path']"

    # actor_rollout_ref.rollout.max_num_batched_tokens=8192 \

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=64 \
    data.max_prompt_length=1024 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=Qwen/Qwen3-1.7B\
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo_subnetwork' \
    trainer.experiment_name='grpo_sgd_lr5e-3_momentum0.9_qwen3_17b' \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=5 \
    trainer.default_local_dir=/projects/bfwr/yliu80/optimizers_for_rl/checkpoints/grpo_sgd_lr5e-3_momentum0.9_qwen3_17b \
    trainer.total_epochs=2 $@