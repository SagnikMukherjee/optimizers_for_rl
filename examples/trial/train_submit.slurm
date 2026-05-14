#!/bin/bash
#SBATCH --job-name=rl-instability-adam-lr1e-6-length3072-17B
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=6
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --output=/u/yliu80/optimizers_for_rl/logs/%x_%j.out
#SBATCH --partition=ghx4
#SBATCH --account=bfwr-dtai-gh
#SBATCH --gpu-bind=verbose,closest
#SBATCH --mail-type=all
#SBATCH --mail-user=yuxing6@illinois.edu

# apptainer shell --nv --bind /projects:/projects /sw/user/NGC_containers/gh200-verl0.5-vllm0.10.0.sif
# cd /u/yliu80/optimizers_for_rl
# pip install --user -e .
# cd /u/yliu80

# export NCCL_DEBUG=INFO

# bash /u/yliu80/optimizers_for_rl/examples/trial/dapo_training.sh

# 1. (可选) 如果你修改了 Verl/Optimizers 代码，在容器内执行一次重新安装
# 注意：使用 bash -c "..." 可以让多个命令在同一个容器会话里按顺序执行
# srun apptainer exec --nv --bind /projects:/projects /sw/user/NGC_containers/gh200-verl0.5-vllm0.10.0.sif \
#     bash -c "cd /u/yliu80/optimizers_for_rl && pip install --user -e ."

# 2. 核心执行步骤：把你的训练脚本放进容器中运行！
export NCCL_DEBUG=INFO
srun apptainer exec --nv --bind /projects:/projects /sw/user/NGC_containers/gh200-verl0.5-vllm0.10.0.sif \
    bash /u/yliu80/optimizers_for_rl/examples/trial/dapo_training.sh

exit