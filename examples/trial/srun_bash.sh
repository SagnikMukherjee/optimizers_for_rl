srun --account=bfwr-dtai-gh \
     --partition=ghx4-interactive \
     --nodes=1 \
     --gpus-per-node=4 \
     --cpus-per-task=16 \
     --mem=100g \
     --time=01:00:00 \
     --pty /bin/bash