# first start a new GPU task
bash optimizers_for_rl/examples/trial/srun_bash.sh

# then start apptainer and build the image
apptainer shell --nv --bind /projects:/projects /sw/user/NGC_containers/gh200-verl0.5-vllm0.10.0.sif




# then we build verl, possibly omitable (it is omittable)
# Apptainer> cd ~/optimizers_for_rl
# Apptainer> pip install --user -e .