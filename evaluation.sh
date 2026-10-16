#!/bin/bash --login
#SBATCH -p gpuL    # The L40S GPUs. See above for all available GPU partition names.
#SBATCH -G 1       # 1 GPU
#SBATCH -t 4-0     # Job will run for at most 1 day
#SBATCH -n 8       # (or --ntasks=) Optional number of cores. The amount of host RAM
                   # available to your job is affected by this setting.

echo "Job is using $SLURM_GPUS GPU(s) with ID(s) $CUDA_VISIBLE_DEVICES and $SLURM_NTASKS CPU core(s)"

# Get the CUDA software libraries and applications 
module purge
module load libs/cuda/12.8.1

conda activate ontology

python test.py --model_name gemma4
python test.py --model_name Qwen3
python test.py --model_name Phi4

