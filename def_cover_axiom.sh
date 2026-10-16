#!/bin/bash --login
#SBATCH -p gpuA    # The L40S GPUs. See above for all available GPU partition names.
#SBATCH -G 2       # 1 GPU
#SBATCH -t 4-0     # Job will run for at most 1 day
#SBATCH -n 16       # (or --ntasks=) Optional number of cores. The amount of host RAM
                   # available to your job is affected by this setting.

echo "Job is using $SLURM_GPUS GPU(s) with ID(s) $CUDA_VISIBLE_DEVICES and $SLURM_NTASKS CPU core(s)"

# Get the CUDA software libraries and applications 
module purge
module load libs/cuda/12.8.1

conda activate ontology
python filter_def_cover_axiom.py --model qwen3
python filter_def_cover_axiom.py --model phi4
python filter_def_cover_axiom.py --model phi3
# python filter_def_cover_axiom.py --model gemma4
