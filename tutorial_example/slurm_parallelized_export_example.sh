#!/bin/bash
# 
#SBATCH --job-name=export-parallel
#SBATCH --partition=<partition>
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=18G
#SBATCH --array=1-N <-------- change to number of directories in <top_dir>
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

j=$((SLURM_ARRAY_TASK_ID))


top_dir='/path/to/results' # <-------- change to directory of results
out_dir='/path/to/output' # <-------- change to desired output directory

input_directory=$(ls -1 "${top_dir}" | sed -n "${j}p")

foldkit export -i "$top_dir/$input_directory" -o "$out_dir/$input_directory" --delete --overwrite  # <-------- change to desired flags