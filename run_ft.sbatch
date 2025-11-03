#!/bin/bash

#SBATCH -p gpu_requeue      # Partition name
#SBATCH --ntasks=1

#SBATCH -c 30
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1       # Request to allocate one GPU for this job
#SBATCH -o ./outputs/output_%j.txt      # File to which STDOUT will be written, including job ID
#SBATCH -e ./errors/errors_%j.txt      # File to which STDERR will be written, including job ID
#SBATCH  -t 1-00:00       # Time limit in the format hh:mm:ss
#SBATCH --mem=60000   #12000


# --- Set up software environment ---
module load python
module load cudnn/8.9.2.26_cuda12-fasrc01
source activate astromer        # Load python module (change to match your python version)

export TF_ENABLE_ONEDNN_OPTS=0
TF_GPU_ALLOCATOR=cuda_malloc_async

CUDNN_PATH=$(dirname $(python -c "import nvidia.cudnn;print(nvidia.cudnn.__file__)"))
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib/:$CUDNN_PATH/lib


# Loop through the folds 0 to 9 (assuming your folds are numbered from 0 to 9)
for fold in 4
do
for spc in  {198,396,594,792,990,1188,1386,1584,1782,1980,2178} 
do
    # Execute the command with the current fold
    #echo "Running fold: $fold"
    srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.finetuning.run_ft pt_folder="./weights_1/macho_1" data="./data/records_ACL_lc" exp_name="FT_ACL_lc" tau_1=8  tau_2=30 ue_type="h_sto_att" subdataset="alcock" fold=$fold  spc=$spc use_cls_token="true"
    srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.classification.run_clf pt_folder="./weights_1/macho_1"  data="./data/records_ACL_lc"  astromer_unfrozen="true" exp_name="CLF_ACL_lc" exp_name_ft="FT_ACL_lc" spc=$spc subdataset="alcock" fold=$fold  clf="mlp_simple" use_cls_token="true"
    srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.active_learning.select_instances pt_folder="./weights_1/macho_1" data="./data/records_ACL_lc" spc=$spc subdataset="alcock" fold=$fold  exp_name="CLF_ACL_lc" exp_name_ft="FT_ACL_lc" query_strategy="lc" num_samples="198" use_cls_token="true"
    srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.active_learning.create_set --pt-folder="./weights_1" --fold=$fold  --spc=$spc --dist=198 --ue="lc"
done
done