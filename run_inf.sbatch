#!/bin/bash
#SBATCH -p seas_gpu      # Partition name
#SBATCH --ntasks=1

#SBATCH -c 60
#SBATCH --gres=gpu:1  # Request to allocate one GPU for this job
#SBATCH -o ./outputs/output_%j.txt      # File to which STDOUT will be written, including job ID
#SBATCH -e ./errors/errors_%j.txt      # File to which STDERR will be written, including job ID
#SBATCH  -t 1-00:00       # Time limit in the format hh:mm:ss
#SBATCH --mem=80GB  #12000


# --- Set up software environment ---
module load python/3.10.9-fasrc01
source activate astromer        # Load python module (change to match your python version)

CUDNN_PATH=$(dirname $(python -c "import nvidia.cudnn;print(nvidia.cudnn.__file__)"))
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib/:$CUDNN_PATH/lib

#srun -n 1 --gres=gpu:1 python -m presentation.fastromer.classification.run_clf pt_folder="weights/macho_1" fold="0" astromer_unfrozen="false" exp_name="classification_frozen" data="./data/records/records" subdataset="atlas"

srun -n 1 --gres=gpu:1 python -m presentation.uncertainty.inference_hstoatt exp_name='clf_dp' ue_type='mcdp_all_hsto' data="./data/new_data/records" 
#srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.active_learning.create_first_set 
#srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.classification.inference_hstoatt exp_name='clf' ue_type='mcdp_all_hsto' data="./data/new_data/records" dataset="ogle"