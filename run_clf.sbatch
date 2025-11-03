apt-get -y install dvipng texlive-latex-extra texlive-fonts-recommended cm-super#!/bin/bash

#SBATCH -p gpu_requeue      # Partition name

#SBATCH -c 30
#SBATCH --gres=gpu:1     # Request to allocate one GPU for this job  nvidia_a100-sxm4-80gb:1 
#SBATCH -o ./outputs/output_%j.txt      # File to which STDOUT will be written, including job ID
#SBATCH -e ./errors/errors_%j.txt      # File to which STDERR will be written, including job ID
#SBATCH  -t 1-00:00       # Time limit in the format hh:mm:ss
#SBATCH --mem=80000


# --- Set up software environment ---
module load python
module load cudnn/8.9.2.26_cuda12-fasrc01
source activate astromer        # Load python module (change to match your python version)


CUDNN_PATH=$(dirname $(python -c "import nvidia.cudnn;print(nvidia.cudnn.__file__)"))
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib/:$CUDNN_PATH/libtrue
#srun -n 1 --gres=gpu:1 python -m presentation.fastromer.classification.run_clf pt_folder="weights/macho_1" fold="0" astromer_unfrozen="false" exp_name="classification_frozen" data="./data/records/records" subdataset="atlas"
for fold in {0..2}
do
    # Execute the command with the current fold
    echo "Running fold: $fold"
    #srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.finetuning.run_ft pt_folder="./weights_2/macho_1" data="./data/records" exp_name="FT_hstoatt_clftok" tau_1=8  tau_2=30 ue_type="h_sto_att" subdataset="alcock" fold="$fold" spc=1 use_cls_token="true"
    srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.classification.run_clf pt_folder="./weights_2/macho_1" data="./data/records"  exp_name_ft="FT_hstoatt_clftok" astromer_unfrozen="true" exp_name="CLF_hstoatt_clftok_mlp_complex_normalize_2" subdataset="alcock" fold="$fold" clf="mlp_simple" spc=500 use_cls_token="true" scheduler="true"
    #srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.classification.run_clf pt_folder="weights/macho_1"  astromer_unfrozen="true" exp_name="h_sto_8_30_classification_unfrozen" exp_name_ft="h_sto_finetuning_8_30"  data="./data/records/records" subdataset="ogle" fold="$fold" 

done