#!/bin/bash


python -m   uncertainty_thesis.classification.inference_hstoatt exp_name='clf'  data="./data/new_data" 
#srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.active_learning.create_first_set 
#srun -n 1 --gres=gpu:1 python -m uncertainty_thesis.classification.inference_hstoatt exp_name='clf' ue_type='mcdp_all_hsto' data="./data/new_data/records" dataset="ogle"