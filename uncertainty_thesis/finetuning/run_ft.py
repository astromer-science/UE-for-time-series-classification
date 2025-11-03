import tensorflow as tf
import argparse
import sys
import os

import toml
from src.metrics.r2 import custom_r2
from src.losses.rmse import  custom_rmse
from src.training.scheduler import CustomSchedule

from datetime import datetime
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ModelCheckpoint
import yaml

from tensorflow.keras.optimizers import Adam
import pandas as pd
import time

import psutil
import GPUtil

from uncertainty_thesis.steps import build_tf_data_loader, build_model
from src.models.astromer_0 import  build_input

import hydra
from omegaconf import DictConfig, OmegaConf

import numpy as np
import csv


    
@hydra.main(version_base=None, config_path=".", config_name='config_pipeline')
def finetune(opt: DictConfig) -> None:

    OmegaConf.set_struct(opt, False)
   
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt['gpu'])

    DOWNSTREAM_DATA = os.path.join(opt['data'], 
                               opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}_{}'.format(opt['subdataset'],opt['spc']))
 
    FTWEIGTHS = os.path.join(opt['pt_folder'],
                             '..',
                            opt['exp_name'],                                     
                            opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}_{}'.format(opt['subdataset'], opt['spc']))
   
    
    model_config = yaml.safe_load(open(os.path.join(opt['pt_folder'],'config.yaml'), 'r'))
    os.makedirs(FTWEIGTHS, exist_ok=True)

    # ======= MODEL ========================================
    model_config['astromer'].update({'ue_type': opt['ue_type']})

    model_config['astromer'].update({'tau_1': opt['tau_1']})
    model_config['astromer'].update({'tau_2': opt['tau_2']})
    model_config['astromer'].update({'k_centroids': opt['k_centroids']})
    
    model_config['astromer'].update({'use_cls_token': opt['use_cls_token']})


    model = build_model(model_config['astromer'])
    initial_weights = model.get_weights()  # Guarda los pesos iniciales
    model.load_weights(os.path.join( opt['pt_folder'], 'weights')).expect_partial()
    loaded_weights = model.get_weights()
    for initial, loaded in zip(initial_weights, loaded_weights):
        if not np.array_equal(initial, loaded):
            print('[INFO] Weights loaded')
            break
        else: print("Los pesos no han cambiado.")
    
    # ========== PARAMS ========================================

    data_for_csv = []
    for layer in model.layers:
        layer_name = layer.name
        trainable_count = layer.count_params() if layer.trainable else 0
        non_trainable_count = layer.count_params() if not layer.trainable else 0
        data_for_csv.append([layer_name, trainable_count, non_trainable_count])


    csv_file = os.path.join(FTWEIGTHS,  'layer_weights_info.csv')
    with open(csv_file, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Layer Name', 'Trainable Params', 'Non-Trainable Params'])
        for row in data_for_csv:
            writer.writerow(row)

    print(f"Model parameters saved to {csv_file}")
    
    with open( os.path.join(FTWEIGTHS,  'model_config_ft_updated.yaml'), 'w') as file:
        yaml.dump(model_config, file)

    # ========== DATA ========================================
    tf_data = build_tf_data_loader(DOWNSTREAM_DATA,
                                   opt['tf_data'], 
	 							    batch_size=opt['tf_data']['bs'],
                                    clf_mode=False)

    lr = opt['lr']
    if opt['scheduler']:
        print('[INFO] Using Custom Scheduler')
        lr = CustomSchedule(model_config['astromer']['head_dim'])

    model.compile(optimizer=Adam(lr, 
                     beta_1=0.9,
                     beta_2=0.98,
                     epsilon=1e-9, 
                     clipnorm=1e-4,
                     name='astromer_optimizer'))
    
    cbks = [TensorBoard(log_dir=os.path.join(FTWEIGTHS, 'tensorboard')),
            EarlyStopping(monitor='val_loss', patience=opt['patience'], verbose=1),
            ModelCheckpoint(filepath=os.path.join(FTWEIGTHS, 'weights'),
                            save_weights_only=True,
                            save_best_only=True,
                            save_freq='epoch',
                            verbose=1)]
    print(model.summary())
    start =  time.time()
    model.fit(tf_data['train'], 
              epochs=2 if opt['debug'] else opt['num_epochs'], 
              validation_data=tf_data['validation'],
              callbacks=cbks,
              batch_size=opt['tf_data']['bs'])
    elapsed = time.time() - start




    model.load_weights(os.path.join(FTWEIGTHS, 'weights')).expect_partial()

    
    y_pred_test = model.predict(tf_data['test_loader'])
    y_pred_train = model.predict(tf_data['train'])
    y_pred_val = model.predict(tf_data['validation'])
    pd.DataFrame(data={'time_sec':elapsed, 
                       'r2_test':[custom_r2(y_pred_test['magnitudes'],y_pred_test['reconstruction'],y_pred_test['probed_mask'],use_cls_token=opt['use_cls_token']).numpy()], 
                       'rmse_test':[custom_rmse(y_pred_test['magnitudes'],y_pred_test['reconstruction'],y_pred_test['probed_mask'],use_cls_token=opt['use_cls_token']).numpy()],
                       'r2_val':[custom_r2(y_pred_val['magnitudes'],y_pred_val['reconstruction'],y_pred_val['probed_mask'],use_cls_token=opt['use_cls_token']).numpy()], 
                       'rmse_val':[custom_rmse(y_pred_val['magnitudes'],y_pred_val['reconstruction'],y_pred_val['probed_mask'],use_cls_token=opt['use_cls_token']).numpy()], 
                        'r2_train':[custom_r2(y_pred_train['magnitudes'],y_pred_train['reconstruction'],y_pred_train['probed_mask'],use_cls_token=opt['use_cls_token']).numpy()], 
                        'rmse_train':[custom_rmse(y_pred_train['magnitudes'],y_pred_train['reconstruction'],y_pred_train['probed_mask'],use_cls_token=opt['use_cls_token']).numpy()]},
                        index=[0]).to_csv(os.path.join(FTWEIGTHS, 'info.csv'))



    config_yaml = OmegaConf.to_yaml(opt)
    with open(os.path.join(FTWEIGTHS, 'config.yaml'), 'w') as f:
        f.write(config_yaml)



    


if __name__ == "__main__":
    
    finetune()
