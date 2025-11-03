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

from presentation.fastromer.steps import build_tf_data_loader, build_model
from src.models.astromer_0 import  build_input

import hydra
from omegaconf import DictConfig, OmegaConf


def save_model_and_encoder_details_to_csv(model, file_path):
    layers_data = []

    def process_layer(layer, parent_name=''):
        # Constructs a full layer name that reflects its hierarchy within the model
        layer_full_name = parent_name + '.' + layer.name if parent_name else layer.name
        
        # Check if layer has weights and gather its details
        if hasattr(layer, 'get_weights') and layer.get_weights():
            num_weights = sum([w.size for w in layer.get_weights()])
            status = 'Trainable' if layer.trainable else 'Frozen'
            layer_type = layer.__class__.__name__
            layers_data.append([layer_full_name, layer_type, status, num_weights])

        # If the layer is a model itself (e.g., your encoder), recurse into its layers
        if isinstance(layer, tf.keras.Model):
            for sublayer in layer.layers:
                process_layer(sublayer, layer_full_name)

    # Process each top-level layer in the model
    for layer in model.layers:
        process_layer(layer)

    # Once all layers have been processed, save the details to a CSV file
    df = pd.DataFrame(layers_data, columns=['Layer Full Name', 'Layer Type', 'Status', 'Number of Weights'])
    df.to_csv(file_path, index=False)

def gpu_usage():
    gpus = GPUtil.getGPUs()
    if gpus:
        gpu = gpus[0]  # Assuming a single GPU
        gpu_load = gpu.load*100
        gpu_memory_megabytes = gpu.memoryUsed  # Memory usage in megabytes
        print(f"GPU Load: {gpu_load}%, GPU Memory Used: {gpu_memory_megabytes} MB")
        return gpu_memory_megabytes

    
@hydra.main(version_base=None, config_path=".", config_name='config_pipeline')
def finetune(opt: DictConfig) -> None:
    OmegaConf.set_struct(opt, False)
   
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt['gpu'])

    DOWNSTREAM_DATA = os.path.join(opt['data'], 
                               opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}'.format(opt['subdataset']))
 
    FTWEIGTHS = os.path.join(opt['pt_folder'],
                             '..',
                            opt['exp_name'],                                     
                            opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}'.format(opt['subdataset']))
   
    
    model_config = yaml.safe_load(open(os.path.join(opt['pt_folder'],'config.yaml'), 'r'))
    os.makedirs(FTWEIGTHS, exist_ok=True)

    # ======= MODEL ========================================
    model_config['astromer'].update({'LoRA': opt['LoRA']})
    model_config['astromer'].update({'init_weights': opt['init_weights']})
    model = build_model(model_config['astromer'])
    if opt['load_pretrained_weights']: 
        model.load_weights(os.path.join( opt['pt_folder'], 'weights')).expect_partial()
    print('[INFO] Weights loaded')
    
    save_model_and_encoder_details_to_csv(model, os.path.join(FTWEIGTHS,  'layer_weights_info.csv'))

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
                     name='astromer_optimizer'))
    
    cbks = [TensorBoard(log_dir=os.path.join(FTWEIGTHS, 'tensorboard')),
            EarlyStopping(monitor='val_loss', patience=opt['patience'], verbose=1),
            ModelCheckpoint(filepath=os.path.join(FTWEIGTHS, 'weights'),
                            save_weights_only=True,
                            save_best_only=True,
                            save_freq='epoch',
                            verbose=1)]
    print(model.summary())
    start = time.time()
    cpu_before = psutil.cpu_percent(interval=None)
    print("GPU usage before training:")
    before_gpu =gpu_usage()
    memory_before = psutil.virtual_memory().used
    model.fit(tf_data['train'], 
              epochs=2 if opt['debug'] else opt['num_epochs'], 
              validation_data=tf_data['validation'],
              callbacks=cbks)
    elapsed = time.time() - start
    cpu_after = psutil.cpu_percent(interval=None)
    after_gpu =gpu_usage()
    memory_after = psutil.virtual_memory().used
    cpu_used = cpu_after - cpu_before
    memory_used = memory_after - memory_before
    memory_used = memory_used / 1024**2



    model.load_weights(os.path.join(FTWEIGTHS, 'weights')).expect_partial()

    
    y_pred_test = model.predict(tf_data['test_loader'])
    y_pred_train = model.predict(tf_data['train'])
    y_pred_val = model.predict(tf_data['validation'])
    pd.DataFrame(data={'time_sec':elapsed, 
                       'r2_test':[custom_r2(y_pred_test['magnitudes'],y_pred_test['reconstruction'],y_pred_test['probed_mask']).numpy()], 
                       'rmse_test':[custom_rmse(y_pred_test['magnitudes'],y_pred_test['reconstruction'],y_pred_test['probed_mask']).numpy()],
                       'r2_val':[custom_r2(y_pred_val['magnitudes'],y_pred_val['reconstruction'],y_pred_val['probed_mask']).numpy()], 
                       'rmse_val':[custom_rmse(y_pred_val['magnitudes'],y_pred_val['reconstruction'],y_pred_val['probed_mask']).numpy()], 
                        'r2_train':[custom_r2(y_pred_train['magnitudes'],y_pred_train['reconstruction'],y_pred_train['probed_mask']).numpy()], 
                        'rmse_train':[custom_rmse(y_pred_train['magnitudes'],y_pred_train['reconstruction'],y_pred_train['probed_mask']).numpy()],
                        'memory_mb':memory_used, 'cpu_used':cpu_used, 'gpu_before_gb':before_gpu/1024, 'gpu_after_gb':after_gpu/1024},
                        index=[0]).to_csv(os.path.join(FTWEIGTHS, 'info.csv'))



    config_yaml = OmegaConf.to_yaml(opt)
    with open(os.path.join(FTWEIGTHS, 'config.yaml'), 'w') as f:
        f.write(config_yaml)



    


if __name__ == "__main__":
    
    finetune()
