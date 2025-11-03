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
import pickle
import csv
import psutil
import GPUtil

from uncertainty_thesis.steps import build_tf_data_loader, build_model
from src.models.astromer_0 import  build_input

import hydra
from omegaconf import DictConfig, OmegaConf

from tensorflow.keras import Model
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from tensorflow.keras.layers   import Dense, Conv1D, Flatten, RNN, LSTM, LayerNormalization
from tensorflow.keras import Model
from src.layers.custom_rnn import NormedLSTMCell, build_zero_init_state 

def lstm_att_clf(inp_placeholder, embedding,  num_cls):
    ssize = 256
    init_states = build_zero_init_state(embedding, ssize)
    print(inp_placeholder)
    m = embedding*(1.-inp_placeholder['mask_in']) 
    embedding = tf.math.divide_no_nan(embedding-tf.expand_dims(tf.reduce_mean(embedding, 1),1), tf.expand_dims(tf.math.reduce_std(embedding, 1), 1))
    embedding = RNN(NormedLSTMCell(units=ssize),return_sequences=False)(embedding, initial_state=init_states, mask=m)
    embedding = tf.keras.layers.Dropout(.2)(embedding)
    y_pred = Dense(num_cls, name='output_layer')(embedding)
    y_pred = tf.reshape(y_pred, [-1, num_cls])
    classifier = Model(inputs=inp_placeholder, outputs=y_pred, name='lstm_att')

    return classifier
    
@hydra.main(version_base=None, config_path=".", config_name='config_pipeline')
def classify(opt: DictConfig) -> None:
    OmegaConf.set_struct(opt, False)
   
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt['gpu'])

    DOWNSTREAM_DATA = os.path.join(opt['data'], 
                               opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}_{}'.format(opt['subdataset'], opt['spc']))
 
    print(DOWNSTREAM_DATA)
    FTWEIGTHS = os.path.join(opt['pt_folder'],
                             '..',
                            opt['exp_name_ft'],                                     
                            opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}_{}'.format(opt['subdataset'], opt['spc']))


    CLFWEIGTHS = os.path.join(opt['pt_folder'],
                             '..',
                            opt['exp_name'],                                     
                            opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}_{}'.format(opt['subdataset'], opt['spc']))
    
    print(CLFWEIGTHS)
    model_config = yaml.safe_load(open(os.path.join(opt['pt_folder'],'config.yaml'), 'r'))
    
    model_config_ft = yaml.safe_load(open(os.path.join(FTWEIGTHS,'config.yaml'), 'r'))

    os.makedirs(CLFWEIGTHS, exist_ok=True)
    print(model_config)
    # ======= MODEL ========================================
    
    model_config['astromer'].update({'ue_type': model_config_ft['ue_type']})
    model_config['astromer'].update({'tau_1': model_config_ft['tau_1']})
    model_config['astromer'].update({'tau_2': model_config_ft['tau_2']})
    model_config['astromer'].update({'k_centroids': model_config_ft['k_centroids']})

    model = build_model(model_config['astromer'])
    model.load_weights(os.path.join(FTWEIGTHS, 'weights')).expect_partial()
    print('[INFO] Weights loaded')
    

    # ========== DATA ========================================
    tf_data = build_tf_data_loader(DOWNSTREAM_DATA,
                                   opt['tf_data'], 
	 							    batch_size=opt['tf_data']['bs'],
                                    clf_mode=True)

    lr = opt['lr']
    if opt['scheduler']:
        print('[INFO] Using Custom Scheduler')
        lr = CustomSchedule(model_config['astromer']['head_dim'])
    
    num_cls = pd.read_csv(os.path.join(DOWNSTREAM_DATA,
                                        'objects.csv')).shape[0]

    inp_placeholder = build_input(opt['tf_data']['window_size'])
    encoder = model.get_layer('encoder')
    encoder.trainable = opt['astromer_unfrozen']
    embedding, w, qk = encoder(inp_placeholder)

    if opt['clf'] == 'lstm_att': clf = lstm_att_clf(inp_placeholder, embedding, num_cls)
    


    clf.compile(optimizer=Adam(lr, 
                             beta_1=0.9,
                             beta_2=0.98,
                             epsilon=1e-9,
                             name='astromer_optimizer'),
                    loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
                    metrics=['accuracy'])
    
    cbks = [TensorBoard(log_dir=os.path.join(CLFWEIGTHS, opt['clf'], 'tensorboard')),
            EarlyStopping(monitor='val_loss', patience=opt['patience'], verbose=1, restore_best_weights=True),
            ModelCheckpoint(filepath=os.path.join(CLFWEIGTHS, opt['clf'], 'weights'),
                            save_weights_only=True,
                            save_best_only=True,
                            mode='min',
                            save_freq='epoch',
                            verbose=1)]
    print(model.summary())
    start = time.time()
    hist = clf.fit(tf_data['train'], 
              epochs=2 if opt['debug'] else opt['num_epochs'], 
              validation_data=tf_data['validation'],
              callbacks=cbks)
    elapsed = time.time() - start

    clf.load_weights(os.path.join(CLFWEIGTHS, opt['clf'], 'weights')).expect_partial()
    y_pred = clf.predict(tf_data['test_loader'])
    y_true = tf.concat([y for _, y in tf_data['test_loader']], 0)



    with open(os.path.join(CLFWEIGTHS, opt['clf'],'predictions.pkl'), 'wb') as handle:
        pickle.dump({'true':y_true, 'pred':y_pred}, handle)

    best_epoch = tf.argmin(hist.history['val_loss'])
    val_loss = hist.history['val_loss'][best_epoch]
    val_acc = hist.history['val_accuracy'][best_epoch]
    pred_labels = tf.argmax(y_pred, 1)
    true_labels = tf.argmax(y_true, 1)
    p, r, f, _ = precision_recall_fscore_support(true_labels,
    											 pred_labels,
												 average='macro',
												 zero_division=0.)
    test_acc = accuracy_score(true_labels, pred_labels)
    summary_clf = {
        "model": [opt['pt_folder']],
        "dataset": [opt['subdataset']],
        "spc": [opt['spc']] , 
        "astromer":[opt['astromer_unfrozen']],
        "clf":[opt['clf']],
        'clf_val_acc': [val_acc],
    	'clf_val_loss': [val_loss],
		'clf_test_precision': [p], 
		'clf_test_recall': [r], 
		'clf_test_f1': [f],
		'clf_test_acc': [test_acc],
        'time_training':[elapsed]}
    
    df = pd.DataFrame.from_dict(summary_clf)
    df.to_csv(os.path.join(CLFWEIGTHS, opt['clf'],"results.csv"))



    config_yaml = OmegaConf.to_yaml(opt)
    with open(os.path.join(CLFWEIGTHS, opt['clf'], 'config.yaml'), 'w') as f:
        f.write(config_yaml)

    data_for_csv = []
    for layer in clf.layers:
        layer_name = layer.name
        trainable_count = layer.count_params() if layer.trainable else 0
        non_trainable_count = layer.count_params() if not layer.trainable else 0
        data_for_csv.append([layer_name, trainable_count, non_trainable_count])


    csv_file = os.path.join(CLFWEIGTHS,  'layer_weights_info.csv')
    with open(csv_file, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Layer Name', 'Trainable Params', 'Non-Trainable Params'])
        for row in data_for_csv:
            writer.writerow(row)

    print(f"Model parameters saved to {csv_file}")
    
    with open( os.path.join(CLFWEIGTHS,  'model_config_ft_updated.yaml'), 'w') as file:
        yaml.dump(model_config, file)



    


if __name__ == "__main__":
    
    classify()
