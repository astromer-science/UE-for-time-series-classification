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
from scipy.special import rel_entr
from sklearn.neighbors import NearestNeighbors
from tensorflow.keras.optimizers import Adam
import pandas as pd
import time
import pickle
import csv
import psutil
import GPUtil
import numpy as np
from uncertainty_thesis.steps import build_tf_data_loader, build_model
from src.models.astromer_0 import  build_input
from presentation.uncertainty.ue_scores import mean_entropy, sampled_max_prob, probability_variance, bald,LeastConfident,breaking_ties,cal

import hydra
from omegaconf import DictConfig, OmegaConf

from tensorflow.keras import Model
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from tensorflow.keras.layers   import Dense, Conv1D, Flatten, RNN, LSTM, LayerNormalization, Dropout, Lambda
from tensorflow.keras import Model
from src.layers.custom_rnn import NormedLSTMCell, build_zero_init_state 


def extract_first_token_embedding(tensor):
    return tensor[:, 0, :]
def mlp_att_dp_clf(inp_placeholder,embedding, num_cls):
    print('MLP dense DP classifier')
    mask=(1.-inp_placeholder['mask_in'])
    embedding = tf.math.divide_no_nan(tf.reduce_sum(embedding*mask, axis=1), 
                                      tf.reduce_sum(mask, axis=1))
    embedding = Dense(1024, activation='relu')(embedding)
    embedding = Dropout(0.2)(embedding)
    embedding = Dense(512, activation='relu')(embedding)
    embedding = Dropout(0.2)(embedding)
    embedding = Dense(256, activation='relu')(embedding)
    embedding = LayerNormalization(name='layer_norm')(embedding)
    y_pred = Dense(num_cls, name='output_layer')(embedding)
    classifier = Model(inputs=inp_placeholder, outputs=y_pred, name='mlp_att')
    return classifier
def mlp_att_clf(inp_placeholder,embedding, num_cls):
    print('MLP dense classifier')
    mask=(1.-inp_placeholder['mask_in'])
    embedding = tf.math.divide_no_nan(tf.reduce_sum(embedding*mask, axis=1), 
                                      tf.reduce_sum(mask, axis=1))
    embedding = Dense(1024, activation='relu')(embedding)
    embedding = Dense(512, activation='relu')(embedding)
    embedding = Dense(256, activation='relu')(embedding)
    embedding = LayerNormalization(name='layer_norm')(embedding)
    y_pred = Dense(num_cls, name='output_layer')(embedding)
    classifier = Model(inputs=inp_placeholder, outputs=y_pred, name='mlp_att')
    return classifier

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

def mlp_att_clf_token_simple(inp_placeholder, cls_embedding,  num_cls):
    y_pred = Dense(num_cls, name='output_layer')(cls_embedding)
    y_pred = tf.reshape(y_pred, [-1, num_cls])
    classifier = Model(inputs=inp_placeholder, outputs=y_pred, name='mlp_att')
    return classifier

    
@hydra.main(version_base=None, config_path=".", config_name='config_pipeline')
def select_instances(opt: DictConfig) -> None:
    OmegaConf.set_struct(opt, False)
   
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt['gpu'])

    DOWNSTREAM_DATA = os.path.join(opt['data'], 
                               opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}_{}_pool'.format(opt['subdataset'], opt['spc']))
 
    
    DOWNSTREAM_DATA_TRAIN = os.path.join(opt['data'], 
                               opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}_{}'.format(opt['subdataset'], opt['spc']))
 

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
                               '{}_{}'.format(opt['subdataset'], opt['spc']),
                               opt['clf'])
    
    print(CLFWEIGTHS)
    model_config = yaml.safe_load(open(os.path.join(opt['pt_folder'],'config.yaml'), 'r'))
    
    model_config_ft = yaml.safe_load(open(os.path.join(FTWEIGTHS,'config.yaml'), 'r'))


    model_config['astromer'].update({'ue_type': model_config_ft['ue_type']})
    model_config['astromer'].update({'tau_1': model_config_ft['tau_1']})
    model_config['astromer'].update({'tau_2': model_config_ft['tau_2']})
    model_config['astromer'].update({'k_centroids': model_config_ft['k_centroids']})
    model_config['astromer'].update({'use_cls_token': opt['use_cls_token']})

    model = build_model(model_config['astromer'])
    print('[INFO] Weights loaded')
    

    # ========== DATA ========================================
    tf_data = build_tf_data_loader(DOWNSTREAM_DATA,
                                   opt['tf_data'], 
	 							    batch_size=opt['tf_data']['bs'],
                                    clf_mode=True)

    tf_data_train = build_tf_data_loader(DOWNSTREAM_DATA_TRAIN,
                                   opt['tf_data'], 
	 							    batch_size=opt['tf_data']['bs'],
                                    clf_mode=True)
    
    num_cls = pd.read_csv(os.path.join(DOWNSTREAM_DATA,
                                        'objects.csv')).shape[0]

    inp_placeholder = build_input(opt['tf_data']['window_size'])
    encoder = model.get_layer('encoder')
    encoder.trainable = False
    embedding, w, qk = encoder(inp_placeholder)

    if  opt['use_cls_token']: cls_embedding = embedding[:, 0, :]

    if opt['clf'] == 'lstm_att': clf = lstm_att_clf(inp_placeholder, embedding, num_cls)
    if opt['clf'] == 'mlp_att': clf = mlp_att_clf(inp_placeholder, embedding, num_cls)
    if opt['clf'] == 'mlp_att_dp': clf = mlp_att_dp_clf(inp_placeholder, embedding, num_cls)
    
    if opt['clf'] == 'mlp_simple': clf = mlp_att_clf_token_simple(inp_placeholder, cls_embedding, num_cls)


    clf.load_weights(os.path.join(CLFWEIGTHS, 'weights')).expect_partial()


    layer_name = 'encoder'
    extract_layer = Lambda(extract_first_token_embedding)
    layer_output = clf.get_layer(layer_name).output
    token_output = extract_layer(layer_output[0])

    embedding_model = Model(inputs=clf.get_layer(layer_name).input, outputs=token_output)

    #y_pred = clf.predict(tf_data['test_loader'])
    train_loader = tf_data_train['train']
    test_loader = tf_data['train']
    eval_results = {}
    eval_results["true_labels"] = tf.concat([tf.argmax(y, 1) for _, y, ids in test_loader], 0)
    eval_results["ids_labels"] = tf.concat([ids for _, y, ids in test_loader], 0)

    eval_results["sampled_probabilities"] = []
    eval_results["sampled_answers"] = []
    
    if opt['use_cls_token']: 
        eval_results["sampled_embeddings"] = []
        eval_results["sampled_embeddings_train"] = []
        eval_results["sampled_probabilities_train"] = []




    #####PREDICCION
    for i in range(opt['T']):
        y_pred = clf.predict(test_loader)
        probs = tf.keras.activations.softmax(tf.constant(y_pred)).numpy()
        preds = np.argmax(probs, axis=1) 
        eval_results["sampled_answers"].append(preds.tolist())
        eval_results["sampled_probabilities"].append(probs.tolist())
        print('Done - testloader in clf - 1')

        if opt['use_cls_token']: 
            y_pred = clf.predict(train_loader)
            probs = tf.keras.activations.softmax(tf.constant(y_pred)).numpy()
            eval_results["sampled_probabilities_train"].append(probs.tolist())
            print('Done - trainloder in clf - 2')
            y_emb  = embedding_model.predict(test_loader)
            eval_results["sampled_embeddings"].append(y_emb.tolist())
            print('Done - testloader in emb 3')

            y_emb = embedding_model.predict(train_loader)
            eval_results["sampled_embeddings_train"].append(y_emb.tolist())
            print('Done - trainloder in emb')




    if opt['query_strategy'] == 'bald': #max
        ue_scores = bald(np.array(eval_results["sampled_probabilities"]))
        sorted_indices_desc = np.argsort(ue_scores)[::-1]
        sorted_ids = eval_results["ids_labels"].numpy()[sorted_indices_desc]
        sorted_ids = np.array([s.decode('utf-8') if isinstance(s, bytes) else s for s in sorted_ids])
        sorted_probabilities = ue_scores[sorted_indices_desc]
    
    if opt['query_strategy'] == 'pv': #max
        ue_scores = probability_variance(np.array(eval_results["sampled_probabilities"]))
        sorted_indices_desc = np.argsort(ue_scores)[::-1]
        sorted_ids = eval_results["ids_labels"].numpy()[sorted_indices_desc]
        sorted_ids = np.array([s.decode('utf-8') if isinstance(s, bytes) else s for s in sorted_ids])
        sorted_probabilities = ue_scores[sorted_indices_desc]
    
    if opt['query_strategy'] == 'pe': #max
        ue_scores = mean_entropy(np.array(eval_results["sampled_probabilities"]))
        sorted_indices_desc = np.argsort(ue_scores)[::-1]
        sorted_ids = eval_results["ids_labels"].numpy()[sorted_indices_desc]
        sorted_ids = np.array([s.decode('utf-8') if isinstance(s, bytes) else s for s in sorted_ids])
        sorted_probabilities = ue_scores[sorted_indices_desc]

    if opt['query_strategy'] == 'lc':  #min
        ue_scores = LeastConfident(np.array(eval_results["sampled_probabilities"]))
        sorted_indices_asc = np.argsort(ue_scores)
        sorted_ids = eval_results["ids_labels"].numpy()[sorted_indices_asc]
        sorted_ids = np.array([s.decode('utf-8') if isinstance(s, bytes) else s for s in sorted_ids])
        sorted_probabilities = ue_scores[sorted_indices_asc]

    if opt['query_strategy'] == 'bk' or opt['query_strategy'] == 'rs': #min
        ue_scores = breaking_ties(np.array(eval_results["sampled_probabilities"]))
        sorted_indices_asc = np.argsort(ue_scores)
        sorted_ids = eval_results["ids_labels"].numpy()[sorted_indices_asc]
        sorted_ids = np.array([s.decode('utf-8') if isinstance(s, bytes) else s for s in sorted_ids])
        sorted_probabilities = ue_scores[sorted_indices_asc]
    
    if opt['query_strategy'] == 'cal':  #max
        ue_scores = cal(np.array(eval_results["sampled_probabilities"]), np.array(eval_results["sampled_embeddings"]),
                        np.array(eval_results["sampled_probabilities_train"]), np.array(eval_results["sampled_embeddings_train"]))
        sorted_indices_desc = np.argsort(ue_scores)[::-1]
        sorted_ids = eval_results["ids_labels"].numpy()[sorted_indices_desc]
        sorted_ids = np.array([s.decode('utf-8') if isinstance(s, bytes) else s for s in sorted_ids])
        sorted_probabilities = ue_scores[sorted_indices_desc]



    

    data = {'ids':sorted_ids, 'ue_score': sorted_probabilities}
    df_selected = pd.DataFrame(data)
    
    #df_selected = df_selected.drop_duplicates(subset='ids', keep='first')
    df_selected = df_selected.groupby('ids', as_index=False)['ue_score'].mean()

    if opt['query_strategy'] == 'bk' or opt['query_strategy'] == 'lc': #min
        df_selected = df_selected.sort_values(by='ue_score')
    else: #max
        df_selected = df_selected.sort_values(by='ue_score', ascending=False)


    if opt['query_strategy'] == 'rs': df_selected = df_selected.sample(n=opt['num_samples'])
    else: df_selected = df_selected[0:opt['num_samples']]


    ACL_PATH = os.path.join(opt['pt_folder'],
                             '..',
                            opt['exp_name'],                                     
                            opt['subdataset'],
                               'fold_'+str(opt['fold']), 
                               '{}_{}'.format(opt['subdataset'], opt['spc']), 'ACL')
    
    os.makedirs(ACL_PATH, exist_ok=True)

    df_selected.to_csv(os.path.join(ACL_PATH, '{}_selected_samples_{}.csv'.format(opt['query_strategy'], str(opt['fold']))))
    config_yaml = OmegaConf.to_yaml(opt)
    with open(os.path.join(ACL_PATH,'config.yaml'), 'w') as f:
        f.write(config_yaml)

    


if __name__ == "__main__":
    
    select_instances()
