
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd

import numpy as np
import os
import sys

from tensorflow.keras import Model
from tensorflow.keras.layers import Dense, TimeDistributed, Flatten, RNN, LSTM, LayerNormalization,Dropout, Layer,Lambda, GlobalMaxPooling1D
from src.layers.custom_rnn import NormedLSTMCell, build_zero_init_state 
import yaml

import hydra
from omegaconf import DictConfig, OmegaConf

from uncertainty_thesis.steps import build_tf_data_loader, build_model
from src.models.astromer_0 import  build_input

from uncertainty.ue_scores import mean_entropy, sampled_max_prob, probability_variance, bald
from uncertainty.metrics import   misclassificaton_metrics 
from uncertainty.predictions import get_DEpreds, get_MCpreds 
import pickle 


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
    m = embedding*(1.-inp_placeholder['mask_in']) 
    embedding = tf.math.divide_no_nan(embedding-tf.expand_dims(tf.reduce_mean(embedding, 1),1), tf.expand_dims(tf.math.reduce_std(embedding, 1), 1))
    embedding = RNN(NormedLSTMCell(units=ssize),return_sequences=False)(embedding, initial_state=init_states, mask=m)
    embedding = tf.keras.layers.Dropout(.2)(embedding)  
    y_pred = Dense(num_cls, name='output_layer')(embedding)
    y_pred = tf.reshape(y_pred, [-1, num_cls])
    classifier = Model(inputs=inp_placeholder, outputs=y_pred, name='lstm_att')

    return classifier

@hydra.main(version_base=None, config_path=".", config_name='inference_hstoatt')
def inference(opt: DictConfig) -> None:
    OmegaConf.set_struct(opt, False)

    NAME_EXP =  opt['ue_type']
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt['gpu'])
    dataset = opt.dataset
    
    file_path = '{}_{}.csv'.format(NAME_EXP, opt['exp_name'])
    resultados_df_baseline = pd.DataFrame()
    folds_results = {}
            
    for fold in range(15): 
        if os.path.isfile(file_path): resultados_df_baseline = pd.read_csv(file_path)
            
            
        DOWNSTREAM_DATA = os.path.join(opt['data'], 
                                dataset,
                                'fold_'+str(fold), 
                                '{}_{}'.format(dataset, opt.spc))

        CLFWEIGHTS = os.path.join(opt['pt_folder'], '..',
                                'clf_16_32',
                                dataset,
                                'fold_'+str(fold), 
                                '{}_{}'.format(dataset, opt.spc),
                                opt['clf'])
        num_cls = pd.read_csv(os.path.join(DOWNSTREAM_DATA, 'objects.csv')).shape[0]

        tf_data = build_tf_data_loader(DOWNSTREAM_DATA,
                                    opt['tf_data'], 
                                    batch_size=opt['tf_data']['bs'],
                                    clf_mode=True)
        test_loader = tf_data['test_loader']
                
        model_config = yaml.safe_load(open(os.path.join(opt['pt_folder'],
                                                        'config.yaml'), 'r'))
            
        model_config_ft = yaml.safe_load(open(os.path.join(CLFWEIGHTS, 'model_config_ft_updated.yaml'), 'r'))

        print(model_config_ft)
                # ======= MODEL ========================================
        model_config['astromer'].update({'ue_type':NAME_EXP})
        model_config['astromer'].update({'tau_1': 16})
        model_config['astromer'].update({'tau_2': 32})
        model_config['astromer'].update({'k_centroids':5})
        model_config['astromer'].update({'use_cls_token': False})
        model = build_model(model_config['astromer'])
        num_cls = pd.read_csv(os.path.join(DOWNSTREAM_DATA, 'objects.csv')).shape[0]

        inp_placeholder = build_input(opt['tf_data']['window_size'])
        encoder = model.get_layer('encoder')
        encoder.trainable = False
        embedding,w,qk = encoder(inp_placeholder)
            
        if opt['clf'] == 'lstm_att': clf = lstm_att_clf(inp_placeholder, embedding, num_cls)
        if opt['clf'] == 'mlp_att': clf = mlp_att_clf(inp_placeholder, embedding, num_cls)
        if opt['clf'] == 'mlp_att_dp': clf = mlp_att_dp_clf(inp_placeholder, embedding, num_cls)

        clf.load_weights(os.path.join(CLFWEIGHTS, 'weights')).expect_partial()
        FP = 10
        eval_results = get_MCpreds(clf, test_loader, T=FP)
        tipo_modelo = '{}_'.format(NAME_EXP)+ dataset +'_model_'+str(fold)
        folds_results[tipo_modelo] = eval_results       
        dmc = misclassificaton_metrics(eval_results['true_labels'], 
                                            eval_results['probabilities'], 
                                            eval_results['sampled_probabilities'], 
                                            {'sampled_max_prob':sampled_max_prob, 
                                                'probability_variance':probability_variance ,
                                                'bald':bald},
                                                model = 'model_{}'.format(fold), 
                                                name = NAME_EXP, 
                                                forward_passed=FP, 
                                                time_inference = eval_results["ue_time"], 
                                                dataset=dataset)


        resultados_df_baseline = pd.concat([resultados_df_baseline,pd.DataFrame.from_dict(dmc)]) 
        resultados_df_baseline.to_csv('{}_{}.csv'.format(NAME_EXP,opt['exp_name']),index=False)

    with open('folds_{}_{}.pkl'.format(NAME_EXP,opt['exp_name']), 'wb') as f:
        pickle.dump(folds_results, f)
   
    


if __name__ == "__main__":
    
    inference()
