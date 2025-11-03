
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd

import numpy as np
import os
import sys

from tensorflow.keras import Model
from tensorflow.keras.layers import Dense, TimeDistributed, Flatten, RNN, LSTM, LayerNormalization, Layer,Lambda, GlobalMaxPooling1D
from src.layers.custom_rnn import NormedLSTMCell, build_zero_init_state 
import yaml
import random
import hydra
from omegaconf import DictConfig, OmegaConf

from presentation.fastromer.steps import build_tf_data_loader, build_model
from src.models.astromer_0 import  build_input

from presentation.uncertainty.ue_scores import mean_entropy, sampled_max_prob, probability_variance, bald
from presentation.uncertainty.metrics import   misclassificaton_metrics 
from presentation.uncertainty.predictions import get_DEpreds_uploaded 
import pickle 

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

@hydra.main(version_base=None, config_path=".", config_name='inference')
def inference(opt: DictConfig) -> None:
    OmegaConf.set_struct(opt, False)
   
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt['gpu'])
    folds_results = {}
    list_ensembles = [5, 10, 15, 20, 25, 30, 35, 40]
    ensemble_dir = os.path.join(opt['pt_folder'], opt['exp_name'], 'alcock')
    all_models = [f for f in os.listdir(ensemble_dir) if os.path.isdir(os.path.join(ensemble_dir, f))]
    

    for num_ensembles in list_ensembles:
        for dataset in ['alcock', 'atlas', 'ogle']:
            for iter_ in range(0, 50):
                file_path = '{}_baseline_{}_ens_{}.pkl'.format(dataset,num_ensembles,opt['exp_name'])
                if os.path.isfile(file_path):
                    resultados_df_baseline = pd.read_pickle(file_path)  # Try to read the file as CSV
                else: 
                    resultados_df_baseline = pd.DataFrame()
                
                clfs=[]
                trues=[]

                selected_models = random.sample(all_models, num_ensembles)
                print('Selected folds', selected_models)

                for model_name in selected_models:
                    fold = int(model_name.split('_')[-1])
                
                    CLFWEIGHTS_PREDS = os.path.join(opt['pt_folder'],
                                    opt['exp_name'],                                     
                                    dataset,
                                    'fold_'+str(fold), 
                                    '{}_{}'.format(dataset, opt['spc']),
                                    opt['clf'],'predictions.pkl')
                    clf = pd.read_pickle(CLFWEIGHTS_PREDS)


                    clfs.append(clf['pred'])
                    trues.append(clf['true'])
                    #y_pred = clf.predict(tf_data['test_loader'])
                    #y_true = tf.concat([y for _, y in tf_data['test_loader']], 0)
                eval_results = get_DEpreds_uploaded(clfs, trues)
                tipo_modelo = 'ensemble_'+dataset+'_model_'+str(fold)
                folds_results[tipo_modelo]= eval_results
                dmc = misclassificaton_metrics(eval_results['true_labels'], 
                                                    eval_results['probabilities'], 
                                                    eval_results['sampled_probabilities'], 
                                                    {'sampled_max_prob':sampled_max_prob, 
                                                    'probability_variance':probability_variance ,
                                                    'bald':bald},
                                                    model = 'model_{}'.format(fold), 
                                                    name = 'ensemble', 
                                                    forward_passed=1, 
                                                    time_inference = eval_results["ue_time"], 
                                                    dataset=dataset)


                resultados_df_baseline = pd.concat([resultados_df_baseline,pd.DataFrame.from_dict(dmc)]) 
                resultados_df_baseline.to_pickle('{}_baseline_{}_ens_{}.pkl'.format(dataset, num_ensembles,opt['exp_name']))
        
        with open('{}_ensemble_{}_ens_{}.pkl'.format(dataset,num_ensembles, opt['exp_name']), 'wb') as f:
            pickle.dump(folds_results, f)



    


if __name__ == "__main__":
    
    inference()




