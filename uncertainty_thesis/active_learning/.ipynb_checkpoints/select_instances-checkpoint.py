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

