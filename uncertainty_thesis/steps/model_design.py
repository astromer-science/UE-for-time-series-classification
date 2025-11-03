import tensorflow as tf 
import toml 
import os

from src.models.astromer_0 import get_ASTROMER
from src.models.astromer_1 import get_ASTROMER as get_Base


def build_model(params):
	if params['arch'] == 'normal' or params['arch'] == 'base':
		model = get_ASTROMER(num_layers=params['num_layers'],
							 d_model=params['head_dim']*params['num_heads'],
							 num_heads=params['num_heads'],
							 dff=params['mixer'],
							 base=params['pe_base'],
							 rate=params['dropout'],
							 use_leak=False,
							 maxlen=params['window_size'],
							 m_alpha=params['m_alpha'],
							 mask_format=params['mask_format'],
							 ue_type=params['ue_type'],
							 k_centroids=params['k_centroids'],
							 tau_1=params['tau_1'],
							 tau_2=params['tau_2'],
							 use_cls_token=params['use_cls_token'])

	if params['arch'] == 'trainable_token':
		model = get_Base(num_layers=params['num_layers'],
						 	 num_heads=params['num_heads'],
                         	  head_dim=params['head_dim'],
							mixer_size=params['mixer'],
							 dropout=params['dropout'],
							 pe_base=params['pe_base'],
							 pe_dim=params['pe_dim'],
							 token=params['token'],
							 use_leak=params['use_leak'],
							 window_size=params['window_size'],
							 lora=params['LoRA'],
							 m_alpha=params['m_alpha'],
							 mask_format=params['mask_format'],
							 init_weights=params['init_weights'])
	if params['arch'] == 'nsp':
		pass

	return model

def load_pt_model(pt_path):

	config_file = os.path.join(pt_path, 'config.toml')
	with open(config_file, 'r') as file:
		pt_config = toml.load(file)

	model = build_model(pt_config)

	weights_path = os.path.join(pt_path, 'weights')
	model.load_weights(weights_path).expect_partial()

	return model, pt_config