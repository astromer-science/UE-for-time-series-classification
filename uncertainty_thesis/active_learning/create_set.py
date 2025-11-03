import pandas as pd
import tensorflow as tf
import argparse

from uncertainty_thesis.active_learning.record import create_dataset, infer_feature_description, dataset_to_pandas



def run(opt):
    name = 'alcock'
    lightcurves_folder   = f'./data/raw_data/alcock/LCs/' # lightcurves folder
    lightcurves_metadata = f'./data/raw_data/alcock/metadata.csv' # metadata file
    fold_to_save_records = './data/records_ACL_{}'.format(opt.ue)
    ###### metadata
    meta = pd.read_csv(lightcurves_metadata)
    meta = meta[meta.Class != 'UNK']
    unique_count = meta.groupby('Class').nunique()
    print(unique_count)
    
    fold = opt.fold
    nsamples = opt.spc + opt.dist
    anterior_spc = opt.spc 

    get_pool_data =  ['./data/records_ACL_{}/alcock/fold_{}/alcock_{}_pool/train/{}/chunk_0.record'.format(opt.ue,str(fold),str(anterior_spc),i) for i in ['Cep_0','Cep_1','EC','LPV', 'RRab', 'RRc']]
    get_train_data =  ['./data/records_ACL_{}/alcock/fold_{}/alcock_{}/train/{}/chunk_0.record'.format(opt.ue,str(fold),str(anterior_spc),i) for i in ['Cep_0','Cep_1','EC','LPV', 'RRab', 'RRc']]
    get_test_data =  ['./data/records/alcock/fold_{}/alcock_500/test/{}/chunk_0.record'.format(str(fold),i) for i in ['Cep_0','Cep_1','EC','LPV', 'RRab', 'RRc']]
    get_val_data =  ['./data/records/alcock/fold_{}/alcock_500/val/{}/chunk_0.record'.format(str(fold),i) for i in ['Cep_0','Cep_1','EC','LPV', 'RRab', 'RRc']]
    
    raw_dataset = tf.data.TFRecordDataset(get_test_data)
    raw_dataset_2 = tf.data.TFRecordDataset(get_val_data)

    raw_dataset_3 = tf.data.TFRecordDataset(get_pool_data)
    raw_dataset_4 = tf.data.TFRecordDataset(get_train_data)
 
    for raw_record in raw_dataset_4.take(1):
        feature_description = infer_feature_description(raw_record)

    def parse_function(example_proto):
        return tf.io.parse_single_example(example_proto, feature_description)
    parsed_dataset = raw_dataset.map(parse_function)
    parsed_dataset_2 = raw_dataset_2.map(parse_function)
    parsed_dataset_3 = raw_dataset_3.map(parse_function)
    parsed_dataset_4 = raw_dataset_4.map(parse_function)
    
    df_test = dataset_to_pandas(parsed_dataset)
    df_val = dataset_to_pandas(parsed_dataset_2)
    df_pool = dataset_to_pandas(parsed_dataset_3)
    df_trained = dataset_to_pandas(parsed_dataset_4)

    df_pool['id'] = df_pool['id'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
    df_trained['id'] =  df_trained['id'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
    df_test['id'] = df_test['id'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
    df_val['id'] = df_val['id'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)       
    
    meta_test = meta[meta['ID'].isin(df_test['id'])]
    meta_val = meta[meta['ID'].isin(df_val['id'])]
    test_meta  = meta_test
    val_meta = meta_val

    df_selected = pd.read_csv('./{}/CLF_ACL_{}/alcock/fold_{}/alcock_{}/ACL/{}_selected_samples_{}.csv'.format( opt.pt_folder, opt.ue, str(fold), str(anterior_spc) , opt.ue ,str(fold)))
    print(df_selected.shape)
    
    train_meta  = meta[(meta['ID'].isin(df_selected['ids'])) | (meta['ID'].isin(df_trained['id']))]
    print(test_meta.shape, train_meta.shape)
    target = f'{fold_to_save_records}/{name}/fold_{str(fold)}/{name}_{nsamples}'
    create_dataset(train_meta, lightcurves_folder, 
                    target, max_lcs_per_record=20000, 
                    n_jobs=7, subsets_frac=(1, 0), test_subset=test_meta, val_subset=val_meta)
    
    #pool
    pool_meta = df_pool[~df_pool['id'].isin(train_meta['ID'])]
    pool_meta = meta[meta['ID'].isin(pool_meta['id'])]
    print(pool_meta.shape)
    target_pool =  f'{fold_to_save_records}/{name}/fold_{str(fold)}/{name}_{nsamples}_pool'
    create_dataset(pool_meta, lightcurves_folder, 
                    target_pool, max_lcs_per_record=20000, 
                    n_jobs=7, subsets_frac=(1, 0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', default='0', type=str)
    parser.add_argument('--pt-folder', default="weights", type=str)
    parser.add_argument('--spc', default=60, type=int)
    parser.add_argument('--dist', default=120, type=int)
    parser.add_argument('--ue', default='bald', type=str)
    
    opt = parser.parse_args()
    run(opt)