import pandas as pd
import tensorflow as tf
from uncertainty_thesis.active_learning.record import create_dataset, infer_feature_description, dataset_to_pandas


for exp in ['cal', 'rs', 'lc' ]:#['bald','pe', 'lc', 'pv','bk','rs']:
    name = 'alcock'
    lightcurves_folder   = f'./data/raw_data/alcock/LCs/' # lightcurves folder
    lightcurves_metadata = f'./data/raw_data/alcock/metadata.csv' # metadata file
    fold_to_save_records = f'./data/records_ACL_{exp}'
    samples_per_class = [33]
    number_samples = samples_per_class[0]*6

    ###### metadata
    meta = pd.read_csv(lightcurves_metadata)
    meta = meta[meta.Class != 'UNK']
    unique_count = meta.groupby('Class').nunique()
    print(unique_count)

    for fold_n in range(5): 
        test_meta  = pd.concat([frame.sample(n=100) for g, frame in meta.groupby('Class')])
        #get_test_data =  ['./data/records/alcock/fold_{}/alcock_500/test/{}/chunk_0.record'.format(fold_n,i) for i in ['Cep_0','Cep_1','EC','LPV', 'RRab', 'RRc']]
        #get_val_data =  ['./data/records/alcock/fold_{}/alcock_500/val/{}/chunk_0.record'.format(fold_n,i) for i in ['Cep_0','Cep_1','EC','LPV', 'RRab', 'RRc']]
        #raw_dataset = tf.data.TFRecordDataset(get_test_data)
        #raw_dataset_2 = tf.data.TFRecordDataset(get_val_data)
        #for raw_record in raw_dataset.take(1):
        #    feature_description = infer_feature_description(raw_record)
#
        #def parse_function(example_proto):
        #    return tf.io.parse_single_example(example_proto, feature_description)
#
        #parsed_dataset = raw_dataset.map(parse_function)
        #parsed_dataset_2 = raw_dataset_2.map(parse_function)
        #df_test = dataset_to_pandas(parsed_dataset)
        #df_val = dataset_to_pandas(parsed_dataset_2)
        #df_test['id'] = df_test['id'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
        #df_val['id'] = df_val['id'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)       

        ##### test n val
        
        #meta_test = meta[meta['ID'].isin(df_test['id'])]
        #meta_val = meta[meta['ID'].isin(df_val['id'])]

        train_meta = meta[~meta['ID'].isin(test_meta['ID'])]

        print(test_meta.shape, train_meta.shape)

        for nsamples in samples_per_class:  

            partial_meta = pd.concat([frame.sample(n=nsamples) for c, frame in train_meta.groupby('Class')])
            target = f'{fold_to_save_records}/{name}/fold_{fold_n}/{name}_{number_samples}'

            create_dataset(partial_meta, lightcurves_folder, target, 
                           subsets_frac=(0.8, 0.2), max_lcs_per_record=20000, 
                           n_jobs=7, test_subset=test_meta)

            #pool
            pool_meta = train_meta[~train_meta['ID'].isin(partial_meta['ID'])]

            target_pool =  f'{fold_to_save_records}/{name}/fold_{fold_n}/{name}_{number_samples}_pool'
            create_dataset(pool_meta, lightcurves_folder,target_pool, max_lcs_per_record=20000,n_jobs=7, subsets_frac=(1, 0))
