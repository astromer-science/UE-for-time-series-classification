

from uncertainty.ue_scores import mean_entropy, sampled_max_prob, probability_variance, bald
from sklearn.metrics import (
    accuracy_score,
    auc,
    roc_auc_score,
    precision_recall_curve,
    mean_squared_error,
    precision_recall_fscore_support,
    average_precision_score,
    f1_score,
    roc_curve,
    brier_score_loss,
    precision_score,
    recall_score
)
import numpy as np

def misclassificaton_metrics(y_true, probabilities, sampled_prob, metodo, model, name, forward_passed,time_inference,dataset):
    predictions = np.argmax(probabilities, axis=1)
    errors = (y_true != predictions)
    results = {}
    results['brier_{}'.format('softmax')] =  [brier_score_loss(errors, np.max(probabilities,1))]    
    for n, method_function in metodo.items():
        ue_scores = method_function(np.array(sampled_prob))
        results[n+'_value'] = [ue_scores]
        results[n] = [roc_auc_score(errors, ue_scores)]
        #results['brier_{}'.format(n)] =  [brier_score_loss(errors, ue_scores)]
        
    max_prob =  1.0 - np.max(probabilities, axis=-1) #same as smp
    results['max_prob'] = [roc_auc_score(errors, max_prob)]
    results['brier'] =  [brier_score_loss(errors, max_prob)]
    
    #multiclass
    prec,recall,f1,at = precision_recall_fscore_support(y_true, predictions, average='macro')
    results['precision'] =  [prec]
    results['recall'] =  [recall]
    results['acc'] =  [accuracy_score(y_true,predictions)]
    results['f1'] =  [f1]
    
    ##info modelo
    results['time_inference'] = [time_inference]
    results['name'] = [name]
    results['dataset'] = [dataset]
    results['forward_passed'] = [forward_passed]
    results['model'] = [model]
    return results