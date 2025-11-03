import tensorflow as tf
from time import gmtime, strftime, time
import numpy as np
from tqdm import tqdm  

def get_MCpreds(model, test_batches, T=1):
    eval_results = {}
    #ground truth
    true_labels = tf.concat([tf.argmax(y, 1) for _, y in test_batches], 0)
    eval_results["true_labels"] = true_labels
    
    y_pred = model.predict(test_batches)   
    probs = tf.keras.activations.softmax(tf.constant(y_pred)).numpy()
    preds = np.argmax(probs, axis=1)
    eval_results["answers"] = preds.tolist()    
    eval_results["probabilities"] = probs.tolist()
    
    #many predictions
    eval_results["sampled_probabilities"] = []
    eval_results["sampled_answers"] = []
    start = time()
    np.random.seed(2321)
    for i in tqdm(range(T)):
        y_pred = model.predict(test_batches)
        probs = tf.keras.activations.softmax(tf.constant(y_pred)).numpy()
        preds = np.argmax(probs, axis=1) 
        eval_results["sampled_answers"].append(preds.tolist())
        eval_results["sampled_probabilities"].append(probs.tolist())
    
    #combined answer --- used transformation task
    eval_results["mean_probabilities"] = np.mean(np.array(eval_results["sampled_probabilities"]), axis=0)
    end = time()
    print(f"UE time: {end - start}")
    eval_results["ue_time"] = end - start   
        
    return eval_results

def get_DEpreds(models, test_batches):
    eval_results = {}
   
    #ground truth
    true_labels = tf.concat([tf.argmax(y, 1) for _, y in test_batches], 0)
    eval_results["true_labels"] = true_labels
    
    #single prediction
    y_pred = models[0].predict(test_batches)
    probs = tf.keras.activations.softmax(tf.constant(y_pred)).numpy()
    preds = np.argmax(probs, axis=1)
    eval_results["answers"] = preds.tolist()
    eval_results["probabilities"] = probs.tolist()
    
    #Ensemble
    start = time()
    eval_results["sampled_probabilities"] = []
    eval_results["sampled_answers"] = []
    for i in models:
        y_pred = i.predict(test_batches)
        probs = tf.keras.activations.softmax(tf.constant(y_pred)).numpy() 
        preds = np.argmax(probs, axis=1) 
        eval_results["sampled_answers"].append(preds.tolist())
        eval_results["sampled_probabilities"].append(probs.tolist())   
    eval_results["mean_probabilities"] =  np.mean(np.array(eval_results["sampled_probabilities"]), axis=0)
    end = time()
    print(f"UE time: {end - start}")
    
    eval_results["ue_time"] = end - start   

    return eval_results 

def get_DEpreds_uploaded(models, test_batches):
    eval_results = {}
   
    #ground truth
    true_labels = np.argmax(test_batches[0], axis=1)
    eval_results["true_labels"] = true_labels
    
    #single prediction
    y_pred = models[0]
    probs = tf.keras.activations.softmax(tf.constant(y_pred)).numpy()
    preds = np.argmax(probs, axis=1)
    eval_results["answers"] = preds.tolist()
    eval_results["probabilities"] = probs.tolist()
    
    #Ensemble
    start = time()
    eval_results["sampled_probabilities"] = []
    eval_results["sampled_answers"] = []
    for y_pred in models:
        probs = tf.keras.activations.softmax(tf.constant(y_pred)).numpy() 
        preds = np.argmax(probs, axis=1) 
        eval_results["sampled_answers"].append(preds.tolist())
        eval_results["sampled_probabilities"].append(probs.tolist())   
    eval_results["mean_probabilities"] =  np.mean(np.array(eval_results["sampled_probabilities"]), axis=0)
    end = time()
    print(f"UE time: {end - start}")
    
    eval_results["ue_time"] = end - start   

    return eval_results 