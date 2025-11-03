from scipy.stats import entropy
import numpy as np
from scipy.special import rel_entr
from sklearn.neighbors import NearestNeighbors

def mean_entropy(sampled_probabilities):
    return entropy(np.mean(sampled_probabilities, axis=0), base=2, axis=-1)

def bald(sampled_probabilities):
    predictive_entropy = entropy(np.mean(sampled_probabilities, axis=0), base=2, axis=-1)
    expected_entropy = np.mean(entropy(sampled_probabilities, base=2, axis=-1), axis=0)
    return predictive_entropy - expected_entropy

def sampled_max_prob(sampled_probabilities):
    mean_probabilities = np.mean(sampled_probabilities, axis=0)
    top_probabilities = np.max(mean_probabilities, axis=-1)
    return  1.0-top_probabilities

def probability_variance(sampled_probabilities):
    mean_probabilities = np.mean(sampled_probabilities, axis=0)
    mean_probabilities = np.repeat(mean_probabilities [np.newaxis, :, :, ], sampled_probabilities.shape[0], axis=0)
 
    return ((sampled_probabilities - mean_probabilities) ** 2).mean(0).sum(-1)

def predicted_mean_per_class(clase, sampled_probabilities , true_labels):
    mean_probabilities = np.mean(sampled_probabilities, axis=0)
    max_tuple = np.array([i[clase] for i in mean_probabilities ])
    return max_tuple[np.where(true_labels == clase)]


def LeastConfident(sampled_probabilities):
    mean_samples =np.mean(sampled_probabilities, axis=0)
    return np.amax(mean_samples, 1)

def breaking_ties(sampled_probabilities):
    mean_probabilities = np.mean(sampled_probabilities, axis=0)
    sorted_probs = np.sort(mean_probabilities, axis=-1)
    margins = sorted_probs[:, -1] - sorted_probs[:, -2]
    return margins

def cal(sampled_probabilities, sampled_embeddings, sampled_probabilities_train, sampled_embeddings_train):
    print('entra en cal')
    mean_probabilities_unlab = np.mean(sampled_probabilities, axis=0)
    mean_embeddings_unlab = np.mean(sampled_embeddings, axis=0)

    mean_probabilities_train = np.mean(sampled_probabilities_train, axis=0)
    mean_embeddings_train = np.mean(sampled_embeddings_train, axis=0)

    nn = NearestNeighbors(n_neighbors=10)
    nn.fit(mean_embeddings_train)

    nn_indices = nn.kneighbors(mean_embeddings_unlab,
                                       n_neighbors=10,
                                       return_distance=False)
    
    kl_divs = np.apply_along_axis(lambda v: np.mean([
        rel_entr(mean_probabilities_train[i], mean_probabilities_unlab[v])
        for i in nn_indices[v]]),
        0,
        np.arange(len(mean_embeddings_unlab))[None, :])
    
    return kl_divs
