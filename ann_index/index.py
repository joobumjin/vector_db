from abc import ABC, abstractmethod

import numpy as np

def do_query(query, vecs, k):
    """
    Perform a query to find the k nearest vectors to the given query vector
    Uses Euclidean Distance (hard coded to make use of np broadcasting efficiency)

    Parameters
    ----------
    query : np.ndarray
        The query vector, which is a 1D numpy array (dim,)
    vecs : np.ndarray
        The database of vectors to search through (n, dim)
    k : int
        The number of nearest vectors to return

    Returns:
    ----------
    D : np.ndarray
        The distances to the k nearest vectors. For exmaple, [0.1, 0.2, 0.3]
    I : np.ndarray
        The position of the nearest vectors in passing argument `vecs`. For example, [1, 3, 2]
    """
    dists = np.sum(np.square(query[None, :] - vecs), axis=1)
    #or dists = np.apply_along_array(lambda vec: distance_func(query, vec), 1, vecs)

    if k < len(vecs):
        #consider here that sorting an argpartition is faster than just argsorting everything
        unsorted_i = np.argpartition(dists, k)[:k]
    else:
        unsorted_i = np.arange(len(dists))
    
    unsorted_d = dists[unsorted_i]
    rel_i = np.argsort(unsorted_d) #sorted inds of unsorted_d

    I = unsorted_i[rel_i]
    D = unsorted_d[rel_i]
    return D, I

class Index(ABC):
    """
    Abstract class to manage training verification before searching and inserting
    """
    def __init__(self):
        self._trained = False

    def train(self, *args, **kwargs):
        self._trained = True
        self._train(*args, **kwargs)

    @abstractmethod
    def _train(self, *args, **kwargs): 
        pass

    def search(self, query, k, *args, **kwargs):
        if not self._trained: 
            raise ValueError("dataset should be trained first!")

        return self._search(query, k, *args, **kwargs)

    @abstractmethod
    def _search(self, query, k, *args, **kwargs): 
        pass

    def insert(self, new_vecs): 
        if not self._trained: 
            raise ValueError("dataset should be trained first!")

        self._insert(new_vecs)        

    @abstractmethod
    def _insert(self, new_vecs): 
        pass