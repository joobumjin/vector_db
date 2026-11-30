import numpy as np

from .index import do_query, Index

class IndexFlat(Index):
    """
    Implementation of a simple Flat Index

    (Effectively) linearly searches database for closest matches
    """

    def __init__(self):
        super().__init__()        
        # index
        self.base = None

    def _train(self, base):
        """
        Train the index. In flat index we just use base itself as index

        Parameters
        ----------
        base : np.ndarray
            (n, dim) array of vectors to be stored
        """
        self.base = base.copy()
    
    def _search(self, query, k=5):
        """
        Search for approximate neighbors of query.

        Parameters
        ----------
        query : np.ndarray
            The query vector (dim,)
        k : int 
            The number of nearest neighbors to return

        Returns
        ----------
        D : np.ndarray
            The distances to the k nearest vectors (k, )
        I : np.ndarray 
            The indices of the k nearest vectors in real dataset (k, )
        """
        D, I = do_query(query, self.base, k=k)
        return D, I
    
    def _insert(self, new_vecs):
        """
        Insert new vectors to index

        Parameters
        ----------
        new_vecs : np.ndarray
            (n, dim) vectors to insert
        """
        self.base = np.vstack((self.base, new_vecs.copy()))