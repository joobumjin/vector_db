import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .index import do_query, Index

class IndexIVF(Index):
    """
    K-Means implemented IVF vector index
    Searches nprobe closest clusters for nearest vectors
    """

    def __init__(self):
        super().__init__()

        self.base = None
        self.kmeans = None
    
    def _train(self, base, nclusters):
        """
        Train index. Clustering dataset

        Parameters
        ----------
        base : np.ndarray
            (n, dim) array of vectors to be stored
        nclusters : int
            the number of cluster partitioned
        """
        self.base = base.copy()

        self.kmeans = MiniBatchKMeans(n_clusters=nclusters, compute_labels=True).partial_fit(self.base)
        self.labels = self.kmeans.labels_

    def _search(self, query, k=1, nprobe=8):
        """
        Search for approximate neighbors of query.

        Parameters
        ----------
        query : np.ndarray
            The query vector, which is a 1D numpy array (dim,)
        k : int 
            The number of nearest neighbors to return
        nprobe : int
            The number of nearest cluster to search

        Returns
        ----------
        D : np.ndarray
            The distances to the k nearest vectors
        I : np.ndarray
            The indices of the k nearest vectors in real dataset
        """
        _, cc_i = do_query(query, self.kmeans.cluster_centers_, nprobe)

        #use cluster center indices to pull out the closest vectors from base
        mask = np.isin(self.labels, cc_i)

        rel_d, rel_i = do_query(query, self.base[mask], k)

        D, I = rel_d, np.arange(len(self.base))[mask][rel_i]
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

        #retrain kmeans
        self.kmeans = self.kmeans.partial_fit(new_vecs.copy())
        self.labels = np.hstack((self.labels, self.kmeans.labels_))