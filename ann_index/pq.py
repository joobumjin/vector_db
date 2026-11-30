import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .index import do_query, Index


class IndexPQ(Index):
    """
    Manually implemented Product Quantization index 
    We don't materially store base in IndexPQ
    Instead, we operate on stored indices and quantizations
    
    Quantizes base vectors into sections of m

    Fields
    ----------
    m : int
        The number of sub-vectors the original vector will be divided into
    codes : np.ndarray
        Encoded vector (you shouldn't store original vector in IndexPQ)
    """
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.codes = None

    def _train(self, base, nbits):
        """
        Train index. Including generating encoded vectors

        Parameters
        ----------
        base : np.ndarray
            (n, dim) array of vectors to be stored
        nbits : int 
            controls how many clusters each sub-vector will be partitioned into.
            we quantize each of m partitions into nbits bits (2**nbits possible values) (ish)
        """
        if base.shape[-1] % self.m != 0:
            raise ValueError(f"base vector dim ({base.shape[-1]}) should be divisible by quantization partition size {self.m}")

        base_split = np.split(base, self.m, axis=1)
        #build up clusters for each partition
        self.kmeans = [MiniBatchKMeans(n_clusters=2**nbits).partial_fit(subvectors) for subvectors in base_split] #m
        self.centroids = [kmean.cluster_centers_ for kmean in self.kmeans] #(m, num_clusters, dim/m)
        self.codes = [kmean.labels_ for kmean in self.kmeans] #(m, n); quantized representations of base

    def _search(self, query, k=1):
        """
        Search for approximate neighbors of query.

        Parameters:
        ----------
        query : np.ndarray
            The query vector, which is a 1D numpy array (dim,)
        k : int 
            The number of nearest neighbors to return

        Returns
        ----------
        D : np.ndarray
            The distances to the k nearest vectors
        I : np.ndarray
            The indices of the k nearest vectors in real dataset
        """
        #rather than computing distances to every vector in base
        #   just quantize the per partition distance to the distance to the relevant base_partition centroid
        query = query.reshape(self.m, -1) #(m, d)
        query_centroid_dists = np.sum(np.square(self.centroids - query[:, None, :]), axis=-1) # (m, num_clusters)

        #get the dist for every quantized partition in every base vector
        base_dists = query_centroid_dists[((np.ones_like(self.codes) * np.arange(self.m)[:, None]), np.stack(self.codes))] #(m, n)
        base_dists = np.sum(base_dists, axis=0) #(n, )

        unsorted_i = np.argpartition(base_dists, k)[:k]
        unsorted_d = base_dists[unsorted_i]
        rel_i = np.argsort(base_dists[unsorted_i]) #sorted inds of unsorted_d

        I = unsorted_i[rel_i]
        D = unsorted_d[rel_i]
        return D, I
    
    def _insert(self, new_vecs):
        """
        Insert new vectors to index

        Parameters
        ----------
        new_vecs : np.ndarray
            (n, dim) vectors to insert
        """
        new_vecs_split = np.split(new_vecs, self.m, axis=1)
        self.kmeans = [kmean.partial_fit(subvectors) for kmean, subvectors in zip(self.kmeans, new_vecs_split)] #m
        self.centroids = [kmean.cluster_centers_ for kmean in self.kmeans] #m of (num_clusters, dim/d)
        self.codes = [np.hstack((codes, kmean.labels_)) for codes, kmean in zip(self.codes, self.kmeans)]#m of (n, )