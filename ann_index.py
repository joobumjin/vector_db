from abc import ABC, abstractmethod
import os
from joblib import dump, load

import numpy as np
from sklearn.cluster import MiniBatchKMeans

def save_index(index, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump(index, path)

def load_index(path):
    if os.path.exists(path):
        print(f"Successfully load trained index from {path}.")
        return load(path)
    else:
        print("No trained index locally.")
        return None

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


class IndexIVFPQ(Index):
    """
    Manually implemented IVF + PQ index
    Additionally uses reranking to boost accuracy

    Fields
    ----------
    m : int
        The number of sub-vectors the original vector will be divided into
    codes : np.ndarray
        Encoded vector (you shouldn't store original vector in IndexPQ)
    """
    def __init__(self, m):
        super().__init__()
        self.base = None
        self.clusters = None
        self.m = m
        self.codes = None
        self.over = 4

    def _split_vector(self, vec):
        """
        Split vector to m sub-vectors

        Parameters
        ----------
        vec : np.ndarray
            (dim, ) vector to split
        
        Returns
        ----------
        sub-vector : list[np.ndarray]
            m entries of (dim/m, ) split vectors
        """
        subvec = np.split(vec, self.m, axis=-1)
        return subvec

    def _train(self, base, nbits, nclusters):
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

        self.base = base.copy()
        self.clusters = MiniBatchKMeans(n_clusters=nclusters, compute_labels=True).partial_fit(self.base)
        self.labels = self.clusters.labels_

        base_split = np.split(base, self.m, axis=1)
        #build up clusters for each partition
        self.kmeans = [MiniBatchKMeans(n_clusters=2**nbits).partial_fit(subvectors) for subvectors in base_split] #m
        self.centroids = [kmean.cluster_centers_ for kmean in self.kmeans] #m of (num_clusters, dim/m)
        self.codes = [kmean.labels_ for kmean in self.kmeans] #m of (n, ); quantized representations of base

    def _search(self, query, k=1, nprobe=8):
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

        #IVF
        _, cc_i = do_query(query, self.clusters.cluster_centers_, nprobe)

        #use cluster center indices to pull out the closest vectors from base
        mask = np.isin(self.labels, cc_i)
        ivf = np.arange(len(self.base))[mask] #inds of relevant samples
        codes = [code[ivf] for code in self.codes]

        #PQ
        q = query.reshape(self.m, -1) #(m, d)
        centroid_dists = np.sum(np.square(self.centroids - q[:, None, :]), axis=-1) # (m, num_clusters)

        #get the dist for every quantized partition in every base vector
        base_dists = centroid_dists[((np.ones_like(codes) * np.arange(self.m)[:, None]), np.stack(codes))] #(m, n)
        base_dists = np.sum(base_dists, axis=0) #(n, )

        #over retrieve
        unsorted_i = np.argpartition(base_dists, self.over*k)[:self.over*k]
        unsorted_d = base_dists[unsorted_i]
        rel_i = np.argsort(base_dists[unsorted_i]) #sorted inds of unsorted_d

        i = unsorted_i[rel_i]
        I = ivf[i]
        D = unsorted_d[rel_i]

        #rerank
        D, i = do_query(query, self.base[I], k)
        I = I[i]

        return D, I
    
    def _insert(self, new_vecs):
        """
        Insert new vectors to index

        Parameters
        ----------
        new_vecs : np.ndarray
            (n, dim) vectors to insert
        """
        self.clusters = self.clusters.partial_fit(new_vecs.copy())
        self.labels = np.hstack((self.labels, self.clusters.labels_))

        new_vecs_split = np.split(new_vecs, self.m, axis=1)
        self.kmeans = [kmean.partial_fit(subvectors) for kmean, subvectors in zip(self.kmeans, new_vecs_split)] #m
        self.centroids = [kmean.cluster_centers_ for kmean in self.kmeans] #m of (num_clusters, dim/d)
        self.codes = [np.hstack((codes, kmean.labels_)) for codes, kmean in zip(self.codes, self.kmeans)]#m of (n, )

