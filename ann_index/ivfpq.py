import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .index import do_query, Index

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