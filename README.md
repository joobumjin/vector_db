# Vector DB Indexing

This project looks to explore and rebuild vector dabase indexing techniques, and see how their performance and memory footprints match up.

In particular, I implement:
- a flat index (basically a linear search on unstructured data)
- an inverse file (IVF) index
    - the intuition is that you invert the standard search procedure by searching for features to find the document rather than starting from a document to find features
- a product quantized (PQ) index
    - effectively looking to quantize partitions of the overall dimensionality of each vector
- IVF + PQ index
    - start by narrowing down documents with IVF
    - find the best ones with PQ

I use FAISS's implementation as a reference benchmark and plot out the impact of some variables on performance and memory footprint.

I also add some performance oriented bells and whistles including
- lots of NumPy matrix optimization and some complicated array indexing approaches
- reranking with 4x overretrieval in IVF+PQ
- partitioning -> sorting to avoid needlessly sorting bad matches

You'll need the following packages to run code
- `numpy`
- `scikit-learn`
- `faiss-cpu`
- `matplotlib` 

You can run things like
```
ann.py train --index {flat,ivf,pq}\n
ann.py check --index {flat,ivf,pq,ivfpq,insert}\n
ann.py metric --index {flat,ivf,pq} --metric {accuracy,memory,speed}\n
ann.py plot --index {flat,ivf,pq,insert} --metric {accuracy,memory,speed}
ann.py faiss
```

## Codebase

### `ann.py`

This is the main runner for all the code, with things like training, evaluation, and plotting. See above for commands to run.

### `ann_index/`

This package contains the various implementations of indexes I made for this project.