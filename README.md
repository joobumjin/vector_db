# Part 1

## Part 1.2

### Question 1

I expect the search time to roughly scale linearly with respect to the dataset size - each vector in the dataset must be queried once.

For a dataset of size $x$ and comparison time of $t_q$, I expect the average query time to be $xt_q$

# Part 2

## Part 2.2

### Question 2

`MyIndexIVF` uses more memory.

```bash
Evaluating memory of flat...
No trained index locally.
The memory usage of flat index is 5120624.

...

Evaluating memory of ivf...
No trained index locally.
The memory usage of ivf index is 5228232.
```

The extra memory consumption comes from storing the K means clusters. 

### Question 3

As `nprobe` increases (consdering a constant `ncluster`), it seems like the search time increases somewhat quadratically. This might be because as `nprobes` increases, the number of cluster centers to query against might, and consequently the number of relevant base vectors to query against increases (quadratically?)

It looks like `ncluster` adds a linearly scaling term to the complexity. This is caused by each centroid being queried once.

### Question 4

Naturally, using the most probes will yield the highest accuracy. However, it also seems like using less clusters also yields the highest accuracy. This seems to make sense - probing more clusters, with less overall clusters, means its more likely that the cluster we're probing has the actual vector we're looking for! In particular, `ncluster=16` and `nprobe=12` yields the highest possible accuracy.

It seems like `ncluster=32` and `nprobe=8` also gives nearly the same performance, though. Moreover, considering that this combination takes significantly shorter to search means that I might actually find this preferable.

# Part 3

### Question 5

If we allocate `nbits` to represent a centroid per subspace, then we can represent $2^\text{nbits}$ unique centroids.

Each of `m` subvectors uses `nbits` bits to represent the centroid, meaning we can stick them all together to create the compressed vector in `m * nbits` bits

## Part 3.2

### Question 6

The memory requirement scales linearly with `m`. This makes sense! We store a constant number of things per each split `m`. 

Accuracy increases with large `m`'s and larger `nbits`. However, we do also quickly plateau around near 100% accuracy with many different setups, as we can't get more than 100% accuracy. With a larger `m`, we get centroids representing smaller parts of the vector - if we have `m` equal the dimension of the vector (128) and have enough bits for each centroid, we can practically just perfectly reconstruct every vector, though this would also lead to no memory save.

It looks like `nbits` doesn't impact search time very much, as all search time plots for each `nbits` value seems basically identical. However, the search time scales linearly with `m`. This makes sense, as the size of the stored clusters (in our implementation) does not impact the base vector reconstruction process, though we do need to index and stack `m` elements together, leading to the linear scaling with `m`.

Considering that we get practically 100% accuracy with `nbits=7` and `m=32`, but also save considerably on memory (half the memory compared to `m=64`) and on search time (halfved relative to `m=64`), I would probably use this setup.

# Part 4

## Part 4.2

### Question 7

In general, it seems like methods which prioritize query performance generally suffer from slower update costs.

Even with the significantly higher update cost, I would still probably use IVF considering the sheer amount of queries per second.

### Question 8

It seems (roughly) that more data might cause some accuracy drops. This might be because adding a large set of less diverse data might pull and deform several different cluster centers, making the actual desired target base vector harder to find in deformed centroids. 

In real world applications, we might see a lot of similar data, being from a similar underlying subset of the input distribution, be inserted at the same time. In this case, our base vector distribution would undergo a large distribution shift and strongly pull and deform the clusters. 

# Part 5

### Question 9

```bash
Getting faiss query time...
Faiss flat index query time: 0.000184
Faiss ivf index query time: 5.4e-05
Faiss pq index query time: 0.001994
```

It looks like FAISS's PQ index implementation takes roughly about as long as our PQ index.

However, FAISS's IVF is significantly faster. It seems like they might be able to cache the closest cluster centers probed so that they can reuse those for similar query vectors instead of having to fully rerun the cluster center probing.

Additionally, we could also parallelize, particularly over the the distance calculation steps (finding the closest cluster centers and in-cluster base vectors).

Parallelization is also likely key in speeding up flat index query time, as the only operation being done is many different distance calcuations.
