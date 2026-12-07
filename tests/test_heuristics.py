import numpy as np

def mdav(data, k):
    remaining_indices = list(range(len(data)))
    clusters = []
    while len(remaining_indices) >= 3 * k:
        centroid = np.mean(data[remaining_indices], axis=0)
        dists_to_centroid = np.sum((data[remaining_indices] - centroid)**2, axis=1)
        r_idx = remaining_indices[np.argmax(dists_to_centroid)]
        
        dists_to_r = np.sum((data[remaining_indices] - data[r_idx])**2, axis=1)
        s_idx = remaining_indices[np.argmax(dists_to_r)]
        
        dists_to_r = np.sum((data[remaining_indices] - data[r_idx])**2, axis=1)
        nearest_to_r_local = np.argsort(dists_to_r)[:k]
        cluster_r = [remaining_indices[i] for i in nearest_to_r_local]
        remaining_indices = [idx for idx in remaining_indices if idx not in cluster_r]
        
        dists_to_s = np.sum((data[remaining_indices] - data[s_idx])**2, axis=1)
        nearest_to_s_local = np.argsort(dists_to_s)[:k]
        cluster_s = [remaining_indices[i] for i in nearest_to_s_local]
        remaining_indices = [idx for idx in remaining_indices if idx not in cluster_s]
        
        clusters.append(cluster_r)
        clusters.append(cluster_s)
        
    if len(remaining_indices) >= 2 * k:
        centroid = np.mean(data[remaining_indices], axis=0)
        dists_to_centroid = np.sum((data[remaining_indices] - centroid)**2, axis=1)
        r_idx = remaining_indices[np.argmax(dists_to_centroid)]
        
        dists_to_r = np.sum((data[remaining_indices] - data[r_idx])**2, axis=1)
        nearest_to_r_local = np.argsort(dists_to_r)[:k]
        cluster_r = [remaining_indices[i] for i in nearest_to_r_local]
        remaining_indices = [idx for idx in remaining_indices if idx not in cluster_r]
        
        clusters.append(cluster_r)
        clusters.append(remaining_indices)
    elif len(remaining_indices) > 0:
        clusters.append(remaining_indices)
        
    return clusters

def dp_1d_microaggregation(ordered_data, ordered_indices, k):
    n = len(ordered_data)
    if n < k:
        return [ordered_indices]
        
    prefix_sum = np.zeros((n + 1, ordered_data.shape[1]))
    prefix_sq_sum = np.zeros(n + 1)
    
    for i in range(n):
        prefix_sum[i+1] = prefix_sum[i] + ordered_data[i]
        prefix_sq_sum[i+1] = prefix_sq_sum[i] + np.sum(ordered_data[i]**2)
        
    def get_sse(i, j):
        count = j - i + 1
        s = prefix_sum[j+1] - prefix_sum[i]
        sq = prefix_sq_sum[j+1] - prefix_sq_sum[i]
        return sq - np.sum(s**2) / count

    dp = np.full(n + 1, np.inf)
    dp[0] = 0
    pointers = np.zeros(n + 1, dtype=int)
    
    for i in range(k, n + 1):
        min_j = max(0, i - 2*k + 1)
        if i == n and n >= 2*k:
            min_j = max(0, i - 2*k + 1)
        for j in range(i - k, min_j - 1, -1):
            if dp[j] != np.inf:
                cost = dp[j] + get_sse(j, i - 1)
                if cost < dp[i]:
                    dp[i] = cost
                    pointers[i] = j
                    
    clusters = []
    curr = n
    while curr > 0:
        prev = pointers[curr]
        if curr - prev < k and len(clusters) > 0:
            # Should not happen with proper bounds, but just in case
            clusters[-1] = [ordered_indices[idx] for idx in range(prev, curr)] + clusters[-1]
        else:
            clusters.append([ordered_indices[idx] for idx in range(prev, curr)])
        curr = prev
    clusters.reverse()
    return clusters

def nearest_point_next_dp(data, k):
    n = len(data)
    unvisited = set(range(n))
    centroid = np.mean(data, axis=0)
    dists = np.sum((data - centroid)**2, axis=1)
    start_node = np.argmax(dists)
    
    ordering = [start_node]
    unvisited.remove(start_node)
    
    curr = start_node
    while unvisited:
        # Vectorized distance computation for speed
        unv_list = list(unvisited)
        d = np.sum((data[unv_list] - data[curr])**2, axis=1)
        nearest = unv_list[np.argmin(d)]
        ordering.append(nearest)
        unvisited.remove(nearest)
        curr = nearest
        
    ordered_data = data[ordering]
    return dp_1d_microaggregation(ordered_data, ordering, k)

def pca_dp(data, k):
    centered = data - np.mean(data, axis=0)
    cov = np.cov(centered, rowvar=False)
    if data.shape[1] == 1:
        eigvecs = np.array([[1.0]])
    else:
        eigvals, eigvecs = np.linalg.eigh(cov)
    pc1 = eigvecs[:, np.argmax(eigvals)]
    projections = np.dot(centered, pc1)
    ordering = np.argsort(projections).tolist()
    ordered_data = data[ordering]
    return dp_1d_microaggregation(ordered_data, ordering, k)

def compute_sse(data, clusters):
    sse = 0.0
    for cluster in clusters:
        points = data[cluster]
        centroid = np.mean(points, axis=0)
        sse += np.sum((points - centroid)**2)
    return sse

np.random.seed(42)
data = np.random.randn(100, 2)
print("MDAV SSE:", compute_sse(data, mdav(data, 5)))
print("NPN+DP SSE:", compute_sse(data, nearest_point_next_dp(data, 5)))
print("PCA+DP SSE:", compute_sse(data, pca_dp(data, 5)))
