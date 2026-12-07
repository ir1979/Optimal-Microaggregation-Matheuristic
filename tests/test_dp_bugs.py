import numpy as np
import sys

def get_pca_ordering(Xn, group_records, centroids, num_groups, mean_X):
    dists_to_mean = np.sum((centroids - mean_X)**2, axis=1)
    farthest_1 = np.argmax(dists_to_mean)
    dists_from_farthest = np.sum((centroids - centroids[farthest_1])**2, axis=1)
    farthest_2 = np.argmax(dists_from_farthest)
    
    v = centroids[farthest_2] - centroids[farthest_1]
    v_norm = np.linalg.norm(v)
    if v_norm > 1e-9:
        v = v / v_norm
    else:
        v = np.ones_like(v)
        
    projections = np.dot(centroids - mean_X, v)
    ordered_groups = np.argsort(projections)
    
    ordered_indices = []
    for g in ordered_groups:
        _, idx = group_records[g]
        proj_recs = np.dot(Xn[idx] - mean_X, v)
        local_order = np.argsort(proj_recs)
        ordered_indices.extend(idx[local_order])
        
    return ordered_indices

def get_gnn_ordering(Xn, group_records, centroids, num_groups, start_group_idx, mean_X):
    visited_groups = np.zeros(num_groups, dtype=bool)
    ordered_indices = []
    curr_group_idx = start_group_idx
    ref_pt = mean_X
    
    for _ in range(num_groups):
        visited_groups[curr_group_idx] = True
        l, idx = group_records[curr_group_idx]
        num_recs = len(idx)
        visited_recs = np.zeros(num_recs, dtype=bool)
        local_order = []
        
        curr_rec_local = np.argmin(np.sum((Xn[idx] - ref_pt)**2, axis=1))
        local_order.append(idx[curr_rec_local])
        visited_recs[curr_rec_local] = True
        
        for _ in range(1, num_recs):
            last_rec_val = Xn[idx[curr_rec_local]]
            dists = np.sum((Xn[idx] - last_rec_val)**2, axis=1)
            dists[visited_recs] = float('inf')
            curr_rec_local = np.argmin(dists)
            local_order.append(idx[curr_rec_local])
            visited_recs[curr_rec_local] = True
            
        ordered_indices.extend(local_order)
        ref_pt = Xn[local_order[-1]]
        
        if not all(visited_groups):
            dists_groups = np.sum((centroids - ref_pt)**2, axis=1)
            dists_groups[visited_groups] = float('inf')
            curr_group_idx = np.argmin(dists_groups)
            
    return np.array(ordered_indices)

def get_hamiltonian_ordering(Xn, group_records, centroids, num_groups, mean_X, start_group_idx):
    visited_groups = np.zeros(num_groups, dtype=bool)
    path = [start_group_idx]
    visited_groups[start_group_idx] = True
    curr = start_group_idx
    for _ in range(1, num_groups):
        best_j = -1
        best_dist = np.inf
        for j in range(num_groups):
            if not visited_groups[j]:
                dist = np.sum((centroids[curr] - centroids[j])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_j = j
        curr = best_j
        path.append(curr)
        visited_groups[curr] = True
        
    improved = True
    while improved:
        improved = False
        for i in range(1, num_groups - 1):
            for j in range(i + 1, num_groups):
                if j - i == 1:
                    continue
                node_i1 = path[i-1]
                node_i = path[i]
                node_j1 = path[j-1]
                node_j = path[j] if j < num_groups else -1
                
                d1 = np.sum((centroids[node_i1] - centroids[node_i])**2)
                if node_j != -1:
                    d1 += np.sum((centroids[node_j1] - centroids[node_j])**2)
                
                d2 = np.sum((centroids[node_i1] - centroids[node_j1])**2)
                if node_j != -1:
                    d2 += np.sum((centroids[node_i] - centroids[node_j])**2)
                    
                if d2 < d1 - 1e-6:
                    path[i:j] = path[i:j][::-1]
                    improved = True
                    
    ordered_indices = []
    for g in path:
        _, idx = group_records[g]
        if len(ordered_indices) > 0:
            ref_pt = Xn[ordered_indices[-1]]
        else:
            ref_pt = mean_X
            
        num_recs = len(idx)
        visited_recs = np.zeros(num_recs, dtype=bool)
        local_order = []
        
        curr_rec_local = np.argmin(np.sum((Xn[idx] - ref_pt)**2, axis=1))
        local_order.append(idx[curr_rec_local])
        visited_recs[curr_rec_local] = True
        curr_pt = Xn[idx[curr_rec_local]]
        
        for _ in range(1, num_recs):
            best_r = -1
            best_dist_r = np.inf
            for r in range(num_recs):
                if not visited_recs[r]:
                    dist_r = np.sum((Xn[idx[r]] - curr_pt)**2)
                    if dist_r < best_dist_r:
                        best_dist_r = dist_r
                        best_r = r
            if best_r != -1:
                curr_pt = Xn[idx[best_r]]
                local_order.append(idx[best_r])
                visited_recs[best_r] = True
            
        ordered_indices.extend(local_order)
        
    return ordered_indices

def run_dp_numba(n, k, cum_norm, cum_coord):
    INF = np.inf
    dp = np.full(n + 1, INF)
    dp[0] = 0.0
    pred = np.full(n + 1, -1, dtype=np.int32)

    for i in range(1, n + 1):
        lo = max(0, i - (2 * k - 1))
        hi = i - k
        for j in range(lo, hi + 1):
            sz = i - j
            norm_sum = cum_norm[i] - cum_norm[j]
            coord_sum = cum_coord[i] - cum_coord[j]
            dot_val = np.dot(coord_sum, coord_sum)
            val = dp[j] + (norm_sum - dot_val / sz)
            if val < dp[i]:
                dp[i] = val
                pred[i] = j
                
    return dp, pred

def test_dp_strategy(strategy):
    np.random.seed(42)
    n, d = 1000, 5
    k = 3
    Xn = np.random.randn(n, d)
    labels = np.random.randint(0, n//k, size=n)
    
    unique_labels = np.unique(labels)
    num_groups = len(unique_labels)
    sort_idx = np.argsort(labels)
    sorted_labels = labels[sort_idx]
    change_idx = np.flatnonzero(np.diff(sorted_labels)) + 1
    split_groups = np.split(sort_idx, change_idx)
    
    centroids = np.zeros((num_groups, d))
    group_records = []
    for gi, grp in enumerate(split_groups):
        centroids[gi] = Xn[grp].mean(axis=0)
        group_records.append((sorted_labels[grp[0]], grp))
        
    mean_X = Xn.mean(axis=0)
    
    if strategy == 'pca':
        ordered_indices = get_pca_ordering(Xn, group_records, centroids, num_groups, mean_X)
    elif strategy == 'gnn':
        ordered_indices = get_gnn_ordering(Xn, group_records, centroids, num_groups, 0, mean_X)
    elif strategy == 'ham':
        ordered_indices = get_hamiltonian_ordering(Xn, group_records, centroids, num_groups, mean_X, 0)
        
    Xn_sq_norms = np.sum(Xn**2, axis=1)
    cum_norm = np.zeros(n + 1)
    cum_coord = np.zeros((n + 1, d))
    sq_norms = Xn_sq_norms[ordered_indices]
    cum_norm[1:] = np.cumsum(sq_norms)
    Xn_ordered = Xn[ordered_indices]
    cum_coord[1:] = np.cumsum(Xn_ordered, axis=0)
    
    dp, pred = run_dp_numba(n, k, cum_norm, cum_coord)
    
    new_labels = np.full(n, -1, dtype=int)
    label = 0
    i = n
    while i > 0:
        j = pred[i]
        new_labels[np.array(ordered_indices)[j:i]] = label
        label += 1
        i = j
        
    if -1 in new_labels:
        print(f"{strategy} BUG: Some points were left with label -1")
    if dp[n] == np.inf:
        print(f"{strategy} BUG: dp[n] is INF, partition failed")
    
    print(f"{strategy} passed, missing points: {np.sum(new_labels == -1)}")

test_dp_strategy('pca')
test_dp_strategy('gnn')
test_dp_strategy('ham')

