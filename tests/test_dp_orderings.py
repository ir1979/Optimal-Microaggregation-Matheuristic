import numpy as np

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

def get_pca_ordering(Xn, group_records, centroids, num_groups, mean_X):
    import numpy as np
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

def get_hamiltonian_ordering(Xn, group_records, centroids, num_groups, mean_X, start_group_idx):
    import numpy as np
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

# Simulate data
np.random.seed(42)
n, d = 100, 2
Xn = np.random.randn(n, d)
labels = np.random.randint(0, 5, size=n)
sort_idx = np.argsort(labels)
sorted_labels = labels[sort_idx]
change_idx = np.flatnonzero(np.diff(sorted_labels)) + 1
split_groups = np.split(sort_idx, change_idx)

centroids = np.zeros((5, d))
group_records = []
for gi, grp in enumerate(split_groups):
    centroids[gi] = Xn[grp].mean(axis=0)
    group_records.append((sorted_labels[grp[0]], grp))

mean_X = Xn.mean(axis=0)

ord1 = get_gnn_ordering(Xn, group_records, centroids, 5, 0, mean_X)
ord2 = get_pca_ordering(Xn, group_records, centroids, 5, mean_X)
ord3 = get_hamiltonian_ordering(Xn, group_records, centroids, 5, mean_X, 0)

print(f"GNN unique check: {len(np.unique(ord1)) == n and len(ord1) == n}")
print(f"PCA unique check: {len(np.unique(ord2)) == n and len(ord2) == n}")
print(f"HAM unique check: {len(np.unique(ord3)) == n and len(ord3) == n}")
