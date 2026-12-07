import numpy as np

labels = np.array([2, 1, 2, 0, 1, 0])
sort_idx = np.argsort(labels)
sorted_labels = labels[sort_idx]
print(f"sort_idx: {sort_idx}")
print(f"sorted_labels: {sorted_labels}")

change_idx = np.flatnonzero(np.diff(sorted_labels)) + 1
print(f"change_idx: {change_idx}")

split_groups = np.split(sort_idx, change_idx)
print(f"split_groups: {split_groups}")
