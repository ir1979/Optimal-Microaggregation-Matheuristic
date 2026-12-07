import torch

X = torch.randn(10, 5)
pts_i = torch.arange(5)
pts_j = torch.arange(5, 10)
c_i = X[pts_i].mean(dim=0)
c_j = X[pts_j].mean(dim=0)

curr_sse = ((X[pts_i] - c_i)**2).sum() + ((X[pts_j] - c_j)**2).sum()

X_c = X - X.mean(dim=0)
SST = (X_c**2).sum()

# same partition
S_A = X_c[pts_i].sum(dim=0)
norm_SA = (S_A**2).sum()
obj = norm_SA * 10 / (5 * 5)
min_sse = SST - obj

print(f"curr_sse: {curr_sse.item()}")
print(f"min_sse: {min_sse.item()}")
print(f"diff: {curr_sse.item() - min_sse.item()}")

