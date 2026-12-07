import torch

from optimal import solve_2partition_batch


def test_solve_2partition_batch_handles_large_candidate_sets():
    X = torch.arange(200, dtype=torch.float32).reshape(100, 2)
    records_list = [
        torch.arange(16, dtype=torch.long),
        torch.arange(16, 32, dtype=torch.long),
    ]

    results = solve_2partition_batch(X, records_list, k=3, kmax=8)

    assert len(results) == 2
    for pos, min_sse in results:
        assert isinstance(min_sse, float)
        if pos is not None:
            assert len(pos) >= 1
