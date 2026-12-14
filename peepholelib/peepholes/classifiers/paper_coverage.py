"""Coverage in Eqs. 5–7. Rows are clusters, columns are annotated classes."""
import torch


def coverage(counts, threshold=0.8):
    if counts.ndim != 2 or not counts.numel() or (counts < 0).any():
        raise ValueError("Expected a nonempty nonnegative contingency table")
    sizes = counts.sum(1, keepdim=True)
    u = counts.double() / sizes.clamp_min(1)
    # Keep the empirical table intact. Exclude singletons only from scoring.
    hits = (sizes > 1) & (u >= threshold)
    cl = hits.any(0).double().mean().item()
    ck = hits.any(1).double().mean().item()
    return u, dict(CL=cl, CK=ck, coverage=2*cl*ck/(cl+ck) if cl+ck else 0.)
