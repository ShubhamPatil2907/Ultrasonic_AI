import numpy as np

def aggregate_bevs(bev_buffer):
    """Compute summed BEV from buffered frames."""
    return np.sum(np.stack(bev_buffer, axis=0), axis=0)

def aggregate_points(points_buffer):
    """
    Concatenate recent 3D echo points from multiple frames.

    Equivalent to summing BEVs — it accumulates all echo locations
    from the temporal buffer without averaging.
    """
    if len(points_buffer) == 0:
        return np.empty((0, 3))
    return np.vstack(points_buffer)