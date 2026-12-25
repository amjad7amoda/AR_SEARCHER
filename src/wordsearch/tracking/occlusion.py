import numpy as np


def occluded_cells(signature, reference):
    rows, cols = signature[1].shape
    current_ink, current_levels = signature
    reference_ink, reference_levels = reference
    ink_change = (current_ink != reference_ink).reshape(rows, 16, cols, 16)
    delta = (current_levels - reference_levels).astype(np.float32)
    # A local blur spreads the shadow to uncovered neighbors and cancels it
    # inside a wide occluder. Use the majority of cells as a lighting baseline.
    lighting_change = abs(delta - np.median(delta)) > 32
    return (ink_change.mean(axis=(1, 3)) > 0.12) | lighting_change
