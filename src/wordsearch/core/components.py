import numpy as np


def connected_components(image, connectivity=8):
    """Label nonzero pixels with 4 or 8 connectivity. The count includes background."""
    foreground = np.asarray(image) != 0
    if foreground.ndim != 2 or connectivity not in (4, 8):
        raise ValueError("Expected a 2D image and connectivity 4 or 8.")

    # Choose side neighbors and optional diagonals.
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        neighbors += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    rows, cols = foreground.shape
    labels = np.zeros((rows, cols), dtype=np.int32)
    count = 0

    # Start a new component at each unvisited foreground pixel.
    for r, c in zip(*np.nonzero(foreground)):
        if labels[r, c] != 0:
            continue
        count += 1
        labels[r, c] = count
        stack = [(r, c)]

        # Visit every neighbor connected to the same object.
        while stack:
            y, x = stack.pop()
            for dy, dx in neighbors:
                nr, nc = y + dy, x + dx
                if 0 <= nr < rows and 0 <= nc < cols:
                    if foreground[nr, nc] and labels[nr, nc] == 0:
                        labels[nr, nc] = count
                        stack.append((nr, nc))

    return count + 1, labels


def ordered_labels(labels):
    """Renumber components by first appearance, preserving zero as background."""
    ids, first = np.unique(labels, return_index=True)
    order = ids[np.argsort(first)]
    objects = order[order != 0]
    mapping = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    mapping[objects] = np.arange(1, len(objects) + 1)
    return mapping[labels]
