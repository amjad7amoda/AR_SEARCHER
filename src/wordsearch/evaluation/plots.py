from collections import Counter
import cv2
import matplotlib.pyplot as plt
import numpy as np
from wordsearch.config import ALPHABET
from wordsearch.preprocessing.thresholding import grid_binary_mask
from wordsearch.recognition.segmentation import align_letter_grid
from wordsearch.recognition.segmentation import prepare_cells


def show(images, titles=None, cols=3, figsize=(15, 6)):

    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    for i, ax in enumerate(np.array(axes).ravel()):
        ax.axis("off")
        if i < len(images):
            img = images[i]
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img, cmap="gray")
            if titles:
                ax.set_title(titles[i])
    plt.tight_layout()
    plt.show()


def draw_candidates(frame, candidates):

    output = frame.copy()
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0),
              (0, 255, 255), (255, 0, 255), (255, 255, 0)]

    for i, quad in enumerate(candidates):
        color = colors[i % len(colors)]
        cv2.polylines(output, [quad.astype(np.int32)], True, color, 3)

        x, y = quad[0].astype(int)
        cv2.putText(output, str(i), (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    return output


def draw_cell_map(frame, grid, highlight=None):

    out = frame.copy()
    cm = grid["cell_map"]
    radius = max(3, int(grid["cell_w_src"] * 0.12))

    for r in range(cm["n_rows"]):
        for c in range(cm["n_cols"]):
            x, y = cm["centers_img"][r, c]
            cv2.circle(out, (int(x), int(y)), radius, (0, 200, 0), -1)

    if highlight is not None and highlight in cm["neighbors"]:
        for (r, c) in cm["neighbors"][highlight]:
            x, y = cm["centers_img"][r, c]
            cv2.circle(out, (int(x), int(y)), radius * 2, (255, 0, 0), 3)
        x, y = cm["centers_img"][highlight]
        cv2.circle(out, (int(x), int(y)), radius * 2, (0, 0, 255), 4)

    cv2.polylines(out, [grid["quad"].astype(np.int32)], True, (0, 255, 255), 2)
    return out


def panels(items, cols=3):
    fig, axes = plt.subplots((len(items)+cols-1)//cols, cols, figsize=(16, 4*((len(items)+cols-1)//cols)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, img) in zip(axes.flat, items):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img, cmap="gray")
        ax.set_title(title)
    plt.tight_layout()
    plt.show()


def tracking_report(logs):
    fig, axes = plt.subplots(3,2,figsize=(15,8))
    for ax, key in zip(axes.flat, ["state","total_ms","read_ms","inliers","reprojection_px","blur"]):
        ax.plot(np.arange(1,len(logs)+1),[v[key] for v in logs],marker="." if len(logs)<20 else None)
        ax.set_title(key)
        ax.grid(alpha=.2)
    plt.tight_layout()
    plt.show()
    print("States:",dict(Counter(v["state"] for v in logs)), "Median processing FPS:",round(1000/np.median([v["total_ms"] for v in logs]),1))
    print("Last frame:",logs[-1])


def layout_report(frame, grid):
    layout = grid["layout"]
    image = draw_cell_map(frame,grid)
    w = grid["ocr_warped"]
    aligned = align_letter_grid(w,layout["n_rows"],layout["n_cols"])
    shapes,_ = prepare_cells(w,layout["n_rows"],layout["n_cols"],layout["cell"])
    panels([("Detection mask",grid_binary_mask(frame)[1]),("Quad and centers",image),
            ("Planar warp",grid["warped"]),("OCR input",w),("Aligned",aligned),
            ("Normalized cells",np.block([list(row) for row in shapes]))])
    fig,axes = plt.subplots(2,2,figsize=(15,5))
    for row,key in enumerate(["row","col"]):
        axes[row,0].plot(layout[key+"_profile"])
        axes[row,0].set_title(key+" projection")
        scores = layout[key+"_scores"]
        axes[row,1].bar(list(scores),list(scores.values()))
        axes[row,1].set_title(key+" count scores")
    plt.tight_layout()
    plt.show()
    print("Cell size in pixels:",round(grid["cell_w_src"],1),round(grid["cell_h_src"],1))
    print("Homography:",grid["H"],"Inverse:",grid["H_inv"],sep="\n")


def letter_report(answer, truth=None):
    matrix = answer["matrix"]
    print("Zero-based (row, column). Top 3 similarity scores in %, not probabilities.")
    if truth is None:
        print("No ground truth. Alternatives and low confidence do not confirm errors.")

    def describe(pos, label):
        options = ", ".join(f"{v['letter']} {v['score']:.2%}" for v in answer["candidates"][pos])
        print(f"{pos} read={matrix[pos]} {label} | Top 3: {options or 'unavailable'}"
              f" | confidence={answer['confidence'][pos]:.4f} margin={answer['margins'][pos]:.4f}")

    changes = [(word, pos, alternative) for word, result in answer["words"].items()
               for hit in result["matches"] for pos, _, alternative in hit.get("changes", [])]
    print("Tolerant search substitutions:", len(changes))
    for word, pos, alternative in changes:
        describe(pos, f"alternative={alternative} ({word})")
    if truth is not None:
        errors = [p for p in np.ndindex(matrix.shape) if truth[p] != matrix[p]]
        print("Ground truth mismatches:", len(errors))
        for pos in errors:
            describe(pos, f"expected={truth[pos]}")
    else:
        print("10 lowest-confidence cells")
        for pos in sorted(np.ndindex(matrix.shape), key=lambda p: answer["confidence"][p])[:10]:
            describe(pos, "review")


def recognition_report(answer, reference=None):
    matrix,conf = answer["matrix"],answer["confidence"]
    print("Rows × columns:",matrix.shape,"Rotation:",answer["rotation"])
    for row in matrix:
        print(" ".join(row))
    fig,axs = plt.subplots(1,2,figsize=(16,7))
    for ax,data,title in zip(axs,[conf,answer["margins"]],["Confidence","Top 1 − Top 2"]):
        im = ax.imshow(data,cmap="viridis",vmin=0,vmax=1 if data is conf else None)
        for pos in np.ndindex(matrix.shape):
            ax.text(pos[1],pos[0],matrix[pos],ha="center",va="center",color="white" if im.norm(data[pos])<.6 else "black",fontsize=min(12,240/max(matrix.shape)))
        ax.set_title(title)
        fig.colorbar(im,ax=ax,shrink=.65)
    plt.tight_layout()
    plt.show()
    print("Mean confidence:",round(float(conf.mean()),3))
    counts = np.zeros((27,27),int)
    labels = ALPHABET+"?"
    if reference is not None:
        truth = np.array([list(row) for row in reference])
        if truth.shape != matrix.shape:
            raise ValueError(f"Expected reference shape {matrix.shape}")
        pairs = zip(truth.flat,matrix.flat)
        print("Accuracy:",np.mean(truth==matrix),"Top 3:",np.mean([any(v["letter"]==truth[p] for v in answer["candidates"][p]) for p in np.ndindex(matrix.shape)]))
        title = "Confusion matrix | True vs predicted"
    else:
        pairs = [(v[0]["letter"],v[1]["letter"]) for v in answer["candidates"].values() if len(v)>1]
        title = "Candidate pairs | Top 1 vs Top 2 (no ground truth)"
    letter_report(answer, truth if reference is not None else None)
    for a,b in pairs:
        counts[labels.index(a),labels.index(b)] += 1
    fig,axes = plt.subplots(1,2,figsize=(16,7))
    axes[0].imshow(counts,cmap="Blues")
    axes[0].set_xticks(range(27),list(labels))
    axes[0].set_yticks(range(27),list(labels))
    for r,c in zip(*np.nonzero(counts)):
        axes[0].text(c,r,str(counts[r,c]),ha="center",va="center",color="white" if counts[r,c]>counts.max()/2 else "black")
    axes[0].set_title(title)
    axes[1].hist(conf.ravel(),bins=np.linspace(0,1,21))
    axes[1].set_title("Confidence distribution")
    plt.tight_layout()
    plt.show()
    return counts
