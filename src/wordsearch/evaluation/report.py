from wordsearch import backend
from collections import Counter
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from wordsearch.ar.live import run_ar_wordsearch
from wordsearch.config import AR_COLORS
from wordsearch.config import ASPECT_WEIGHT
from wordsearch.detection.pipeline import detect_grid
from wordsearch.evaluation.metrics import calculate_psnr
from wordsearch.evaluation.plots import layout_report
from wordsearch.evaluation.plots import panels
from wordsearch.evaluation.plots import recognition_report
from wordsearch.evaluation.plots import tracking_report
from wordsearch.preprocessing.filters import FILTERS
from wordsearch.preprocessing.filters import motion_blur
from wordsearch.preprocessing.pipeline import prepare_frame
from wordsearch.preprocessing.thresholding import grid_binary_mask
from wordsearch.preprocessing.thresholding import threshold_cell
from wordsearch.preprocessing.video_source import VideoSource
from wordsearch.recognition.matching import match_grid
from wordsearch.recognition.matching import recognize_grid
from wordsearch.recognition.pipeline import recognize_board
from wordsearch.recognition.segmentation import letter_grid_bounds
from wordsearch.recognition.segmentation import prepare_cells
from wordsearch.recognition.templates import get_templates
from wordsearch.tracking.states import TrackingState
from wordsearch.utils.geometry import planar_centers
from wordsearch.utils.timing import measure_execution_time


def compare_features(grid, answer, reference=None):
    rows,cols = answer["matrix"].shape
    aligned = np.rot90(grid["ocr_warped"],answer["rotation"]//90)
    scores = []
    for size in (48,32,24,16,12):
        small = cv2.resize(aligned,(cols*size,rows*size),interpolation=cv2.INTER_AREA)
        shapes,ratios = prepare_cells(small,rows,cols,size)
        values = []
        for weight in (0,ASPECT_WEIGHT):
            predicted,confidence,_,_ = recognize_grid(match_grid(shapes,ratios,*get_templates(),weight),shapes)
            values.append(confidence.mean() if reference is None else (predicted==np.array([list(r) for r in reference])).mean())
        scores.append((size,*values))
    x,a,b = np.array(scores).T
    plt.figure(figsize=(8,3))
    plt.plot(x,a,"o-",label="NCC")
    plt.plot(x,b,"o-",label="NCC + aspect")
    plt.xlabel("Cell width (px)")
    plt.ylabel("Mean confidence" if reference is None else "Accuracy")
    plt.legend()
    plt.show()
    return scores


def preprocessing_report(frame):
    gray, small = prepare_frame(frame)
    rng = np.random.default_rng(42)
    noisy = np.clip(gray.astype(float) + rng.normal(0, 15, gray.shape), 0, 255).astype(np.uint8)
    salt = gray.copy()
    p = rng.random(gray.shape)
    salt[p < .02], salt[p > .98] = 0, 255

    items = [("Input",frame),("Gray",gray),("Downscaled",small),
             ("Otsu",threshold_cell(gray)),("Adaptive",threshold_cell(gray,"adaptive")),
             ("Motion blur",motion_blur(gray))]
    scores = {}
    for kind, img in [("Gaussian noise",noisy),("Salt & pepper",salt)]:
        items.append((kind,img))
        for name,fn in FILTERS.items():
            filtered,ms = measure_execution_time(fn,img)
            db = calculate_psnr(gray,filtered)
            scores[kind,name] = (db,ms)
            items.append((f"{name} | {db:.1f} dB | {ms:.2f} ms",filtered))
    panels(items, 4)
    return scores


def analyze_media(media, words, reference=None, max_frames=None):
    best, logs = run_ar_wordsearch(media, words, debug=True, display=False,
                                   max_frames=max_frames, analyze=True)
    _, frame, view, index, tracker = best
    print("Selected frame:", index, "of", len(logs))
    if not isinstance(media, int) and Path(media).suffix.lower() in VideoSource.IMAGE_EXTENSIONS:
        print("Still image repeated for tracking stabilization")
    report = dict(tracker=tracker, logs=logs, frame=frame, frame_index=index,
                  overlay=view, filters=preprocessing_report(frame))
    tracking_report(logs)

    print("Selected-frame detection and layout diagnostics only")
    grid, info = detect_grid(frame)
    report.update(grid=grid, detection=info)
    print(info)
    if grid is not None:
        layout_report(frame, grid)

    if tracker.state == TrackingState.TRACK:
        source = "TRACK"
        answer = dict(matrix=tracker.matrix, words=tracker.results, rotation=90 * tracker.rotation,
                      confidence=tracker.confidence, margins=tracker.margins,
                      candidates=tracker.candidates, mean_scores=tracker.mean_scores)
        print(f"TRACK | {tracker.votes.maxlen} readings accepted at frame {tracker.accepted_frame}"
              f" | projected on frame {index}")
    else:
        source = "Single-frame"
        print("No TRACK snapshot. Single-frame fallback only.")
        if grid is None:
            print("No grid detected. No solution available.")
            panels([("Input", frame), ("Detection mask", grid_binary_mask(frame)[1])], 2)
            return report
        layout = grid["layout"]
        answer = recognize_board(grid["ocr_warped"], tracker.words, layout["cell"])
        print("Ambiguous orientation:", answer["ambiguous"])
        layer = frame.copy()
        bounds = letter_grid_bounds(grid["ocr_warped"], layout["n_rows"], layout["n_cols"])
        physical = planar_centers(layout["measured"], bounds, layout["n_rows"],
                                  layout["n_cols"], layout["cell"])
        for i, result in enumerate(answer["words"].values()):
            for hit in result["matches"]:
                centers = np.float32([physical[pos] for pos in hit["original_cells"]])
                points = backend.project_points(centers[None], grid["H_inv"])[0].round().astype(int)
                cv2.polylines(layer, [points.astype(np.int32)], False, AR_COLORS[i % len(AR_COLORS)],
                         max(2, round(grid["cell_w_src"]*.3)), cv2.LINE_AA)
        view = cv2.addWeighted(layer, .55, frame, .45, 0)
        report["overlay"] = view

    report.update(solution=answer, source=source)
    counts = recognition_report(answer, reference)
    report["confusion" if reference is not None else "candidate_pairs"] = counts
    results = answer["words"]
    statuses = Counter(v["status"] for v in results.values())
    report["summary"] = {s: statuses[s] for s in ("exact", "uncertain", "ambiguous", "not_found")}
    print(source, report["summary"])
    for word, value in results.items():
        print(word, value["status"], [(m["direction"], m["cells"]) for m in value["matches"]])
    print("Found", sum(v["found"] for v in results.values()), "/", len(results))
    panels([("Selected frame", frame), (source + " paths", view)], 2)
    if grid is not None and (source == "Single-frame" or
                             (grid["layout"]["n_rows"], grid["layout"]["n_cols"]) == (tracker.rows, tracker.cols)):
        print("Separate single-frame feature experiment. Excluded from the solution.")
        report["features"] = compare_features(grid, answer, reference)
    return report
