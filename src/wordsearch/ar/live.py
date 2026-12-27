from pathlib import Path
import copy
import cv2
import numpy as np
import time
from wordsearch.ar.overlay import WordOverlay
from wordsearch.config import SNAPSHOT_DIR
from wordsearch.detection.layout import sampling_grid
from wordsearch.detection.perspective import warp_grid
from wordsearch.preprocessing.pipeline import prepare_frame
from wordsearch.preprocessing.video_source import VideoSource
from wordsearch.recognition.pipeline import recognize_board
from wordsearch.search.words import load_words
from wordsearch.tracking.states import TrackingState
from wordsearch.tracking.tracker import GridTracker
from wordsearch.tracking.tracker import track_board


def run_ar_wordsearch(source=0, words_path=Path("data/words/example.txt"), *, mirror=False, correct=False,
                      debug=False, display=True, max_frames=None, analyze=False, free=False):

    words = load_words(words_path)
    if not words:
        raise ValueError("Provide at least one search word.")
    tracker = GridTracker(words, free)
    overlay = WordOverlay()
    stream = VideoSource(source)
    still = stream.source_type == "image"
    logs = []
    best = None
    if still:
        _, image = stream.read()
        if image is None:
            raise FileNotFoundError(source)
        if not display and max_frames is None:
            max_frames = 12
    paused = False
    last_view = None
    frame_ms = None
    window = "AR Word Search"
    try:
        while max_frames is None or len(logs) < max_frames:
            if not paused:
                read_start = time.perf_counter()
                if stream.source_type == "image_folder":
                    if len(logs) % 12 == 0:
                        ok, image = stream.read()
                        if not ok:
                            break
                        tracker.reset()
                    ok, frame = True, image
                else:
                    ok, frame = (True, image) if still else stream.read()
                read_ms = (time.perf_counter() - read_start) * 1000
                if not ok:
                    break
                started = time.perf_counter()
                raw_frame = frame
                if correct:
                    frame = cv2.flip(frame, 1)
                tracker, metrics = track_board(frame, tracker)
                rendering = time.perf_counter()
                last_view = overlay.draw(
                    frame, tracker, frame_ms or metrics["ms"], debug,
                    mirror=mirror,
                )
                metrics["timing_ms"]["render"] = (time.perf_counter() - rendering) * 1000
                elapsed = (time.perf_counter() - started) * 1000
                frame_ms = elapsed if frame_ms is None else 0.85 * frame_ms + 0.15 * elapsed
                logs.append({**metrics, "total_ms": elapsed, "read_ms": read_ms})
                if analyze:
                    found = sum(v["found"] for v in (tracker.results or {}).values())
                    rank = (tracker.state == TrackingState.TRACK, found, tracker.visible, tracker.blur or 0)
                    if best is None or rank > best[0]:
                        best = rank, frame.copy(), last_view.copy(), len(logs), copy.deepcopy(tracker)
                if still and display and max_frames is None and len(logs) % 12 == 0:
                    paused = True
            if not display:
                continue
            cv2.imshow(window, last_view)
            key = cv2.waitKey(30 if paused else 1) & 255
            if key in (27, ord("q")):
                break
            if key == ord("p"):
                paused = not paused
            if key == ord("r"):
                tracker.reset()
                overlay = WordOverlay()
                paused = False
            if key == ord("n") and free:
                overlay.next_path()
                if paused:  # redraw now, the loop is not doing it
                    last_view = overlay.draw(
                        frame, tracker, frame_ms, debug,
                        mirror=mirror,
                    )
            if key == ord("d"):
                debug = not debug
            if key in (ord("m"), ord("M")):
                mirror = not mirror
                if paused:
                    last_view = overlay.draw(frame, tracker, frame_ms, debug, mirror=mirror)
            if key in (ord("u"), ord("U")):
                correct = not correct
                tracker.reset()
                overlay = WordOverlay()
                paused = False
            if stream.source_type == "camera" and debug and key == ord("b"):
                SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                path = SNAPSHOT_DIR / f"camera_raw_{time.time_ns()}.png"
                print(path if cv2.imwrite(str(path), raw_frame) else "RAW save failed")
                found = sum(v["found"] for v in (tracker.results or {}).values())
                print("Input WxH", frame.shape[1::-1], "grid", (tracker.rows, tracker.cols),
                      "state", tracker.state.value, tracker.reason, "found", found,
                      "frame", tracker.frame_count, "last read", tracker.last_read_frame,
                      "accepted", tracker.accepted_frame, "stable", tracker.stable,
                      "visible", tracker.visible, "sharpness", tracker.blur,
                      "occluded cells", np.count_nonzero(tracker.occluded))
                if tracker.quad is not None and tracker.state != TrackingState.LOST:
                    # Compare fresh reads with identical geometry, without changing votes.
                    gray, _ = prepare_frame(frame)
                    patch, _, _ = warp_grid(gray, tracker.quad, tracker.cols * tracker.cell,
                                            tracker.rows * tracker.cell)
                    grid = sampling_grid(dict(warped=patch, measured=tracker.measured, cell=tracker.cell))
                    for label, sample in (("Current", grid), ("Flipped", cv2.flip(grid, 1))):
                        result = recognize_board(sample, tracker.words, tracker.cell, tracker.free)
                        print(label, "found/exact", result["score"][:2], "rotation", result["rotation"])
            if key == ord("s"):
                SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(SNAPSHOT_DIR / f"ar_{time.time_ns()}.png"), last_view)
    finally:
        stream.release()
        if display:
            cv2.destroyAllWindows()
    if analyze:
        if best is None:
            raise ValueError("No readable frames")
        return best, logs
    return tracker, logs
