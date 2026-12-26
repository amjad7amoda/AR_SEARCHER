"""Optional regression run from repository root against the trusted local notebook."""
import ast
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from wordsearch import load_words, solve_frame
from wordsearch.ar.live import run_ar_wordsearch
from wordsearch.evaluation.metrics import summarize_frames

EASY = "CAT BOOK HAPPY DOG SUN TREE LIGHT PEN".split()
NATURE = "FLOWER FOREST RIVER BUTTERFLY STREAM BIRD DAISY GARDEN RAIN ROSE TREE LAVENDER".split()
READING = load_words("data/words/words.txt")
EXAMPLE = load_words("data/words/example_words.txt")
# Printed rows, transcribed from the four English puzzle designs.
ROWS = {
    "easy": "CATBOOKT HAPPYDOG SUNTREEN FAMILYOW TABLEMOO COMBRAIN LIGHTHOM PENHOUSE",
    "nature": "RXPEERTYYIG RSTREAMSSPQ AYBIRDFEIZI ILNGEWYSALL NFKTFMJODZA MRUSAKCRGAV LEREGARDENE FTIRREWOLFN BTVOZAIYQND EUEFEHXMPBE DBRXAJYUDHR",
    "reading": "YEOPOETRYNL RLAKYZYNJWA AGURRVPOKJN RSTAOLAVCNR BKHMTRGEHOU IXOKSVELAIO LXROCLSWPTJ EHBODSKKTCR BLXBUWOXEIV QAIXBPOBRFL READRMBSEOA",
    "example": "ELSBKQGBCN NGCHCERNBS DHDUUSRBSS MBHEBRMNEJ CAMERAROEN PERDTESIJL IRVRTFDSSS XUILGLDIRW EXICSBTVGP LFVRRENROC",
}
LISTS = {"easy": EASY, "nature": NATURE, "reading": READING, "example": EXAMPLE,
         "unsupported": EXAMPLE, "positive": EXAMPLE, "negative": EXAMPLE}


def reference():
    # Run only the trusted export function, never notebook demos or live inputs.
    path = Path("Main_Project.ipynb")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    scope = {"Path": Path, "__name__": "notebook_reference"}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "export_ar_wordsearch":
                exec(compile(ast.Module([node], []), str(path), "exec"), scope)
                with TemporaryDirectory() as folder:
                    module = scope["export_ar_wordsearch"](folder, path)
                    exec(compile(module.read_text(encoding="utf-8"), str(module), "exec"), scope)
                return scope
    raise RuntimeError("Missing export_ar_wordsearch in Main_Project.ipynb")


def cases():
    designs = "unsupported easy easy reading reading example nature nature nature".split()
    positive = Path("data/test_detection/positive")
    for i, design in enumerate(designs, 1):
        yield next(positive.glob(f"photo_{i}_*.jpg")), design
    for path in sorted(positive.glob("Screenshot*.png")):
        yield path, "positive"
    yield Path("data/en_grids/nnnn.jpg"), "reading"
    for path in sorted(Path("data/snapshots").glob("iriun_raw*.png")):
        yield path, "reading"
    for path in sorted(Path("data/test_detection/negative").glob("Screenshot*.png")):
        yield path, "negative"


def compare_image(nb, path, design):
    frame = cv2.imread(str(path))
    if path.name.startswith("iriun_raw"):
        frame = cv2.flip(frame, 1)
    words = LISTS[design]
    grid, _ = nb["detect_grid"](frame)
    result = solve_frame(frame, words)
    answer = result["solution"]
    if grid is None or answer is None:
        return dict(design=design, parity=(grid is None and answer is None), detected=answer is not None)
    old = nb["recognize_board"](grid["ocr_warped"], words)
    parity = (all(np.array_equal(old[k], answer[k]) for k in ("matrix", "confidence", "margins"))
              and all(old[k] == answer[k] for k in ("rotation", "words", "candidates")))
    matrix = answer["matrix"]
    record = dict(design=design, parity=parity, detected=True, shape=matrix.shape,
                  rows=["".join(row) for row in matrix],
                  status={w: hit["status"] for w, hit in answer["words"].items()})
    if design in ROWS:
        truth = np.array([list(row) for row in ROWS[design].split()])
        record["correct"] = int((matrix == truth).sum()) if matrix.shape == truth.shape else 0
        record["cells"] = truth.size
        expected = nb["search_words"](truth, words)
        def paths(item):
            return {tuple(hit["cells"]) for hit in item["matches"]}
        record["wrong_paths"] = [w for w in words if paths(expected[w]) != paths(answer["words"][w])]
    return record


def compare_video(nb, path, words):
    old, baseline = nb["run_ar_wordsearch"](path, words, display=False, analyze=True)
    best, logs = run_ar_wordsearch(path, words, display=False, analyze=True)
    a, b = old[-1], best[-1]
    return dict(**summarize_frames(logs), shape=b.matrix.shape,
                parity=np.array_equal(a.matrix, b.matrix) and a.results == b.results
                and [x["state"] for x in baseline] == [x["state"] for x in logs],
                status={w: hit["status"] for w, hit in b.results.items()})


if __name__ == "__main__":
    cv2.setNumThreads(3)
    notebook = reference()
    results = {str(p): compare_image(notebook, p, design) for p, design in cases()}
    for name, words in [("test_video", EXAMPLE), ("test_video_2", READING)]:
        path = Path("data/videos", name + ".mp4")
        results[str(path)] = compare_video(notebook, path, words)
    print(json.dumps(results, indent=2))
    assert all(r["parity"] for r in results.values())
