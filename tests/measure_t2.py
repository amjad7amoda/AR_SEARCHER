"""Measure T2 from the repository root with python tests/measure_t2.py."""
import json
from pathlib import Path

import cv2
import numpy as np

from wordsearch.detection.pipeline import detect_grid


DATA = Path("data/test_detection")
OUTPUT = Path("results/T2")
# Row and column counts from the printed puzzles. All current boards are square.
SIZES = {"photo_1": 12, "photo_2": 8, "photo_3": 8, "photo_4": 11, "photo_5": 11,
         "photo_6": 10, "photo_7": 11, "photo_8": 11, "photo_9": 11, "Screenshot (299)": 10}


def check_geometry(grid):
    cells = grid["cell_map"]
    rows, cols, size = cells["n_rows"], cells["n_cols"], cells["cell"]
    centers = cells["centers_img"]
    projected = cv2.perspectiveTransform(centers.reshape(-1, 1, 2), grid["H"])
    residual = projected.reshape(rows, cols, 2) - cells["centers_warp"]
    error = float(np.linalg.norm(residual, axis=2).max())
    neighbors = cells["neighbors"]
    valid = len(neighbors) == rows * cols
    for r, c in np.ndindex(rows, cols):
        expected = {(i, j) for i in range(max(r-1, 0), min(r+2, rows))
                    for j in range(max(c-1, 0), min(c+2, cols)) if (i, j) != (r, c)}
        actual = neighbors.get((r, c), [])
        valid = valid and len(actual) == len(expected) and set(actual) == expected
    return {
        "square_cell_warp": grid["warped"].shape[:2] == (rows * size, cols * size),
        "max_center_roundtrip_error_px": error,
        "centers_consistent": error <= 0.1,
        "neighbors_correct": valid,
    }


def save_example(frame, grid):
    marked = frame.copy()
    cv2.polylines(marked, [grid["quad"].round().astype(np.int32)], True, (0, 170, 0), 4)
    rectified = cv2.cvtColor(grid["warped"], cv2.COLOR_GRAY2BGR)
    panels = [cv2.resize(im, (round(im.shape[1] * 480 / im.shape[0]), 480),
                         interpolation=cv2.INTER_AREA) for im in (marked, rectified)]
    if not cv2.imwrite(str(OUTPUT / "t2-warp.jpg"), cv2.hconcat(panels)):
        raise OSError("Could not save T2 example")


def measure():
    cases = []
    example = False
    for group in ("positive", "negative"):
        files = sorted(p for p in (DATA / group).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files:
            raise ValueError(f"No images in {DATA / group}")
        for path in files:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Unreadable image: {path}")
            label = path.stem.split("_2026-")[0]
            expected = SIZES[label] if group == "positive" else None
            grid, info = detect_grid(frame)
            dims = [grid["layout"][k] for k in ("n_rows", "n_cols")] if grid else None
            case = dict(file=str(path), label=label, group=group, detected=grid is not None,
                        expected_shape=[expected, expected] if expected else None,
                        measured_shape=dims, reason=info["reason"])
            if grid is not None:
                case["geometry"] = check_geometry(grid)
                if label == "photo_9":
                    save_example(frame, grid)
                    example = True
            cases.append(case)
    return cases, example


def report(cases, example):
    positive = [c for c in cases if c["group"] == "positive"]
    negative = [c for c in cases if c["group"] == "negative"]
    found = sum(c["detected"] for c in positive)
    rejected = sum(not c["detected"] for c in negative)
    correct = sum(c["expected_shape"] == c["measured_shape"] for c in positive)
    lines = ['<div dir="rtl" lang="ar">', '', '# نتائج T2 — كشف الشبكة وتقسيمها', '',
             f'اكتُشفت الشبكة في **{found} من {len(positive)}** صور موجبة، '
             f'ورُفضت **{rejected} من {len(negative)}** صور سالبة. '
             f'طابق عدد الصفوف والأعمدة المرجع في **{correct} من {len(positive)}** صور موجبة.',
             '', '## الصور التي تحتوي على شبكة', '',
             'الأبعاد مكتوبة بالصفوف × الأعمدة. يمكن فتح الصورة الأصلية بالضغط على اسمها.', '',
             '| الصورة | المتوقع | المقاس | النتيجة |', '|---|---:|---:|---|']
    for case in positive:
        link = f'[{case["label"]}](<../../{case["file"]}>)'
        expected = ' × '.join(map(str, case["expected_shape"]))
        actual = ' × '.join(map(str, case["measured_shape"] or [])) or '—'
        status = 'تطابق' if expected == actual else ('أبعاد مختلفة' if case["detected"] else 'فاتها الكشف')
        lines.append(f'| {link} | {expected} | {actual} | {status} |')
    lines.extend(['', '## الصور التي يُفترض رفضها', '',
                  '| الصورة | قرار الكاشف | النتيجة |', '|---|---|---|'])
    for case in negative:
        decision = 'اكتشف شبكة | إنذار خاطئ' if case["detected"] else 'لم يكتشف شبكة | رفض صحيح'
        lines.append(f'| [{case["label"]}](<../../{case["file"]}>) | {decision} |')
    lines.extend(['', '## Perspective Warp وCell Map', ''])
    for key, desc in (("square_cell_warp", "أبعاد الصورة المصحّحة توافق شبكة بخلايا مربعة"),
                      ("neighbors_correct", "قائمة جيران كل خلية تطابق مواقع الجيران داخل حدود الرقعة"),
                      ("centers_consistent", "Reprojection Error لمراكز الخلايا إلى الصورة المصحّحة لا يتجاوز 0.1 بكسل")):
        passed = sum(c.get("geometry", {}).get(key, False) for c in positive)
        lines.append(f'- {desc} في {passed} من {found} شبكات مكتشفة.')
    lines.extend(['', 'فحص المراكز يقيس اتساق التحويل وعكسه. قياس الدقة المطلقة لموقع الزوايا يحتاج إحداثيات مرجعية معلّمة يدويًا.'])
    if example:
        lines.extend(['', 'في الصورة 9 يظهر إطار الشبكة بالأخضر على اليسار، وعلى اليمين تظهر الرقعة بعد Perspective Warp.',
                      '', '![كشف حدود الشبكة وتصحيح منظور الصورة التاسعة](t2-warp.jpg)'])
    return '\n'.join([*lines, '', '</div>', ''])


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases, example = measure()
    (OUTPUT / "t2.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "T2.md").write_text(report(cases, example), encoding="utf-8")
