"""Run from the repository root with python tests/measure_t1.py."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from wordsearch.detection.pipeline import detect_grid
from wordsearch.ar.live import run_ar_wordsearch
from wordsearch.evaluation.metrics import calculate_psnr, summarize_frames, test_frame
from wordsearch.preprocessing.filters import FILTERS, motion_blur
from wordsearch.preprocessing.thresholding import threshold_cell


WORDS_PATH = Path("data/words/example.txt")


def grid_detected(frame):
    grid, _ = detect_grid(frame)
    return grid is not None


def preprocessing():
    clean = cv2.cvtColor(test_frame("data/en_grids/example_1.png"), cv2.COLOR_BGR2GRAY)
    noise = np.random.default_rng(42).normal(0, 15, clean.shape)
    noisy = np.clip(clean + noise, 0, 255).astype(np.uint8)
    shaded = (clean * np.linspace(.25, 1, clean.shape[1])).astype(np.uint8)

    def detect(gray):
        return grid_detected(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

    salt_pepper = clean.copy()
    rng = np.random.default_rng(42)
    pairs = round(clean.size * .025)
    indices = rng.choice(clean.size, 2 * pairs, replace=False)
    salt_pepper.flat[indices[:pairs]] = 0
    salt_pepper.flat[indices[pairs:]] = 255

    def compare(noisy):
        rows = []
        for name, run_filter in FILTERS.items():
            run_filter(noisy)
            times = []
            for _ in range(20):
                start = perf_counter()
                filtered = run_filter(noisy)
                times.append((perf_counter() - start) * 1000)
            rows.append({
                "filter": name,
                "median_filter_ms": round(median(times), 3),
                "psnr_db": round(calculate_psnr(clean, filtered), 2),
            })
        return {"noisy": {"psnr_db": round(calculate_psnr(clean, noisy), 2)},
                "filters": rows}

    return {
        **compare(noisy),
        "salt_and_pepper": {"noise_fraction": 2 * pairs / clean.size, **compare(salt_pepper)},
        "uneven_light": {
            "without_threshold": detect(shaded),
            **{name: detect(255 - threshold_cell(shaded, name)) for name in ("otsu", "adaptive")},
        },
        "horizontal_motion_blur_17px": detect(motion_blur(clean, length=17)),
    }

def video_timing():
    path = "data/videos/test_video.mp4"
    source = cv2.VideoCapture(path)
    try:
        width = int(source.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(source.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        source.release()
    _, logs = run_ar_wordsearch(path, WORDS_PATH, display=False)
    return {
        "video": path, "width_px": width, "height_px": height,
        "frames": len(logs), "median_fps": round(summarize_frames(logs)["median_fps"], 2),
    }

def report(data):
    prep = data["preprocessing"]
    video = data["video"]

    def status(detected):
        return "نعم" if detected else "لا"

    lines = [
        "# نتائج تجارب T1",
        "",
        "## Gaussian Noise وFilters",
        "",
        f'بعد إضافة Gaussian Noise بانحراف معياري 15، بلغ PSNR قبل تطبيق أي فلتر '
        f'{prep["noisy"]["psnr_db"]} dB مقارنة بالصورة النظيفة.',
        "",
        "الزمن هو Median لزمن 20 تشغيلًا للفلتر وحده بعد تشغيل تمهيدي.",
        "",
        "| الفلتر | زمن الفلتر (ms) | PSNR (dB) |",
        "|---|---:|---:|",
    ]
    for row in prep["filters"]:
        lines.append(f'| {row["filter"]} | {row["median_filter_ms"]} | {row["psnr_db"]} |')
    sp = prep["salt_and_pepper"]
    lines.extend(["", "## Salt-and-Pepper Noise", "",
                  f'على نفس صورة example_1.png، استُبدلت قيم {sp["noise_fraction"]:.0%} من مواقع البكسلات، '
                  'نصفها بالأسود ونصفها بالأبيض. استُخدمت نفس الصورة النظيفة مرجعًا للـPSNR.',
                  "", "| الفلتر | Median Time (ms) | PSNR (dB) |",
                  "|---|---:|---:|"])
    for row in sp["filters"]:
        lines.append(f'| {row["filter"]} | {row["median_filter_ms"]} | {row["psnr_db"]} |')
    lines.extend([
        "", "## الإضاءة والاهتزاز", "",
        "استُخدم تدرّج إضاءة اصطناعي من 25% إلى 100%، ثم مرّت الصورة في Grid Detection.",
        "", "| الحالة | الشبكة مكتشفة |", "|---|---:|",
    ])
    for key, label in (("without_threshold", "ظل بدون Threshold"), ("otsu", "ظل مع Otsu"),
                       ("adaptive", "ظل مع Adaptive")):
        lines.append(f"| {label} | {status(prep['uneven_light'][key])} |")
    lines.append(f'| Motion Blur أفقي بطول 17 بكسل | {status(prep["horizontal_motion_blur_17px"])} |')
    lines.extend(["", "## اللقطات المصوّرة", "", "| اللقطة | الشبكة مكتشفة |", "|---|---|"])
    for row in data["snapshots"]:
        detected = "نعم" if row["grid_detected"] else "لا"
        lines.append(f'| {Path(row["file"]).name} | {detected} |')
    lines.extend([
        "", "## سرعة معالجة الفيديو", "",
        f'بلغ Median FPS قيمة {video["median_fps"]} على {video["frames"]} إطارًا '
        f'بدقة {video["width_px"]}×{video["height_px"]}. يشمل القياس قراءة الإطار ومعالجته والرسم، '
        'ويعمل دون نافذة عرض. يلزم فيديو بدقة 1280×720 للتحقق من شرط الدقة والأداء معًا.',
        "",
    ])
    return '<div dir="rtl" lang="ar">\n\n' + "\n".join(lines) + "\n</div>\n"

def main():
    cv2.setNumThreads(3)
    snapshots = []
    for number in range(1, 11):
        path = Path("data/snapshots") / f"{number}.jpg"
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(path)
        snapshots.append({"file": str(path), "grid_detected": grid_detected(frame)})
    data = {"preprocessing": preprocessing(), "snapshots": snapshots, "video": video_timing()}
    output = Path("results/T1")
    output.mkdir(parents=True, exist_ok=True)
    (output / "t1.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (output / "T1.md").write_text(report(data), encoding="utf-8")


if __name__ == "__main__":
    main()
