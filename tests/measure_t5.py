"""Run from the repository root with venv/bin/python tests/measure_t5.py."""
import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from wordsearch import GridTracker, load_words
from wordsearch.ar.live import run_ar_wordsearch
from wordsearch.ar.overlay import WordOverlay
from wordsearch.ar.projection import project
from wordsearch.evaluation.metrics import corner_rmse, test_frame, tilt_homography

OUT = Path("results/T5")
WORDS = Path("data/words/example.txt")
SAMPLE = "data/en_grids/example_1.png"
SIZE = (1280, 720)
# Outer black printed border of the reference image after test_frame placement.
CORNERS = np.float32([[431, 109], [848, 109], [848, 526], [431, 526]])


def save(name, frame):
    if not cv2.imwrite(str(OUT / name), frame):
        raise OSError(name)


def settle(frame):
    tracker = GridTracker(load_words(WORDS))
    overlay = WordOverlay()
    for _ in range(16):
        log = tracker.step(frame)
        view = overlay.draw(frame, tracker, log["ms"])
    if tracker.state.value != "TRACK":
        raise RuntimeError("Reference board did not lock")
    return tracker, overlay, view


def transform(points, matrix):
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)


def rendered_error(overlay, expected):
    return min(corner_rmse(np.roll(overlay.quad, k, axis=0), expected) for k in range(4))


# First and last cells on the printed reference board, indexed from zero.
PRINTED_PATHS = {
    "CAMERA": ((4, 0), (4, 5)), "PIXEL": ((5, 0), (9, 0)),
    "KERNEL": ((0, 4), (5, 9)), "FILTER": ((9, 1), (4, 6)),
    "CORNER": ((9, 9), (9, 4)), "VISION": ((8, 7), (3, 7)),
    "MATRIX": ((3, 6), (8, 1)), "EDGE": ((3, 3), (0, 0)),
}


def check_paths(frame, tracker):
    # Find the center of the printed ink in each reference tile, independent of the tracker.
    centers = {}
    for r, c in np.ndindex(10, 10):
        x, y = CORNERS[0] + np.array([c, r]) * 41.7
        left, top = round(x)+5, round(y)+5
        yy, xx = np.where(frame[top:round(y+41.7)-5, left:round(x+41.7)-5, 0] < 128)
        centers[r, c] = (left + (int(xx.min())+int(xx.max()))//2, top + (int(yy.min())+int(yy.max()))//2)
    rows = []
    for index, (word, result) in enumerate(tracker.results.items()):
        selected = WordOverlay(selected=index)
        layer = selected.build(tracker)
        rendered = frame.copy()
        project(rendered, tracker, layer, tracker.quad)
        changed = np.any(rendered != frame, axis=2)
        points = []
        if word in PRINTED_PATHS:
            start, end = PRINTED_PATHS[word]
            for pos in np.linspace(start, end, len(word)).round().astype(int):
                points.append(centers[tuple(pos)])
        rows.append(dict(word=word, found=result["found"], centers=len(points),
                         painted=sum(bool(changed[y, x]) for x, y in points),
                         pixels=int(changed.sum())))
    return rows


def geometry(frame):
    tracker, overlay, view = settle(frame)
    save("projection.jpg", view)
    paths = check_paths(frame, tracker)
    original_canvas = overlay.canvas
    poses = []
    for label, h in (("مستقيمة", np.eye(3)), ("دوران 35°", np.vstack((
            cv2.getRotationMatrix2D((640, 360), 35, 1), [0, 0, 1]))),
            ("إمالة 35°", tilt_homography(35, (640, 360), 1100))):
        transformed = cv2.warpPerspective(frame, h, SIZE, borderValue=(235,)*3)
        _, layer, _ = settle(transformed)
        poses.append(dict(pose=label, rmse_px=round(rendered_error(layer, transform(CORNERS, h)), 3)))
    moving = []
    for dx in range(1, 21):
        moved = cv2.warpAffine(frame, np.float32([[1,0,dx],[0,1,0]]), SIZE, borderValue=(235,)*3)
        log = tracker.step(moved)
        overlay.draw(moved, tracker, log["ms"])
        if log["state"] == "TRACK":
            moving.append(rendered_error(overlay, CORNERS + [dx, 0]))
    return dict(poses=poses, tracked=len(moving), motion_rmse_px=round(float(np.sqrt(np.mean(np.square(moving)))), 3),
                cache_reused=original_canvas is overlay.canvas, words=paths)


def cover_and_mirror(frame):
    tracker, overlay, _ = settle(frame)
    x, y = CORNERS[0].astype(int)
    mid_x, mid_y = np.rint(CORNERS.mean(axis=0)).astype(int)
    hidden = frame.copy()
    hidden[y:mid_y, x:mid_x] = (65, 110, 150)
    for _ in range(12):
        log = tracker.step(hidden)
        view = overlay.draw(hidden, tracker, log["ms"])
    if tracker.state.value != "TRACK":
        raise RuntimeError("Reference board lost under cover")
    save("cover.jpg", view)
    unmasked = copy(tracker)
    unmasked.occluded = np.zeros_like(tracker.occluded)
    counts = []
    for target in (unmasked, tracker):
        out = hidden.copy()
        project(out, target, overlay.canvas, overlay.quad)
        changed = np.any(out != hidden, axis=2)
        region = changed[y:mid_y, x:mid_x]
        counts.append(dict(inside=int(region.sum()), interior=int(region[4:-4,4:-4].sum()),
                           outside=int(changed.sum()-region.sum())))
    # Only the board interior: corner badges and the HUD deliberately keep upright lettering.
    a = WordOverlay().draw(hidden, tracker, 16)
    b = WordOverlay().draw(hidden, tracker, 16, mirror=True)
    roi = np.s_[y+25:round(CORNERS[2,1])-25, x+25:round(CORNERS[2,0])-25]
    mirror_equal = np.array_equal(a[roi], cv2.flip(b, 1)[roi])
    return dict(without_mask=counts[0], with_mask=counts[1], mirror_equal=mirror_equal)


def integration():
    source = "data/videos/test_video.mp4"
    cli = subprocess.run([sys.executable, "-m", "ar_wordsearch", "--source", source,
                          "--words", str(WORDS), "--no-display"], capture_output=True, text=True, check=True)
    # Drive real keyboard dispatch while replacing only the OS window and event plumbing.
    keys = {2: ord("d"), 13: ord("r")}
    displays = []
    def show(_title, frame):
        displays.append(frame.shape[:2])
    debug_frames = []
    actual_draw = WordOverlay.draw
    def draw(overlay, frame, tracker, ms, debug=False, **kwargs):
        debug_frames.append(debug)
        return actual_draw(overlay, frame, tracker, ms, debug, **kwargs)

    with (patch.object(cv2, "imshow", side_effect=show),
          patch.object(cv2, "waitKey", side_effect=lambda _: keys.get(len(displays), -1)),
          patch.object(cv2, "destroyAllWindows"), patch.object(WordOverlay, "draw", draw)):
        _, logs = run_ar_wordsearch(SAMPLE, WORDS, display=True, max_frames=24)
    return dict(cli_output=cli.stdout.strip(), debug_switched=not debug_frames[1] and debug_frames[2],
                before_reset=logs[12]["state"], after_reset=logs[13]["state"], final=logs[-1]["state"])


def performance():
    # Preserve all pixels and frames from the portrait recording by turning it sideways.
    src = cv2.VideoCapture("data/videos/test_video.mp4")
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "landscape.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), src.get(cv2.CAP_PROP_FPS), SIZE)
        count = 0
        try:
            if not src.isOpened() or not writer.isOpened():
                raise RuntimeError("Cannot open performance video")
            while True:
                ok, image = src.read()
                if not ok:
                    break
                rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                if rotated.shape[1::-1] != SIZE:
                    raise ValueError(f"Unexpected video dimensions: {rotated.shape}")
                writer.write(rotated)
                count += 1
        finally:
            writer.release()
            src.release()
        tracker, logs = run_ar_wordsearch(path, WORDS, display=False)
    if not logs or count != len(logs):
        raise ValueError("Incomplete performance run")
    return dict(frames=count, median_fps=round(median(1000/(r["read_ms"]+r["total_ms"]) for r in logs), 2),
                tracking_frames=sum(r["state"] == "TRACK" for r in logs),
                found=sum(r["found"] for r in (tracker.results or {}).values()))


def report(d):
    geom, mask, perf, controls = d["geometry"], d["cover"], d["performance"], d["integration"]
    rows = geom["words"]
    interior = mask["with_mask"]["interior"]
    lines = ['<div dir="rtl" lang="ar">', '', '# نتائج T5 — إسقاط الكلمات وتشغيل التطبيق الكامل', '',
             f'على رقعة المثال، مرّت الخطوط بمراكز **{sum(w["painted"] for w in rows)} من '
             f'{sum(w["centers"] for w in rows)}** حرفًا ضمن مسارات الكلمات. '
             f'بلغ Median FPS للتطبيق **{perf["median_fps"]} إطارًا/ث** على فيديو بدقة 1280 × 720.', '',
             '## هل يمرّ الخط بالحروف المطلوبة؟', '',
             'عُرضت كل كلمة وحدها وقورنت صورة الرقعة قبل الرسم وبعده. موضع القياس هو منتصف حدود '
             'الحبر المطبوع في الخلية المحددة من مسار الكلمة على الورقة المرجعية. تُحسب الخلية المشتركة مرة لكل كلمة تمرّ بها.', '',
             '| الكلمة | مراكز حروف مرّ بها الخط | الحروف في المسار |', '|---|---:|---:|']
    for w in rows:
        lines.append(f'| {w["word"]} | {w["painted"]} | {w["centers"]} |')
    absent = [w for w in rows if not w["found"]]
    for w in absent:
        lines.extend(['', f'الكلمة الغائبة **{w["word"]}** غيّرت طبقتها {w["pixels"]} بكسلًا.'])
    lines.extend(['', 'تُظهر اللقطة الناتج على الإطار نفسه. في الأسفل تظهر حالة التتبّع والسرعة '
                  'والكلمات بألوان خطوطها، وتظهر الكلمة الغائبة بالرمادي.', '',
                  '![الخطوط فوق الحروف وStatus Bar](projection.jpg)', '',
                  '## ما دقّة الإسقاط عند زوايا الرقعة؟', '',
                  'المرجع هو الزوايا الخارجية الأربع للإطار الأسود المطبوع على صورة المثال. '
                  'طُبّقت تحويلات هندسية معروفة على الصورة وعلى المرجع. يقيس الجدول RMSE لـ'
                  'المسافة بين الزوايا المرجعية وزوايا طبقة الرسم بعد التنعيم، بالبكسل.', '',
                  '| وضع الورقة | خطأ الزوايا بالبكسل |', '|---|---:|'])
    lines.extend(f'| {p["pose"]} | {p["rmse_px"]} |' for p in geom["poses"])
    lines.extend([f'| انتقال أفقي بمقدار بكسل لكل إطار | {geom["motion_rmse_px"]} |', '',
                  f'استمر التتبّع في {geom["tracked"]} من 20 إطار حركة. '
                  f'إعادة استخدام Word Overlay أثناء الحركة: {"نعم" if geom["cache_reused"] else "لا"}. '
                  'يدخل في الخطأ أي فرق بين حافة الطباعة الخارجية والحد الذي اختاره الكاشف.', '',
                  '## هل تتوقف الخطوط عند الجزء المغطّى؟', '',
                  'غُطّي الربع العلوي الأيسر بمستطيل معتم طوال 12 إطارًا. قورنت Word Overlay '
                  'في آخر إطار بحالتين على الموضع نفسه. استُبعد Status Bar وأرقام الزوايا من العدّ.', '',
                  '| بكسلات غيّرتها الخطوط | مع تعطيل قناع التغطية | مع القناع الفعلي |',
                  '|---|---:|---:|',
                  f'| كامل المستطيل المغطّى | {mask["without_mask"]["inside"]} | {mask["with_mask"]["inside"]} |',
                  f'| داخله بعد استبعاد حافة 4 بكسل | {mask["without_mask"]["interior"]} | {interior} |',
                  f'| خارج المستطيل | {mask["without_mask"]["outside"]} | {mask["with_mask"]["outside"]} |',
                  '', f'بقي داخل منطقة التغطية {mask["with_mask"]["inside"]} بكسلًا مرسومًا، '
                  f'منها {interior} بعد استبعاد شريط بعرض 4 بكسل عند الحدود.',
                  '', '![Word Overlay أثناء التغطية المحاكية](cover.jpg)', '', 
                  '## التشغيل والتحكم والسرعة', '',
                  '- اكتمل تشغيل التطبيق بأمر واحد على الفيديو المصوّر الأصلي. الأمر من جذر المشروع:', '',
                  '```bash', 'venv/bin/python -m ar_wordsearch --source data/videos/test_video.mp4 --words data/words/example.txt --no-display', '```', '',
                  f'- **العرض المعكوس:** تطابق داخل الرقعة بكسلًا ببكسل بعد عكس العرض: '
                  f'{"نعم" if mask["mirror_equal"] else "لا"}.',
                  f'- **التحكّم:** أُرسلت مفاتيح محاكاة إلى حلقة العرض مع استمرار معالجة الصور. '
                  f'تفعيل Debug Mode بمفتاح D: {"نجح" if controls["debug_switched"] else "لم ينجح"}. '
                  f'مع مفتاح R انتقل التطبيق من {controls["before_reset"]} إلى {controls["after_reset"]}، '
                  f'ثم انتهى في حالة {controls["final"]}.',
                  f'- **اختبار 1280 × 720:** أُدير الفيديو العمودي 90° وأعيد ترميزه مؤقتًا بصيغة MJPEG. '
                  f'عولجت إطاراته الـ{perf["frames"]} كاملة، منها {perf["tracking_frames"]} في حالة التتبّع. '
                  f'الوسيط {perf["median_fps"]} إطارًا/ث، والحد المطلوب 15. '
                  'يشمل الزمن فكّ الفيديو والتتبّع والقراءة والرسم، مع تعطيل النافذة. سرعة العرض على كاميرا حيّة تحتاج قياسًا مباشرًا.',
                  '', '</div>', ''])
    return '\n'.join(lines)


if __name__ == "__main__":
    cv2.setNumThreads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    reference = test_frame(SAMPLE)
    data = dict(geometry=geometry(reference), cover=cover_and_mirror(reference),
                integration=integration(), performance=performance())
    (OUT / "t5.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "T5.md").write_text(report(data), encoding="utf-8")
