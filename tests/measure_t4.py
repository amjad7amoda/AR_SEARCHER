"""From the repository root: venv/bin/python tests/measure_t4.py"""
import json
from collections import Counter
from itertools import groupby, repeat
from pathlib import Path

import cv2
import numpy as np

from english_reading_fixture import ROWS
from wordsearch import GridTracker, load_words
from wordsearch.evaluation.metrics import corner_rmse, test_frame, tilt_homography
from wordsearch.preprocessing.filters import motion_blur

OUTPUT = Path("results/T4")
WORDS_PATH = Path("data/words/example.txt")
TRUTH = np.array([list(row) for row in ROWS["example"].split()])
SIZE = (1280, 720)
BACKGROUND = (235, 235, 235)
READING = np.array([list(row) for row in (
    "YEOPOETRYNL RLAKYZYNJWA AGURRVPOKJN RSTAOLAVCNR BKHMTRGEHOU IXOKSVELAIO "
    "LXROCLSWPTJ EHBODSKKTCR BLXBUWOXEIV QAIXBPOBRFL READRMBSEOA").split()])


def phase(tracker, frames):
    before = tracker.detections, tracker.reads, tracker.searches
    states = []
    first_read = first_result = None
    reasons = Counter()
    for i, frame in enumerate(frames, 1):
        reads = tracker.reads
        row = tracker.step(frame)
        states.append(row["state"])
        if row["reason"]:
            reasons[row["reason"]] += 1
        if first_read is None and tracker.reads > reads:
            first_read = i
        if first_result is None and tracker.matrix is not None and row["state"] == "TRACK":
            first_result = i
    if not states:
        raise ValueError("Empty frame sequence")
    return dict(frames=len(states), detections=tracker.detections-before[0],
                reads=tracker.reads-before[1], searches=tracker.searches-before[2],
                states=dict(Counter(states)), transitions=[k for k, _ in groupby(states)],
                first_read=first_read, first_result=first_result, reasons=dict(reasons))


def correct(tracker, truth):
    if tracker.state.value != "TRACK" or tracker.matrix is None or tracker.matrix.shape != truth.shape:
        return 0
    return int(np.sum(tracker.matrix == truth))


def warp(frame, matrix):
    return cv2.warpAffine(frame, matrix, SIZE, borderValue=BACKGROUND)


def stationary_trial(frame, words):
    tracker = GridTracker(words)
    run = phase(tracker, repeat(frame, 16))
    cell = None
    if tracker.quad is not None and tracker.state.value == "TRACK":
        sides = np.linalg.norm(np.roll(tracker.quad, -1, axis=0) - tracker.quad, axis=1)
        cell = round(min(float((sides[0]+sides[2])/(2*tracker.cols)),
                         float((sides[1]+sides[3])/(2*tracker.rows))), 2)
    return dict(cell_px=cell, correct=correct(tracker, TRUTH), final_state=tracker.state.value,
                first_result=run["first_result"])


def video_frames(path):
    stream = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = stream.read()
            if not ok:
                return
            yield frame
    finally:
        stream.release()


def measure():
    frame = test_frame("data/en_grids/example_1.png")
    words = load_words(WORDS_PATH)
    tracker = GridTracker(words)
    static = phase(tracker, repeat(frame, 50))
    static["correct"] = correct(tracker, TRUTH)
    static["vote_window"] = tracker.votes.maxlen
    unchanged = phase(tracker, repeat(frame, 20))

    if tracker.state.value != "TRACK":
        raise RuntimeError("Reference board did not lock for the motion and cover experiments")
    quad = tracker.quad.copy()
    errors = []
    for dx in range(1, 21):
        moved = warp(frame, np.float32([[1, 0, dx], [0, 1, 0]]))
        if tracker.step(moved)["state"] == "TRACK":
            errors.append(corner_rmse(tracker.quad, quad + [dx, 0]))
    motion = dict(frames=20, tracked=len(errors), corner_rmse_px=(
        round(float(np.sqrt(np.mean(np.square(errors)))), 3) if errors else None))

    hidden = frame.copy()
    region = [quad[0], (quad[0]+quad[1])/2, quad.mean(axis=0), (quad[0]+quad[3])/2]
    cv2.fillConvexPoly(hidden, np.int32(region), (65, 110, 150))
    tracker = GridTracker(words)
    phase(tracker, repeat(frame, 16))
    covered = phase(tracker, repeat(hidden, 12))
    mask = tracker.occluded
    covered["target_flagged"] = int(mask[:5, :5].sum()) if mask is not None else 0
    covered["other_flagged"] = int(mask.sum())-covered["target_flagged"] if mask is not None else 0
    covered["after_removal"] = phase(tracker, repeat(frame, 10))
    covered["correct_after_removal"] = correct(tracker, TRUTH)

    tracker = GridTracker(words)
    moving = phase(tracker, (warp(frame, np.float32([[1, 0, dx], [0, 1, 0]])) for dx in range(0, 60, 5)))
    moving["after_stop"] = phase(tracker, repeat(warp(frame, np.float32([[1,0,55],[0,1,0]])), 16))
    tracker = GridTracker(words)
    blur = phase(tracker, repeat(motion_blur(frame, 31), 12))
    blur["clear"] = phase(tracker, repeat(frame, 20))

    tracker = GridTracker(words + load_words("data/words/reading.txt"))
    phase(tracker, repeat(frame, 16))
    before = tracker.board_id
    before_correct = correct(tracker, TRUTH)
    second = test_frame(next(Path("data/test_detection/positive").glob("photo_4_*.jpg")))
    replacement = phase(tracker, repeat(second, 30))
    replacement.update(new_board=tracker.board_id > before, old_correct=before_correct,
                       new_correct=correct(tracker, READING))
    blank = phase(tracker, repeat(np.full_like(frame, 235), 8))
    blank["return"] = phase(tracker, repeat(second, 20))

    scale = {}
    for factor in (1, .85, .7, .55, .4, .3, .2):
        small = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        canvas = np.full_like(frame, 235)
        h, w = small.shape[:2]
        x, y = (SIZE[0]-w)//2, (SIZE[1]-h)//2
        canvas[y:y+h, x:x+w] = small
        scale[str(factor)] = stationary_trial(canvas, words)
    tilt = {}
    for angle in range(0, 81, 10):
        matrix = tilt_homography(angle, (640, 360), 1100)
        tilted = cv2.warpPerspective(frame, matrix, SIZE, borderValue=BACKGROUND)
        tilt[str(angle)] = stationary_trial(tilted, words)
    rotation = {}
    for angle in (0, 35, 90, 145, 180, 270):
        matrix = cv2.getRotationMatrix2D((640, 360), angle, 1)
        rotation[str(angle)] = stationary_trial(warp(frame, matrix), words)
    shadow = (frame * np.linspace(.25, 1, SIZE[0])[None, :, None]).astype(np.uint8)
    lighting = stationary_trial(shadow, words)
    videos = {}
    for name, wordfile in (("test_video.mp4", WORDS_PATH), ("test_video_2.mp4", "data/words/reading.txt")):
        videos[name] = phase(GridTracker(load_words(wordfile)), video_frames(Path("data/videos") / name))
    return dict(static=static, unchanged=unchanged, motion=motion, moving=moving, blur=blur,
                covered=covered, replacement=replacement, blank=blank, scale=scale, tilt=tilt,
                rotation=rotation, lighting=lighting, videos=videos)


def report(data):
    static = data["static"]
    cover = data["covered"]
    motion = data["motion"]
    moving = data["moving"]
    blur = data["blur"]
    swapped = data["replacement"]
    fraction = static["detections"] / static["frames"]
    full_sizes = [v["cell_px"] for v in data["scale"].values() if v["correct"] == 100]
    full_angles = [int(a) for a, v in data["tilt"].items() if v["correct"] == 100]
    lines = [
        '<div dir="rtl" lang="ar">', '', '# نتائج T4 — تتبّع الورقة وثبات القراءة', '',
        f'**المشهد الثابت:** استدعى النظام Full Detection {static["detections"]} من أصل '
        f'{static["frames"]} إطارًا ({fraction:.0%}). الحدّ المطلوب 20% أو أقل. '
        f'**النتيجة: {"نجح" if fraction <= .2 else "تجاوز الحدّ"}.**', '',
        '## ماذا يحصل عندما تتحرك الورقة؟', '',
        'استُخدمت رقعة مثال من 100 حرف داخل إطار 1280 × 720 بكسل. في تجربة الحركة نعرف '
        'الإزاحة التي أضفناها، لذلك يمكن مقارنة الزوايا المتتبّعة بمواقعها المتوقعة.', '',
        '| التجربة | ما سجّله المتتبّع |', '|---|---|',
        f'| تثبيت الورقة | بدأت القراءة عند الإطار {static["first_read"]}، وظهرت أول نتيجة '
        f'عند الإطار {static["first_result"]} بعد التصويت عبر {static["vote_window"]} قراءات. '
        f'طابقت {static["correct"]} من 100 حرف المرجع. |',
        f'| بقاء الورقة نفسها 20 إطارًا إضافيًا | {data["unchanged"]["reads"]} قراءات إضافية '
        f'و{data["unchanged"]["searches"]} عمليات بحث جديدة عن الكلمات. |',
        f'| تحريك الورقة 5 بكسل في كل إطار قبل تثبيتها | سجّل {moving["reads"]} قراءات خلال '
        f'{moving["frames"]} إطارًا. ظهرت نتيجة بعد {moving["after_stop"]["first_result"]} إطارات من توقف الحركة. |',
        f'| إزاحة أفقية بعد التثبيت، بكسل واحد لكل إطار | بقي في التتبّع {motion["tracked"]} من '
        f'{motion["frames"]} إطارًا. بلغ Corner RMSE بالنسبة إلى الإزاحة المعروفة '
        f'{motion["corner_rmse_px"]} بكسل. |',
        f'| بدء المشهد مع Motion Blur أفقي طوله 31 بكسل | سجّل {blur["reads"]} قراءات من '
        f'{blur["frames"]} إطارًا. بلغ عدد الإطارات التي رُفض فيها تخطيط الشبكة '
        f'{blur["reasons"].get("bad_layout", 0)}. بعد عودة الوضوح ظهرت النتيجة عند الإطار '
        f'{blur["clear"]["first_result"]}. تقيس التجربة أثر Blur منذ بدء الكشف. |', '',
        '## التغطية والظل وتبديل الورقة', '',
        f'- **التغطية:** غُطّي الربع العلوي الأيسر بمستطيل معتم بعد تثبيت الورقة. استمرّ التتبّع '
        f'{cover["states"].get("TRACK",0)} من {cover["frames"]} إطارًا. في آخر إطار ميّز '
        f'{cover["target_flagged"]} من 25 خلية مغطّاة ووسم {cover["other_flagged"]} من 75 خلية مكشوفة. '
        f'بعد رفع الغطاء طابقت القراءة {cover["correct_after_removal"]} من 100 حرف.',
        f'- **الإضاءة غير المتجانسة:** طُبّق تدرّج أفقي من 25% إلى 100% من السطوع. '
        f'طابقت القراءة النهائية {data["lighting"]["correct"]} من 100 حرف.',
        f'- **تبديل الورقة:** استُبدل المثال بصورة لغز آخر من 121 حرفًا. '
        f'{"سجّل" if swapped["new_board"] else "لم يسجّل"} المتتبّع هوية ورقة جديدة، '
        f'وبلغت دقة القراءة {swapped["old_correct"]}/100 قبل التبديل و{swapped["new_correct"]}/121 بعده. '
        f'ظهر أول تتبّع بعد التبديل عند الإطار {swapped["first_result"]}.',
        f'- **اختفاء الورقة:** عُرضت خلفية فارغة لثمانية إطارات. تعاقبت الحالات '
        f'{" ثم ".join(data["blank"]["transitions"])}. عند إعادة الورقة ظهر أول تتبّع عند الإطار '
        f'{data["blank"]["return"]["first_result"]}.', '',
        '## حدود القراءة في المحاكاة', '',
        'بدأ كل قياس بمتتبّع جديد واستُخدمت 16 نسخة من الإطار نفسه. القراءة الكاملة تعني بلوغ '
        'حالة التتبّع ومطابقة الحروف المئة. حجم الخلية هو أصغر متوسّط لبعدَيها على الصورة الأصلية. '
        'تشير الشرطة إلى غياب قراءة معتمدة خلال المهلة.', '',
        f'في تجربة التصغير، أصغر خلية حققت قراءة كاملة ضمن الأحجام المجرّبة كانت '
        f'**{min(full_sizes)} بكسل**.' if full_sizes else 'لم يتحقق تطابق كامل في تجربة التصغير.',
        f'في تجربة الإمالة حول المحور العمودي، أكبر زاوية حققت قراءة كاملة ضمن الزوايا المجرّبة '
        f'كانت **{max(full_angles)}°**.' if full_angles else 'لم يتحقق تطابق كامل في تجربة الإمالة.',
        '', '| الاختبار | القيمة | حجم الخلية بالبكسل | الحروف الصحيحة من 100 | الحالة الأخيرة |',
        '|---|---:|---:|---:|---|',
    ]
    for key, label in (("scale", "تصغير"), ("tilt", "إمالة"), ("rotation", "دوران ضمن مستوى الصورة")):
        for value, trial in data[key].items():
            setting = f'{float(value):.0%}' if key == "scale" else f'{value}°'
            score = trial["correct"] if trial["final_state"] == "TRACK" else "—"
            lines.append(f'| {label} | {setting} | {trial["cell_px"] or "—"} | {score} | {trial["final_state"]} |')
    lines.extend(['', '## التتبّع على الفيديو المصوّر', '',
                  'مُرّر كل ملف كاملًا بترتيب إطاراته. الجدول يعرض قرارات المتتبّع الفعلية. '
                  'حدّ 20% يخصّ المشهد الثابت أعلاه.', '',
                  '| الملف | الإطارات | مرات Full Detection | أول إطار في التتبّع | إطارات التتبّع |',
                  '|---|---:|---:|---:|---:|'])
    for name, run in data["videos"].items():
        lines.append(f'| [{name}](../../data/videos/{name}) | {run["frames"]} | {run["detections"]} | '
                     f'{run["first_result"]} | {run["states"].get("TRACK", 0)} |')
    lines.extend(['', 'تُظهر هذه الفيديوهات سلوك التتبّع أثناء التصوير. قياسات حجم الخلية وزاوية '
                  'الإمالة والتغطية أعلاه مأخوذة من المحاكاة على ورقة واحدة.', '', '</div>', ''])
    return '\n'.join(lines)


if __name__ == "__main__":
    cv2.setNumThreads(3)
    results = measure()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "t4.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "T4.md").write_text(report(results), encoding="utf-8")
