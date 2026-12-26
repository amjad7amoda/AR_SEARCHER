"""From the repository root: venv/bin/python tests/measure_t6.py"""
import json
from pathlib import Path

import cv2
import numpy as np

from wordsearch import core, load_words, solve_frame, use_backend
from wordsearch.detection.pipeline import detect_grid
from wordsearch.preprocessing.thresholding import letter_binary_mask

OUTPUT = Path("results/T6")
POSITIVE = Path("data/test_detection/positive")
# Maximum tolerated discrepancies, in the units used in the report.
LIMITS = dict(dlt_px=0.01, ransac_px=0.1, motion_truth_px=0.5,
              warp_mae=1.0, warp_max=8, ncc_abs=1e-5)


def max_distance(a, b):
    return float(np.linalg.norm(a-b, axis=1).max())


def geometry(grid):
    corners = grid["quad"].astype(np.float32)
    centers = grid["cell_map"]["centers_img"].reshape(-1, 2).astype(np.float64)
    size = 240
    dest = np.float32([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]])
    manual = core.compute_homography_dlt(corners, dest)
    opencv = cv2.getPerspectiveTransform(corners, dest)
    manual_xy = core.transform_points(centers, manual)
    cv_xy = cv2.perspectiveTransform(centers[:, None], opencv)[:, 0]
    dlt = max_distance(manual_xy, cv_xy)

    truth = np.array([[1.02, .04, 8], [-.02, .98, 12], [.00008, -.00004, 1]])
    clean = cv2.perspectiveTransform(centers[:, None], truth)[:, 0]
    rng = np.random.default_rng(42)
    observed = clean + rng.normal(0, .18, clean.shape)
    outliers = rng.choice(len(clean), len(clean)//5, replace=False)
    observed[outliers] += rng.uniform(20, 45, (len(outliers), 2))
    h1, mask1 = core.compute_homography_ransac(centers, observed, threshold=2, seed=42)
    h2, mask2 = cv2.findHomography(centers, observed, cv2.RANSAC, 2)
    if h2 is None:
        raise ValueError("OpenCV RANSAC produced no model")
    xy1 = core.transform_points(centers, h1)
    xy2 = cv2.perspectiveTransform(centers[:, None], h2)[:, 0]
    expected_mask = np.ones(len(centers), bool)
    expected_mask[outliers] = False
    return dict(dlt_px=dlt, ransac_px=max_distance(xy1, xy2), points=len(centers),
                injected=len(outliers), manual_mask_errors=int(np.sum(mask1 != expected_mask)),
                cv_mask_errors=int(np.sum(mask2.ravel().astype(bool) != expected_mask)),
                manual_truth_px=max_distance(xy1, clean), cv_truth_px=max_distance(xy2, clean)), opencv


def solution(frame, words, mode):
    with use_backend(mode):
        answer = solve_frame(frame, words)["solution"]
    if answer is None:
        return None
    return dict(rows=["".join(row) for row in answer["matrix"]], rotation=answer["rotation"],
                words={word: dict(status=r["status"], paths=[h["cells"] for h in r["matches"]])
                       for word, r in answer["words"].items()})


def compare(path, words):
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(path)
    grid, _ = detect_grid(frame)
    if grid is None:
        raise ValueError(f"No reference grid for {path}")
    g, matrix = geometry(grid)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    a = core.inverse_warp_bilinear(gray, matrix, 240, 240, pipeline_mode=True)
    b = cv2.warpPerspective(gray, matrix, (240, 240), flags=cv2.INTER_LINEAR)
    diff = np.abs(a.astype(np.int16)-b)
    mask = letter_binary_mask(b)
    kernel = np.ones((3, 3), np.uint8)
    morphology = {}
    for name, op in (("erosion", cv2.MORPH_ERODE), ("dilation", cv2.MORPH_DILATE),
                     ("opening", cv2.MORPH_OPEN), ("closing", cv2.MORPH_CLOSE)):
        morphology[name] = int(np.count_nonzero(getattr(core, name)(mask, kernel) != cv2.morphologyEx(mask, op, kernel)))
    components = {}
    for conn in (4, 8):
        n1, labels1 = core.connected_components(mask, conn)
        n2, labels2 = cv2.connectedComponents(mask, connectivity=conn)
        components[conn] = dict(manual=n1-1, opencv=n2-1, different_pixels=int(np.count_nonzero(
            core.ordered_labels(labels1) != core.ordered_labels(labels2))))

    # Slide an actual printed cell over a neighborhood of the board.
    cell = round(240 / grid["layout"]["n_cols"])
    patch = np.ascontiguousarray(255 - b[:3*cell, :3*cell])
    template = patch[cell:2*cell, cell:2*cell].copy()
    s1 = core.ncc(patch, template)
    s2 = cv2.matchTemplate(patch, template, cv2.TM_CCORR_NORMED)
    scores = dict(max_abs=float(np.abs(s1-s2).max()),
                  manual_peak=list(map(int, np.unravel_index(s1.argmax(), s1.shape))),
                  opencv_peak=list(map(int, np.unravel_index(s2.argmax(), s2.shape))))
    manual = solution(frame, words, "manual")
    opencv = solution(frame, words, "opencv")
    checks = {
        "dlt": g["dlt_px"] <= LIMITS["dlt_px"],
        "ransac": g["ransac_px"] <= LIMITS["ransac_px"] and
                  max(g["manual_truth_px"], g["cv_truth_px"]) <= LIMITS["motion_truth_px"] and
                  g["manual_mask_errors"] == g["cv_mask_errors"] == 0,
        "warp": float(diff.mean()) <= LIMITS["warp_mae"] and int(diff.max()) <= LIMITS["warp_max"],
        "ncc": scores["max_abs"] <= LIMITS["ncc_abs"] and scores["manual_peak"] == scores["opencv_peak"],
        "morphology": not any(morphology.values()),
        "components": all(x["manual"] == x["opencv"] and x["different_pixels"] == 0 for x in components.values()),
        "solution": manual is not None and manual == opencv,
    }
    return dict(file=str(path), geometry=g, warp_mae=float(diff.mean()), warp_max=int(diff.max()),
                ncc=scores, morphology=morphology, components=components, checks=checks,
                manual_solution=manual, opencv_solution=opencv)


def report(rows):
    n = len(rows)
    def count(key):
        return sum(row["checks"][key] for row in rows)
    limits = LIMITS
    lines = ['<div dir="rtl" lang="ar">', '', '# نتائج T6 — مقارنة التنفيذ اليدوي مع OpenCV', '',
             f'على {n} صور من المشروع، تطابقت مصفوفة الحروف واتجاه الرقعة وحالات الكلمات ومساراتها '
             f'في **{count("solution")} من {n}** حالات. تُظهر المقارنة مقدار الاتفاق بين التنفيذين على هذه العينة.', '',
             '## نتائج الخوارزميات', '',
             'أُعطيت كل دالة يدوية ودالة OpenCV المقابلة المدخلات نفسها. استُخدمت حدود القبول التجريبية التالية قبل تشغيل المقارنة.', '',
             '| العملية | معيار القبول لكل صورة | اجتازت |', '|---|---|---:|',
             f'| تحويل المنظور DLT بعد Point Normalization | أكبر مسافة بين إسقاطي مراكز الخلايا ≤ {limits["dlt_px"]} بكسل | {count("dlt")}/{n} |',
             f'| RANSAC مع نقاط شاذة | فرق الإسقاط بين التنفيذين ≤ {limits["ransac_px"]} بكسل، وخطأ كل تنفيذ عن التحويل المرجعي ≤ {limits["motion_truth_px"]} بكسل، وتصنيف كل النقاط صحيح | {count("ransac")}/{n} |',
             f'| Bilinear Warp | متوسط فرق الشدة المطلق ≤ {limits["warp_mae"]} وأكبر فرق ≤ {limits["warp_max"]} درجات من 255 | {count("warp")}/{n} |',
             f'| مطابقة القالب NCC | أكبر فرق بين درجات التطابق ≤ {limits["ncc_abs"]} وتطابق موضع أفضل نتيجة | {count("ncc")}/{n} |',
             f'| Erosion وDilation وOpening وClosing | تطابق كل بكسل في العمليات الأربع بنواة 3 × 3 | {count("morphology")}/{n} |',
             f'| Connected Components | تطابق عدد الأجسام والبكسلات التابعة لكل جسم عند اتصال 4 و8 جيران، بعد توحيد أرقام التسميات | {count("components")}/{n} |',
             '', '## الفروق على كل صورة', '',
             'صُحّحت كل رقعة إلى 240 × 240 بكسل باستخدام مصفوفة تحويل مشتركة لعزل أثر الاستيفاء. '
             'استُخدم القناع نفسه لعمليات Morphology والمكوّنات. في اختبار NCC حُرّك قالب خلية فعلية فوق رقعة من تسع خلايا، '
             'وقورنت خريطة الدرجات كاملة مع TM_CCORR_NORMED.', '',
             '| الصورة | أكبر فرق DLT بالبكسل | أكبر فرق RANSAC بالبكسل | متوسط فرق الشدة | أكبر فرق شدة | أكبر فرق NCC |',
             '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        path = Path(r["file"])
        label = path.stem.split("_2026")[0]
        g = r["geometry"]
        lines.append(f'| [{label}](<../../{path}>) | {g["dlt_px"]:.2g} | {g["ransac_px"]:.3g} | '
                     f'{r["warp_mae"]:.3g} | {r["warp_max"]} | {r["ncc"]["max_abs"]:.2g} |')
    injected = sum(r["geometry"]["injected"] for r in rows)
    total = sum(r["geometry"]["points"] for r in rows)
    lines.extend(['', f'**اختبار النقاط الشاذة.** أخذنا {total} مركز خلية من الصور وطبّقنا عليها تحويل منظور معلومًا. '
                  f'أضفنا ضجيجًا بانحراف معياري 0.18 بكسل ثم أزحنا {injected} نقطة إضافيًا بمقدار 20–45 بكسل لكل محور. '
                  'عتبة RANSAC بكسلان. هذه إزاحات مصطنعة على نقاط من صور حقيقية.',
                  '', '**قراءة الأرقام.** قد تختلف شدة البكسل بعد الاستيفاء بسبب دقة Interpolation والأثر الناتج عن Rounding. '
                  'أما أرقام المكوّنات فأُعيد ترتيبها حسب أول ظهور، حتى تقيس المقارنة انتماء البكسلات إلى الأجسام.',
                  '', '## أسئلة المناقشة', '',
                  '- **لماذا نطبّع النقاط قبل DLT؟** نقل مركزها إلى الأصل وتوحيد مقياسها يحسّنان الاستقرار العددي عند تقدير مصفوفة المنظور.',
                  '- **كيف يتعامل RANSAC مع نقطة خاطئة؟** يقدّر تحويلات من عينات صغيرة ويختار التحويل الذي يفسّر أكبر عدد من النقاط ضمن عتبة الخطأ، ثم يعيد تقديره من النقاط المقبولة.',
                  '- **لماذا يتحمّل NCC تغيّر شدة الإضاءة؟** قسمة الضرب الداخلي على طاقتي الإشارتين بعد أخذ الجذر تلغي أثر ضرب الشدة بعامل موجب. النسخة المستخدمة لا تطرح المتوسط، لذلك يمكن أن تتأثر بإضافة سطوع ثابت.',
                  '', '</div>', ''])
    return '\n'.join(lines)


if __name__ == "__main__":
    cv2.setNumThreads(3)
    cv2.setRNGSeed(42)
    cases = [(Path("data/en_grids/example_1.png"), load_words("data/words/example.txt"))]
    for number, words in ((3, "CAT BOOK HAPPY DOG SUN TREE LIGHT PEN".split()),
                          (5, load_words("data/words/reading.txt")),
                          (9, load_words("data/words/nature.txt"))):
        path, = POSITIVE.glob(f"photo_{number}_*.jpg")
        cases.append((path, words))
    rows = [compare(path, words) for path, words in cases]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "t6.json").write_text(json.dumps(dict(limits=LIMITS, images=rows), indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "T6.md").write_text(report(rows), encoding="utf-8")
    if not all(all(r["checks"].values()) for r in rows):
        raise SystemExit("Some T6 comparisons exceeded their limits. See results/T6/T6.md.")
