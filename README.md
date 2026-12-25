# AR Word Search

حزمة Python لحل شبكة حروف إنكليزية مطبوعة بإطار واضح. تستعمل OpenCV وNumPy للمطابقة مع قوالب الحروف والبحث في ثمانية اتجاهات والتتبّع والإسقاط على المشهد. الدفتر المرجعي هو `Main_Project_1.ipynb`. تعمل الحزمة من دونه.

## واجهة سطح المكتب AR Searcher

من جذر المشروع، بعد تفعيل البيئة، ثبّت إضافة الواجهة الاختيارية وشغّلها بالأمرين التاليين

```bash
python -m pip install -e '.[desktop]'
python -m wordsearch.ui
```

تستخدم الواجهة PySide6 Essentials وتعمل محلياً. للتجربة اختر **Image** ثم `data/images/example_1.png` أو **Video** ثم `data/videos/test_video.mp4`. اختر **Select Words** وحمّل `data/example_words.txt` لمعاينة الكلمات، أو **Enter Words** واكتب كلمة إنكليزية في كل سطر. تُدمج الكلمات المكررة.

في **Live camera** اختر Iriun ‏(0) لتصحيح الانعكاس الأفقي قبل التتبّع، أو Acer ‏(1) أو Other لرقم آخر دون تصحيح. تُفتح الكاميرا عند **Start** فقط. الخيار الافتراضي OpenCV، ويستعمل **Manual (From Scratch)** عمليات NumPy المتاحة في `wordsearch.core` عبر `use_backend` وقد يكون أبطأ.

تعرض الواجهة نتيجة الصورة بعد 12 إطاراً. يفصل الشريط الجانبي التطابقات المؤكدة عن غير المؤكدة، وتشمل الأخيرة الاحتمالات المتعددة. قد يحتسب شريط المكتبة داخل الصورة تطابقاً غير مؤكد ضمن Found. يعرض الجانب معدل المعالجة مع مراعاة توقيت تشغيل الفيديو.

- **Pause / Resume** يوقف الفيديو أو الكاميرا مؤقتاً ويستأنف المعالجة.
- **Reset** يبدأ جلسة جديدة من المصدر نفسه ويعيد الفيديو للبداية.
- **Stop** يحرر المصدر ويبقي آخر إطار. **Settings** يعيدك للاختيارات السابقة.
- **Save snapshot** يحفظ الإطار المعروض مع التراكب بدقته الأصلية بصيغة PNG.

[Glass الداكن](results/desktop-setup.png) · [Glass الفاتح](results/desktop-light.png) · [نتيجة الصورة](results/desktop-image.png) · [نتيجة الفيديو](results/desktop-video.png)

### تبويبات التحليل

اسحب الفاصل لتغيير عرض اللوحة، أو انقر مرتين على التبويب لتكبيره وإرجاعه. يتيح **Hide / Show** عرض المشهد وحده أو إعادة اللوحة. أوقف الفيديو مؤقتاً لفحص إطار ثابت.

| التبويب | التفاصيل |
|---|---|
| Words | اختر كلمة لرؤية الاتجاه ومسار الصفوف والأعمدة بدءاً من 1. مرّر المؤشر فوق المسار لقراءته كاملاً. |
| Media | المصدر والحجم والدقة، ومدة الفيديو ورقم الإطار والتوقيت التقريبي عند توفر معدل الإطارات. |
| Stages | المدخل بعد تصحيح الكاميرا، التدرج الرمادي، القناع، Otsu، تصحيح المنظور، عينة OCR والخلايا المطبّعة. تُحسب المعاينة من الإطار الحالي وقد تتأخر عن العرض أثناء التشغيل. |
| OCR | آخر شبكة مقبولة. انقر حرفاً لمعاينة الثقة وفارق الدرجات وأفضل المرشحين. الدرجات ليست قياس دقة مقابل إجابة مرجعية. |
| Tracking | حالة التتبّع، الرؤية والحجب والحدّة، خطأ الإسقاط، التصويت، الإحداثيات وعدد الإطارات لكل حالة. |
| Performance | آخر 150 عينة بحد أقصى للرسم، ومتوسطات أزمنة المراحل منذ بدء الجلسة. زمن Total يجمع القراءة والتتبّع والتراكب دون انتظار التشغيل أو رسم الواجهة. تستخدم الصورة 12 تمريرة على المدخل نفسه. |

[تحليل الحروف](results/desktop-ocr.png) · [أداء الفيديو](results/desktop-performance.png)

كود الواجهة في `src/wordsearch/ui/`، والتنسيق في `style.py`. لاختبار الواجهة خارج الشاشة دون كاميرا حقيقية شغّل `python -m unittest discover -s tests -p test_desktop.py`.

## التشغيل

من جذر المشروع، في بيئة Python 3.10 أو أحدث تحتوي على OpenCV مع دعم النوافذ، نفّذ

```bash
source venv/bin/activate
python -m pip install -e .
python -m ar_wordsearch --source 0 --words words.txt
```

لبيئة جديدة أنشئها أولاً بالأمر `python3 -m venv venv`. للتحليل والرسوم ثبّت `python -m pip install -e '.[analysis]'`. أبقينا ملف requirements.txt شاملاً تبعيات الدفاتر المثبّتة سابقاً. تكفي تبعيات pyproject.toml للتطبيق.

```bash
python -m ar_wordsearch --source 1 --words data/example_words.txt --debug
python -m ar_wordsearch --source data/videos/test_video.mp4 --words data/example_words.txt
python -m ar_wordsearch --source data/videos/test_video_2.mp4 --words words.txt
python -m ar_wordsearch --source data/images/example_1.png --words data/example_words.txt
python -m ar_wordsearch --source data/snapshots/nnnn.jpg --words words.txt --no-display
python -m ar_wordsearch --help
```

يفتح الأمر نافذة OpenCV واحدة. يعمل `python -m wordsearch` و`ar-wordsearch` بالخيارات نفسها. المصدر 0 يصحّح انعكاس Iriun أفقياً قبل المعالجة. المصدر 1 وملفات الفيديو والصور تُقرأ مباشرة. يعكس `--mirror` المشهد بعد الحل ويبقي النص مقروءاً. لا تُطبّق معالجة المصدر 0 تلقائياً على ملف خام محفوظ.

ضع كلمة إنكليزية واحدة في كل سطر UTF-8. تستخدم الأداة `words.txt` من مجلد التشغيل أولاً ثم `data/words.txt` إذا غاب الاسم البسيط. تُحترم المسارات الصريحة مثل `./words.txt`. يوصي الوصف بـ5 إلى 10 كلمات. نقبل القوائم الأطول للحفاظ على قائمة Reading ذات الكلمات الـ12. تتكرر ألوان اللوحة بعد اللون العاشر. تُدمج الكلمات المكررة وتبقى جميع المسارات المختلفة للكلمة. تشير علامة ? إلى الشك أو تعدد الاحتمالات.

| مفتاح | وظيفة |
|---|---|
| q أو Esc | الخروج |
| p | إيقاف مؤقت أو استئناف |
| r | إعادة التتبّع والقراءة |
| d | تفاصيل الزمن والتتبّع |
| s | حفظ المشهد في data/snapshots |
| u | حفظ الإطار الخام للمصدر 0 في وضع التشخيص |

تتكرر الصورة 12 إطاراً للتصويت ثم يتوقف العرض مؤقتاً. يقبل المصدر أيضاً مجلد صور مرتبة بالاسم مع تصفير التتبّع لكل صورة. يعالج `--no-display` المدخل ويطبع حالة آخر إطار. يحدّ `--max-frames 100` عدد الإطارات. لا تستخدم كاميرا بلا عرض من دون حد إلا إذا أردت استمرار المعالجة.

## الاستيراد

```python
import cv2
from wordsearch import GridTracker, WordOverlay, load_words, solve_frame

words = load_words("data/example_words.txt")
frame = cv2.imread("data/images/example_1.png")
result = solve_frame(frame, words)
if result["solution"] is not None:
    print(result["solution"]["matrix"], result["solution"]["words"])

tracker = GridTracker(words)
overlay = WordOverlay()

def process(bgr):
    metrics = tracker.step(bgr)
    return overlay.draw(bgr, tracker, metrics["ms"]), metrics
```

يستقبل `solve_frame` صورة BGR مصححة الاتجاه ويعيد `grid` و`detection` و`solution`. عند الفشل راجع `detection["reason"]`. تتضمن الشبكة التحويل وعكسه ومراكز الخلايا والجيران. تتضمن القراءة درجات الثقة والمرشحين ونتائج الدورانات والمسارات بفهرسة تبدأ من الصفر. تستخدم `cells` اتجاه القراءة و`original_cells` اتجاه الشبكة المكتشفة في الحل المفرد.

للفيديو مرّر كل إطار إلى الكائن نفسه. تعمل `GridTracker.step` بلا عرض. تضيف `WordOverlay.draw` الرسم إلى نسخة من الصورة. يتولى `wordsearch.ar.live.run_ar_wordsearch` الالتقاط وأزرار OpenCV. تبقى الرسوم التحليلية ضمن `wordsearch.evaluation` ومثال `examples/analyze_image.py`. راجع [القياسات وحدود الاختبار](results/REPORT.md) و[توثيق المساعدة](AI_LOG.md).

## التحقق

```bash
python -m unittest discover -s tests -v
python tests/measure.py
python tests/reader_metrics.py
python tests/compare_notebook.py
```

تحتاج الاختبارات إلى ملفات المشروع المحلية الأصلية. ينفذ السكربت الأخير خلايا التعريف من نسخة الدفتر الموثوقة حتى الخلية 72 بترقيم يبدأ من الصفر، ويتطلب تبعيات التحليل. لا تشغّله على دفتر مجهول أو تغير ترتيب خلاياه قبل مراجعة نطاق التنفيذ. تستخدم اختبارات الكاميرا محاكاة فقط. تخرج القياسات بصيغة JSON مستقلة عن التطبيق.

## اختيار التنفيذ اليدوي

يبقى `opencv` الخيار الافتراضي. يفعّل `--backend manual` توابع NumPy المنقولة من `Main_Project.ipynb` داخل مسار الحل والتتبّع والإسقاط. لا يحتاج التشغيل إلى الدفتر.

```bash
python -m ar_wordsearch --backend manual --source data/images/example_1.png --words data/example_words.txt --no-display
python -m ar_wordsearch --backend manual --source data/videos/test_video_2.mp4 --words words.txt --max-frames 60 --no-display
```

احذف `--no-display` لمشاهدة الإسقاط، وبدّل `manual` إلى `opencv` للمقارنة. في Python ضع الحل أو حلقة الفيديو كاملة داخل النطاق نفسه، بما فيه استدعاء الرسم. يُستعاد الخيار السابق عند الخروج من النطاق. تُبنى القوالب عند أول طلب وتُخزّن بصورة مستقلة لكل خيار.

```python
import cv2
import numpy as np
from wordsearch import solve_frame, use_backend
from wordsearch.core import compute_homography, inverse_warp_bilinear

frame = cv2.imread("data/images/example_1.png")
with use_backend("manual"):
    result = solve_frame(frame, "data/example_words.txt")

grid = result["grid"]
if grid is not None:
    h, w = grid["warped"].shape
    corners = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    H = compute_homography(grid["quad"], corners)
    rectified = inverse_warp_bilinear(frame, H, w, h, pipeline_mode=True)
```

| الملف في [core](src/wordsearch/core) | التوابع والاستخدام |
|---|---|
| geometry.py | `normalize_points` و`compute_homography_dlt` و`compute_homography` لتصحيح المنظور. `compute_homography_ransac` يعيد المصفوفة وقناع النقاط المتوافقة. `transform_points` لإسقاط المراكز والزوايا، و`inverse_warp_bilinear` للرقعة وطبقة AR |
| matching.py | `ncc` للمطابقة المطبّعة دون طرح المتوسط. تمرَّر القوالب كأعمدة لمقارنة كل حرف بجميع القوالب |
| morphology.py | `active_neighbors` و`erosion` و`dilation` و`opening` و`closing` لإزالة خطوط الشبكة ووصل الفجوات |
| components.py | `connected_components` لترقيم أجزاء الحبر في الرقعة والحروف والقوالب. `ordered_labels` لتوحيد ترتيب التسميات في المقارنة |

توجد `compare_images` في `wordsearch.evaluation.metrics`. تستخدم الدالة اليدوية للتحويل العكسي افتراضياً شروط الدفتر عند الحواف وتحذف الجزء الكسري للقيم الصحيحة. يفعّل `pipeline_mode=True` الحشو الصفري والتقريب عند التشغيل المتكامل. يُبقي الوضع اليدوي OpenCV للعمليات التي لا تملك مقابلاً في هذه التوابع، ومنها الالتقاط، والعتبات، واستخراج الحدود وتحسين الزوايا، وCLAHE، وتتبّع Lucas–Kanade، وتغيير الحجم، وتصحيح الانحناء بخريطة إزاحات تكعيبية، والرسم والعرض.

راجع [مقارنة التنفيذين](results/BACKENDS.md) للتوقيت وحدود الدقة. لإعادة القياسات من جذر المشروع على Linux نفّذ

```bash
OPENBLAS_NUM_THREADS=1 python examples/compare_core.py
OPENBLAS_NUM_THREADS=1 python tests/compare_backends.py
python -m unittest discover -s tests -v
```
