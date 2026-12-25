# AR Word Search

يقرأ المشروع رقعة كلمات مطبوعة بالعربية أو الإنكليزية، ويبحث في ثمانية اتجاهات، ثم يرسم المسارات فوق الصورة ويتتبّعها عند تحريك الورقة. يعتمد على OpenCV وNumPy والمكوّنات المتصلة ومطابقة القوالب، دون نموذج مدرّب أو محرّك OCR خارجي.

- [Main_Project.ipynb](Main_Project.ipynb) يضم شرح T1–T6 وتجاربها وقسم B1 العربي.
- [المكتبة](src/wordsearch) و[واجهة سطح المكتب](src/wordsearch/ui) تعملان مباشرة بعد التثبيت، دون تنفيذ الدفتر.

## التشغيل السريع

استخدم Python 3.10 أو أحدث من جذر المشروع. اختُبرت الأوامر على Linux مع Python 3.12. أنشئ بيئة محلية جديدة مرة واحدة.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[desktop]'
```

على Windows فعّل البيئة من PowerShell بالأمر `.\.venv\Scripts\Activate.ps1`. لتشغيل الواجهتين من البيئة المفعّلة يكفي أمر واحد.

```bash
python -m wordsearch.ui
```

## واجهة واحدة للعربية والإنكليزية

اضغط **العربية** أو **English** في أعلى النافذة لتبديل لغة الرقعة. تحتفظ كل لغة باختيارات المصدر والكلمات والمعالجة أثناء تشغيل التطبيق. عند التبديل من شاشة النتائج يُوقف التطبيق الجلسة ويحرّر المصدر ثم يفتح إعدادات اللغة الأخرى.

اللغتان تدعمان الصور والفيديو والكاميرا، والمعالجة اليدوية وOpenCV، والتتبّع والتصويت والإسقاط، وتبويبات التحليل الستة والحفظ. لا تُفتح الكاميرا عند التبديل.

[الإعدادات العربية](results/desktop-arabic-setup.png) · [النتائج العربية](results/desktop-arabic.png)

اختر **الحيوانات** أو **المفردات** لتحميل الصورة وكلماتها وحلها مباشرة عند توفر الملفات التالية.

| المثال | الصورة | الكلمات |
|---|---|---|
| الحيوانات | `data/arabic/1.png` | [القائمة](examples/arabic_animals.txt) |
| المفردات | `data/arabic/2.png` | [القائمة](examples/arabic_vocabulary.txt) |

لصورة أخرى اختر **صورة** ثم **تصفّح** واختر **ملف كلمات** أو **كتابة الكلمات** واضغط **ابدأ**. يُفضّل اختيار 5 إلى 10 كلمات، كل كلمة في سطر UTF-8. تستخدم النسخة العربية الحروف المنفصلة الـ28 دون تشكيل. اكتب الكلمات كما تظهر في الرقعة. ترفض الواجهة الهمزات والتاء المربوطة والرموز الخارجة عن الأبجدية. تقبل المكتبة قوائم أقصر أو أطول للاختبار.

- اختر كلمة لتحديد مساراتها أو **كل المسارات** لعرضها معاً. تظهر حالة التطابق بجانب الكلمة. يحفظ **حفظ صورة** المسارات المعروضة بدقّة الصورة الأصلية.
- في **الحروف** نقر الخلية يعرض درجة الثقة والمرشّحين. تُحفظ مواضع الأعمدة كما في الصورة. الثقة تقديرية ولا تقيس الدقة مقابل مرجع.
- للاستخدام البرمجي مع الفيديو استخدم `ArabicGridTracker` بدلاً من `GridTracker` مع قائمة من `load_arabic_words` ومثال التتبّع أدناه.

### تشغيل الدفتر واختبار B1

ثبّت `python -m pip install ipykernel` في بيئة الواجهة، وافتح [الدفتر](Main_Project.ipynb) في VS Code أو Jupyter واختر النواة نفسها. شغّل الخلايا من البداية بالترتيب. تستعمل التجارب الصور والفيديوهات المحلية، وتبقى أوامر فتح الكاميرا معلّقة.

في آخر خلية حدّد `image_path`. يقرأ `words_path` تلقائياً الملف النصي المجاور بالاسم نفسه. غيّر هذا المسار إذا كانت قائمتك في مكان آخر. اترك `truth = None` للحل العادي. تُستخدم الإجابات المرجعية في القياس فقط.

| الصورة | ملف الكلمات | النتيجة في بيئة الاختبار |
|---|---|---|
| [الحيوانات](data/arabic/1.png) | [1.txt](data/arabic/1.txt) | 12 صفاً و11 عموداً، 10 من 10 كلمات مطابقة |
| [المفردات](data/arabic/2.png) | [2.txt](data/arabic/2.txt) | 16 صفاً و16 عموداً، 7 من 7 كلمات مطابقة |

هذه نتائج كلمات على مثالين محددين. تختلف دقة الحروف مع الخط والتمويه وحجم الخلية. يعرض B1 مصفوفتَي الالتباس وقياس النقاط على صور أخرى، منها ورقة الهاتف التي قُرئ فيها 131 حرفاً صحيحاً من 144. الخلايا الـ13 الباقية تحتوي «ة» أو «أ» أو «ء». يسمح الدفتر بمواصلة تقييم أوراق كهذه بعد التنبيه.

### استخدام المكتبة العربية

```python
import cv2
from wordsearch import solve_arabic_frame

frame = cv2.imread("data/arabic/1.png")
result = solve_arabic_frame(frame, "examples/arabic_animals.txt")
if result["solution"] is not None:
    print(result["solution"]["matrix"])
    print(result["solution"]["words"])
else:
    print(result["detection"]["reason"])
```

للمكتبة العربية وحدها ثبّت `python -m pip install -e '.[arabic]'`. تقبل الدالة أيضاً قائمة كلمات. يتولى القارئ فصل الجسم والنقاط بالمكوّنات المتصلة، ثم مطابقة القوالب بثلاثة أحجام وثلاث درجات تمويه والبحث في ثمانية اتجاهات. تُبنى القوالب في الذاكرة عند أول قراءة باستخدام Pillow وخط DejaVu Sans المرفق مع Matplotlib. للحصول على نفس تنوّع القوالب في لينكس، وفّر خطوط Noto Sans Arabic وNoto Naskh Arabic وNoto Kufi Arabic ضمن `/usr/share/fonts/truetype/noto`. لا يعتمد الحل على الدفتر أو على شبكة مرجعية.

للتقييم المنفصل يوفّر `wordsearch.evaluation.arabic` الدالتين `compare_readers` لمصفوفتي الالتباس و`dot_visibility` لقياس أصغر حجم خلية تنجح فيه قراءة النقاط وبداية النطاق المستقر.

## خيارات التشغيل والتحليل

تستخدم الواجهة PySide6 Essentials وتعمل محلياً. للتجربة اختر **Image** ثم `data/images/example_1.png` أو **Video** ثم `data/videos/test_video.mp4`. اختر **Select Words** وحمّل `data/example_words.txt` لمعاينة الكلمات، أو **Enter Words** واكتب كلمة إنكليزية في كل سطر. تُدمج الكلمات المكررة.

في **Live camera** اختر كاميرا من القائمة التي يقرأها البرنامج من النظام. اضغط **Refresh** لتحديثها بعد توصيل كاميرا أو فصلها. يبدأ البث عند **Start** فقط. يعمل الزرّان في الواجهتين العربية والإنكليزية، ويؤدي الضغط مرة ثانية إلى إلغاء الخيار.

- **M** يعكس العرض ومسارات الكلمات فقط، حتى أثناء الإيقاف المؤقت.
- **U** يصحّح الحروف المعكوسة بقلب المدخل أفقياً قبل القراءة. يبدأ التتبّع من جديد مع الإطار التالي. إذا كان البث متوقفاً مؤقتاً يظهر التغيير عند المتابعة.

### ترقيم الزوايا

عند اكتشاف الرقعة تظهر الأرقام من 1 إلى 4 مع عقارب الساعة بدءاً من أعلى اليسار عادةً. يبقى كل رقم مرتبطاً بزاويته أثناء الدوران. يخفي البرنامج رقم الزاوية المحجوبة مؤقتاً. يعرض تبويب **Tracking** الإحداثيات قبل عكس العرض. بعد انقطاع قصير يحاول التتبّع استعادة الترقيم السابق خلال خمسة إطارات، وقد يبدأ ترقيم جديد إذا تغيّرت الرقعة أو ابتعدت.

![تتبّع الزوايا عند ربع دورة ونصف دورة وثلاثة أرباع دورة](results/numbered-corners.png)

### أدوات العرض

الخيار الافتراضي OpenCV، ويستعمل **Manual (From Scratch)** عمليات NumPy المتاحة في `wordsearch.core` عبر `use_backend` وقد يكون أبطأ.

تعرض الواجهة نتيجة الصورة بعد 12 إطاراً. يفصل الشريط الجانبي التطابقات المؤكدة عن غير المؤكدة، وتشمل الأخيرة الاحتمالات المتعددة. قد يحتسب شريط المكتبة داخل الصورة تطابقاً غير مؤكد ضمن Found. يعرض الجانب معدل المعالجة مع مراعاة توقيت تشغيل الفيديو.

- **Pause / Resume** يوقف الفيديو أو الكاميرا مؤقتاً ويستأنف المعالجة.
- **Reset** يبدأ جلسة جديدة من المصدر نفسه ويعيد الفيديو للبداية.
- **Stop** يحرر المصدر ويبقي آخر إطار. **Settings** يعيدك للاختيارات السابقة.
- **Save snapshot** أو **Save** في البث المباشر يحفظ الإطار المعروض مع التراكب بدقته الأصلية بصيغة PNG.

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

## سطر الأوامر للإنكليزية

تشمل بيئة الواجهة كل ما يحتاجه هذا المسار. لتثبيت النسخة الأساسية وحدها استخدم `python -m pip install -e .`، وللتحليل والرسوم استخدم `python -m pip install -e '.[analysis]'`. اختبر أولاً صورة ثابتة دون نافذة. يُتوقع ثماني مطابقات دقيقة وغياب `ROBOT`.

```bash
python -m ar_wordsearch --source data/images/example_1.png --words data/example_words.txt --no-display
```

لعرض النتائج في نافذة OpenCV اختر أحد الأمثلة التالية. استبدل رقم الكاميرا برقم الجهاز المطلوب.

```bash
python -m ar_wordsearch --source 1 --words data/example_words.txt --debug
python -m ar_wordsearch --source data/videos/test_video.mp4 --words data/example_words.txt
python -m ar_wordsearch --source data/videos/test_video_2.mp4 --words words.txt
python -m ar_wordsearch --source data/images/example_1.png --words data/example_words.txt
python -m ar_wordsearch --source data/snapshots/nnnn.jpg --words words.txt --no-display
python -m ar_wordsearch --help
```

يفتح الأمر نافذة OpenCV واحدة. يعمل `python -m wordsearch` و`ar-wordsearch` بالخيارات نفسها. تبدأ جميع الكاميرات باتجاهها الأصلي. يمكن تفعيل تصحيح المدخل من البداية بخيار `--correct` وعكس العرض بخيار `--mirror`.

ضع كلمة إنكليزية واحدة في كل سطر UTF-8. تستخدم الأداة `words.txt` من مجلد التشغيل أولاً ثم `data/words.txt` إذا غاب الاسم البسيط. تُحترم المسارات الصريحة مثل `./words.txt`. يوصي الوصف بـ5 إلى 10 كلمات. نقبل القوائم الأطول للحفاظ على قائمة Reading ذات الكلمات الـ12. تتكرر ألوان اللوحة بعد اللون العاشر. تُدمج الكلمات المكررة وتبقى جميع المسارات المختلفة للكلمة. تشير علامة ? إلى الشك أو تعدد الاحتمالات.

| مفتاح | وظيفة |
|---|---|
| q أو Esc | الخروج |
| p | إيقاف مؤقت أو استئناف |
| r | إعادة التتبّع والقراءة |
| d | تفاصيل الزمن والتتبّع |
| s | حفظ المشهد في data/snapshots |
| m | عكس العرض فقط |
| u | تفعيل تصحيح انعكاس المدخل أو إلغاؤه |
| b | حفظ الإطار الخام للكاميرا في وضع التشخيص |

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

للفيديو مرّر كل إطار إلى الكائن نفسه. تعمل `GridTracker.step` بلا عرض. تضيف `WordOverlay.draw` الرسم إلى نسخة من الصورة. يتولى `wordsearch.ar.live.run_ar_wordsearch` الالتقاط وأزرار OpenCV. تبقى الرسوم التحليلية ضمن `wordsearch.evaluation` ومثال `examples/analyze_image.py`. راجع [نتائج القراءة](results/reader.json) و[قياسات التتبّع](results/measurements.json).

## التحقق

```bash
python -m unittest discover -s tests -v
python tests/measure.py
python tests/reader_metrics.py
python tests/compare_notebook.py
```

شغّل الأوامر من جذر المشروع بعد تثبيت تبعيات الواجهة حتى تشمل الاختبارات العربية وQt. تستخدم اختبارات الكاميرا محاكاة فقط. يشغّل `compare_notebook.py` دالة التصدير من الدفتر الموثوق داخل مجلد مؤقت، ثم يقارن قارئ الإنكليزية في المكتبة بالتعريفات المصدّرة على الصور والفيديو. لا تشغّله على دفتر مجهول.

في المراجعة الحالية تطابقت النتائج بين المكتبة والدفتر على 14 صورة وفيديوهين. وفي الصور الإنكليزية الثماني ذات المرجع قرأ المصنّف 814 من 833 حرفاً. يصف [تقرير المقارنة](results/BACKENDS.md) تجربة سابقة شملت ثلاث لقطات كاميرا إضافية غير موجودة في النسخة الحالية. قد تتغيّر أزمنة التنفيذ باختلاف الجهاز.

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
