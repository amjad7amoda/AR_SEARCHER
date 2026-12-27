# AR Searcher · حلّ شبكات البحث عن الكلمات

تطبيق سطح مكتب يقرأ شبكات الحروف العربية والإنكليزية من الصور والفيديو والكاميرا، ويرسم مسارات الكلمات فوق الرقعة. يمكنك مراجعة الحروف وحفظ الحل بصيغة PNG.

[الإصدارات والتنزيلات](https://github.com/amjad7amoda/AR_SEARCHER/releases) · [مثال عربي](data/ar_grids/1.png) · [مثال إنكليزي](data/en_grids/example_1.png) · [دفتر المشروع](Main_Project.ipynb)

![حل شبكة الحيوانات في الواجهة العربية](docs/result-ar.png)

## تحميل التطبيق وتشغيله

من [صفحة الإصدارات](https://github.com/amjad7amoda/AR_SEARCHER/releases) افتح **Assets** واختر ملف نظامك عند توفّره. إذا ظهرت ملفات **Source code** فقط، اتبع قسم تشغيل المشروع من المصدر أدناه.

| النظام | الحزمة المحمولة | بعد فك الضغط |
| --- | --- | --- |
| Windows 10 أو 11 بمعمارية x64 | `AR-Searcher-Windows-x64.zip` | افتح مجلّد `AR-Searcher` وشغّل `AR-Searcher.exe` |
| Linux بواجهة رسومية ومعمارية x86_64 | `AR-Searcher-Linux-x64.tar.gz` | شغّل `AR-Searcher/AR-Searcher` |

الحزمة المحمولة تشمل Python والمكتبات والأمثلة. فكّ الضغط بالكامل وأبقِ مجلّد `_internal` بجانب الملف التنفيذي. يمكنك نقل المجلّد كاملاً إلى أي مكان.

على Linux يمكنك التنفيذ من مجلّد التنزيل مباشرةً.

```bash
tar -xzf AR-Searcher-Linux-x64.tar.gz
./AR-Searcher/AR-Searcher
```

إذا ظهر خطأ `xcb` على Ubuntu، تحقّق من تثبيت `libxcb-cursor0` و`libxkbcommon-x11-0`. إذا ظهر خطأ في إصدار `GLIBC`، استخدم تعليمات التشغيل من المصدر أو ابنِ الحزمة على توزيعتك.

## تجربة سريعة

- اضغط **العربية** ثم **الحيوانات** أو **المفردات** لتجربة صورة مع قائمة كلماتها.
- في الواجهة الإنكليزية اختر **Sample image** أو **Sample video**. يبدأ الحل تلقائياً.
- يغيّر زر اللغة لغة الرقعة والواجهة معاً. تبديل اللغة أثناء العرض ينهي الجلسة الحالية. يمكنك تبديل المظهر الفاتح والداكن أثناء الحل.

![اختيار المصدر وطريقة الحل وكلمات البحث](docs/setup.png)

## حلّ رقعتك

1. **المصدر** — اسحب صورة أو فيديو أو مجلّد صور إلى النافذة، أو استخدم **تصفّح**. للكاميرا اختر الجهاز واضغط **تحديث** إذا وصلته بعد فتح التطبيق.
2. **طريقة الحل** — اختر **خط مستقيم** للبحث في ثمانية اتجاهات أو **مسار حر** للسماح بالانعطاف بين الخلايا الثماني المجاورة دون تكرار الخلية في المسار. استخدم **OpenCV** للسرعة أو **يدوي** لتجربة خوارزميات NumPy.
3. **كلمات البحث** — اكتب كلمة في كل سطر أو اسحب ملف `.txt` بترميز UTF-8. تعرض الواجهة عدد الكلمات المختلفة بعد حذف التكرار. يمكنك إسقاط الصورة وملف الكلمات معاً.
4. اضغط **ابدأ البحث** أو `Ctrl + Enter`. تأكد من وضوح حدود الرقعة والحروف والنقاط.

**العربية** تدعم الحروف الـ28 المنفصلة دون تشكيل أو همزات أو تاء مربوطة. اكتب الكلمات باتجاهها المعتاد، حتى لو كانت مطبوعة بالعكس. [قائمة الحيوانات](data/words/arabic_animals.txt)

**الإنكليزية** تدعم الحروف من A إلى Z دون مسافات أو أرقام. [قائمة المثال](data/words/example.txt)

عند اختيار **مجلّد صور** يمكنك تحديد امتداد واحد أو كل الامتدادات. يطبّق البرنامج الإعدادات نفسها على الصور الموجودة مباشرة داخل المجلّد. اختر مصغّراً من الجانب لمراجعة نتيجته وحفظها.

## استعراض النتيجة وحفظها

- يبيّن الشريط الأخضر نسبة الكلمات المطابقة. اختر كلمة لمعاينة مسارها، ثم اضغط **كل المسارات** لعرض الحل كاملاً. في المسار الحر تُظهر الحلقة البداية والسهم النهاية. استخدم `N` للتنقّل بين البدائل.
- كبّر الصورة بعجلة الفأرة واسحبها للتحريك. انقر مرتين للعودة إلى الحجم الملائم. يصدّر **حفظ صورة** الإطار الكامل مع المسارات المختارة بصيغة PNG.
- افتح تبويب **الحروف** واضغط خلية لمراجعة القراءة والبدائل. تتيح تبويبات **المراحل** و**التتبّع** و**الأداء** فحص المعالجة. قد تتأثر النتائج بالإضاءة وميل الورقة ونوع الخط.
- أوقف الفيديو مؤقتاً لمراجعة إطار، أو اضغط **إعادة** للبدء من جديد. يُبقي **إيقاف** آخر إطار ظاهراً. ارجع إلى **الإعدادات** لتغيير المصدر.
- في الكاميرا، يعكس `M` العرض فقط، ويصحّح `U` الصورة المعكوسة قبل التعرّف. عند الإيقاف المؤقت يظهر أثر التصحيح بعد المتابعة. تشير الأرقام من 1 إلى 4 إلى الزوايا التي يتتبّعها البرنامج.

## تشغيل المشروع من المصدر

ثبّت Python 3.10 أو أحدث مع دعم `venv` و`pip`. استُخدم Python 3.12 في اختبارات البناء. نزّل [المصدر بصيغة ZIP](https://github.com/amjad7amoda/AR_SEARCHER/archive/refs/heads/master.zip) وفكّ الضغط، أو استنسخ المشروع.

```bash
git clone --depth 1 https://github.com/amjad7amoda/AR_SEARCHER.git
cd AR_SEARCHER
```

افتح الطرفية في المجلّد الذي يحتوي على `pyproject.toml`. ينشئ كل مستخدم بيئته المحلية مرة واحدة. يتجاهل Git المجلّدين `venv/` و`.venv/`. لا تنقل البيئة بين الأجهزة أو أنظمة التشغيل.

### Windows باستخدام PowerShell أو CMD

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m wordsearch.ui
```

عدّل `-3.12` إذا استخدمت إصداراً آخر مدعوماً. لا تحتاج هذه الأوامر إلى تفعيل سكربتات PowerShell.

### Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m wordsearch.ui
```

في المرات اللاحقة يكفي أمر التشغيل الأخير لنظامك. لتثبيت متطلبات دفتر Jupyter أضف `ipykernel` إلى البيئة نفسها واخترها نواةً للدفتر.

## سطر الأوامر والاختبارات

فعّل البيئة عبر `source .venv/bin/activate` على Linux أو `.venv\Scripts\activate.bat` في CMD أو `.\.venv\Scripts\Activate.ps1` في PowerShell. يفتح `ar-searcher` واجهة سطح المكتب، ويشغّل `ar-wordsearch` محلّل الرقع الإنكليزية. استخدم `--no-display` لطباعة النتائج في الطرفية.

```bash
ar-wordsearch --source data/en_grids/example_1.png --words data/words/example.txt --no-display
ar-wordsearch --source data/videos/test_video_2.mp4 --words data/words/reading.txt --no-display
ar-wordsearch --source data/en_grids --words data/words/example.txt --no-display
ar-wordsearch --source 0 --words data/words/example.txt --no-display --max-frames 120
python -m unittest discover -s tests -p "test_*.py"
```

أضف `--free` للبحث بمسار حر أو `--correct` لتصحيح الحروف المعكوسة. في المجلّد يعرض سطر الأوامر حالة آخر صورة. تجد تقارير القياس في [results](results).

## تجهيز إصدار قابل للتنزيل

الحزمتان مخصّصتان لـ **GitHub Releases**. يتجاهل Git مجلّدَي `build/` و`dist/`، لذا رفع المصدر وحده لا ينشر الملفات التنفيذية.

- **من GitHub** افتح **Actions → Build desktop downloads → Run workflow**. يبني [ملف سير العمل](.github/workflows/desktop.yml) الحزمتين على نظاميهما عند الطلب ويعرضهما في **Artifacts**. فكّ غلاف التنزيل الخاص بـ Actions للحصول على الملفين بالاسمين الواردين في الجدول.
- **محلياً** نفّذ الأوامر التالية على كل نظام من جذر المشروع في بيئة بناء مستقلة باستخدام Python 3.12.

```bash
# Linux
python3 -m venv .venv-build
.venv-build/bin/python -m pip install -r packaging/requirements.txt
.venv-build/bin/python packaging/build.py
```

```powershell
# Windows
py -3.12 -m venv .venv-build
.\.venv-build\Scripts\python.exe -m pip install -r packaging\requirements.txt
.\.venv-build\Scripts\python.exe packaging\build.py
```

يختبر البناء تشغيل الواجهة وقراءة مثال عربي وآخر إنكليزي وفتح الفيديو من خارج المشروع، ثم يضع الأرشيف في `dist/`. للنشر افتح **Releases → Draft a new release** واختر وسم الإصدار وأرفق أرشيفَي Windows وLinux. النشر يدوي.
