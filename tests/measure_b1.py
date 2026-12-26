"""Run from the repository root with venv/bin/python tests/measure_b1.py."""
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from wordsearch.arabic.marks import split_arabic_letter
from wordsearch.arabic.reader import ARABIC_LETTERS, read_arabic_letter
from wordsearch.arabic.solver import load_arabic_words, solve_arabic_frame
from wordsearch.evaluation.arabic import confusion_matrix

from english_reading_fixture import measure_english_reading
from wordsearch.config import ALPHABET

OUT = Path("results/B1")

# Visual transcriptions. Columns follow image coordinates: leftmost cell first.
ROWS = {
    "arabic_grid.png": """
ي م ع ض ع ب و س ا ح
ش ظ ث غ ش ط ح م ق غ
ب غ ف ك ا ذ ز ر ث ق
ك ج ز ق خ ع ا ص و م
ا س ن ظ ع ط ج ت ت ف
ت ط ه ز ض ت ص ي د ح
د ا و ص ذ و ش ن ظ ش
ت ذ ر ط ي ل ذ ط ن ر
د ه ه ر خ ج خ ك ف م
ل ض ب ك س ل ض ن ص ث""",
    "1.png": """
م ن ل ب خ ب ز و ط خ ف
ا ر س ك ط ه د ش ظ ذ ظ
خ ظ خ و ر ج خ ا ت ع ض
ف ر ش ب ك ه ت ب ب ع ص
ن ر و ط غ ظ ص غ ث ت ن
ض خ ض ف ل ظ ز ي ث د ا
ذ و ن د ي ا ج ع ث ع ص
ك ح م ت ل ج ل ت ص د ح
د ا ر د ض ب و ز ض ر ف
ل س خ ت م ف ص م ل ق ي
ض م ف ذ ك ض ذ خ م ض ل
ك ت ز ا و ر د ك ج ن ص""",
    "arabic-word-search.png": """
ث ش ج ي م ز ج ض ف ز ذ ح
ق م د ن ظ ز ي ز س ح ظ غ
ل ر ص ش ع ز ف ض ف و ر خ
ق م ز ز س ط ه ل و ذ ظ ع
ر ا ذ ك خ م ز و ط ه ل ش
ك ه غ ي س ذ ض ل ذ د ط ث
ه ا ب ص ط ب ص ا ا ت ع د
ر ج ط م ر ذ ف ز ش ل ز و
ل ي ف ح ص ا ن غ ب ض ت خ
ذ م غ م ن ج ذ ش و ت ف ش
و ن غ م ح و د ه س ك ك غ
ص ك ر ق ظ ب ر ش ا و و ز""",
    "2.png": """
ت ش ر س د ح ج ج ف ث ج ا ي و ع ع
ظ د ك ج د م ك ت ث ف ز ج ظ غ ا غ
ظ د و ه م ك ح ت ح ي ص ج ك ر ب خ
ر ي ض ا ح د ت خ ر ب ص ي ز و ح م
ع م ف ت م ت ي ت ش ه ق ت ط ب ر ق
د ع ه ل ر ز ث غ ر ح ظ ع ا غ م د
و ف غ ت ب م م ب ق ج ا ت ظ ق ث ظ
ق ع ل ي ف ي ف ر س ظ ك ز ع م ج ذ
و ا ض ه ر ض ت ث ض ظ س ب خ ه ش د
ا ي ظ ق ح ق ن س ح ع ض ت ف ك خ ه
ف خ ش ق ث ي ص ه ث س د و ر ه ه ث
ز ظ ب ث ح ف ي غ ذ ض ج ق ت ع ل م
ح ر ذ ا ت ر ه ي ب ر ع ح ث م ه ع
ل ق غ ص ك ذ ذ ص ج ل ت ث ض ج ز ش
ذ ل ه ذ ه ك ر ظ ف ع خ ح ز ر ل ر
ر د ب ك ظ غ ر غ ك ع ض ر ي و ش ر""",
}
# Independent annotations: positive above, negative below, zero for undotted.
MARKS = {ch: n for n, chars in ((1,"خذزضظغفن"), (2,"تق"), (3,"ثش"),
                                 (-1,"بج"), (-2,"ي")) for ch in chars}


def summarize(matrix, labels):
    total = int(matrix.sum())
    counts = Counter({(ch, (labels+"?")[j]): int(n) for i, ch in enumerate(labels)
                      for j, n in enumerate(matrix[i]) if j != i and n})
    return dict(total=total, correct=int(np.trace(matrix)), represented=int(np.count_nonzero(matrix.sum(axis=1))),
                pairs=[dict(actual=a, predicted=b, count=n) for (a,b), n in counts.most_common(5)])


def cells_and_readings():
    combined = np.zeros((28, 29), dtype=int)
    samples, boards = [], []
    for name, rows in ROWS.items():
        truth = np.array([row.split() for row in rows.strip().splitlines()])
        words = ("حاسوب بكسل مرشح نقاط شبكات حروف تصوير خطوط غزال".split()
                 if name == "arabic_grid.png" else load_arabic_words("data/words/arabic_vocabulary.txt")
                 if name == "2.png" else load_arabic_words("data/words/arabic_animals.txt"))
        path = Path("data/ar_grids") / name
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(path)
        res = solve_arabic_frame(frame, words)
        answer, grid = res["solution"], res["grid"]
        if answer is None:
            raise ValueError(f"No reading for {name}")
        # Undo any chosen board rotation so reference cell coordinates stay fixed.
        prediction = np.rot90(answer["matrix"], -(answer["rotation"]//90))
        matrix = confusion_matrix(truth, prediction)
        combined += matrix
        board = grid["ocr_warped"]
        cell = grid["cell_map"]["cell"]
        if board.shape != (truth.shape[0]*cell, truth.shape[1]*cell):
            raise ValueError(f"Unexpected layout for {name}")
        for r, c in np.ndindex(truth.shape):
            ch = truth[r, c]
            if ch in MARKS:
                tile = board[r*cell:(r+1)*cell, c*cell:(c+1)*cell]
                samples.append((name,r+1,c+1,ch,tile))
        boards.append(dict(image=name, **summarize(matrix,ARABIC_LETTERS)))
    return combined, boards, samples


def size_sweep(samples):
    records, examples = [], []
    for blur, sizes in ((0, range(64,7,-1)), (1, (64,32,24,16,8))):
        for size in sizes:
            counts = Counter()
            lost = 0
            for name,r,c,ch,tile in samples:
                small = cv2.resize(tile, (size,size), interpolation=cv2.INTER_AREA)
                if blur:
                    small = cv2.GaussianBlur(small,(0,0),blur)
                restored = cv2.resize(small,(64,64),interpolation=cv2.INTER_LINEAR)
                _, _, marks = split_arabic_letter(restored)
                counts[name] += int(marks == MARKS[ch])
                lost += int(marks == 0)
                if size == 16 and blur == 1 and marks == 0 and len(examples) < 5:
                    before, _, _, original_marks = read_arabic_letter(tile)
                    after, _, _, _ = read_arabic_letter(restored)
                    if before == ch and original_marks == MARKS[ch] and after != ch:
                        examples.append(dict(image=name,row=r,col=c,printed=ch,read=after))
            records.append(dict(px=size, blur_sigma=blur, correct=sum(counts.values()), lost=lost,
                                by_image=dict(counts)))
    return records, examples


def english_matrix():
    _, _, counts = measure_english_reading()
    matrix = np.array([[counts[actual, read] for read in ALPHABET + "?"] for actual in ALPHABET])
    return matrix


def limits(records, total, key=None):
    smallest = stable = None
    all_larger_pass = True
    for row in sorted((r for r in records if r["blur_sigma"] == 0), key=lambda r: -r["px"]):
        value = row["correct"] if key is None else row["by_image"][key]
        passed = value == total
        all_larger_pass = all_larger_pass and passed
        if passed:
            smallest = row["px"]
        if all_larger_pass:
            stable = row["px"]
    return dict(smallest=smallest,stable_from=stable)


def main():
    cv2.setNumThreads(3)
    matrix, boards, samples = cells_and_readings()
    sweep, errors = size_sweep(samples)
    sizes = Counter(p[0] for p in samples)
    english = english_matrix()
    data = dict(arabic=summarize(matrix, ARABIC_LETTERS), english=summarize(english, ALPHABET), boards=boards,
                dotted=len(samples), dotted_by_image=dict(sizes), sweep=sweep,
                limits=limits(sweep,len(samples)), per_image={k:limits(sweep,v,k) for k,v in sizes.items()},
                examples=errors)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"b1-confusion.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["المطبوع / المقروء",*ARABIC_LETTERS,"?"])
        writer.writerows([ch,*row] for ch,row in zip(ARABIC_LETTERS,matrix))
    with (OUT/"english-confusion.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["المطبوع / المقروء", *ALPHABET, "?"])
        writer.writerows([ch, *row] for ch, row in zip(ALPHABET, english))
    (OUT/"b1.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (OUT/"B1.md").write_text(report(data),encoding="utf-8")


def report(d):
    lines = ['<div dir="rtl" lang="ar">', '', '# نتائج B1 — قراءة الحروف العربية ووضوح النقاط', '',
             '## مقارنة Confusion Matrices للعربية والإنكليزية', '',
             'قورنت القراءة الأولى لكل خلية بالحرف المطبوع. نُسخت صفوف الرقع العربية الأربع من الصور، '
             'وأُعيد قياس عينة T3 الإنكليزية من صورها ضمن الاختبار نفسه. الصف في المصفوفة هو الحرف المطبوع والعمود هو المقروء، '
             'وعلامة الاستفهام تعني خلية تعذّرت قراءتها.', '',
             '| العينة | الصور | الحروف الممثّلة | الصحيح / الإجمالي | الدقة | الأخطاء |',
             '|---|---:|---:|---:|---:|---:|']
    for label, n, row in (('العربية',len(d["boards"]),d["arabic"]),('الإنكليزية',9,d["english"])):
        lines.append(f'| {label} | {n} | {row["represented"]} | {row["correct"]}/{row["total"]} | '
                     f'{row["correct"]/row["total"]:.2%} | {row["total"]-row["correct"]} |')
    lines.extend(['', '[Arabic Confusion Matrix](b1-confusion.csv) · [English Confusion Matrix](english-confusion.csv)', ''])
    for name,row in (('العربية',d["arabic"]),('الإنكليزية',d["english"])):
        if not row["pairs"]:
            lines.append(f'- **{name}:** تركزت كل القراءات على قطر المصفوفة، أي طابق كل حرف مطبوع الحرف المقروء.')
        else:
            detail = '، '.join(f'قُرئ {p["actual"]} على أنه {p["predicted"]} ({p["count"]})' for p in row["pairs"][:3])
            lines.append(f'- **{name}:** من أكثر الالتباسات تكرارًا: {detail}.')
    lines.extend(['', 'تختلف الرقع والخطوط وظروف التصوير بين العينتين، لذلك تصف النسب أداء القارئين '
                  'على هذه الصور تحديدًا.', '', '## متى تبقى النقاط واضحة؟', '',
                  f'اختُبرت **{d["dotted"]} خلية منقوطة**. اعتُبرت النقاط واضحة عندما أعاد فاصل النقاط '
                  'العدد الصحيح والموضع الصحيح فوق جسم الحرف أو تحته. قد يقرأ المصنّف الحرف صحيحًا حتى إذا أخطأ '
                  'فاصل النقاط، لأنه يستفيد أيضًا من شكل الحرف الكامل.', '',
                  'صُغّرت كل خلية بعد تصحيح منظور الرقعة إلى كل حجم صحيح من 64 حتى 8 بكسل، ثم أُعيدت '
                  'إلى 64 بكسل لتمريرها إلى القارئ كالمعتاد. الحجم المذكور هو طول ضلع الخلية قبل إعادة التكبير. '
                  'تختبر التجربة أثر تقليل الدقة مع ثبات حدود الخلايا.', ''])
    stable = d["limits"]["stable_from"]
    if stable is None:
        lines.append('**لم يتحقق حدّ ثابت تنجح عنده كل النقاط في الصور الأربع** وتستمر صحيحة عند جميع الأحجام الأكبر حتى 64 بكسل.')
    else:
        lines.append(f'**أصغر حجم ثابت بنجاح كامل للعينة هو {stable} بكسل.**')
    if d["limits"]["smallest"] is not None:
        lines.append(f'أصغر حجم مفرد نجح فيه الفصل لكل العينة هو {d["limits"]["smallest"]} بكسل.')
    clear = [r for r in d["sweep"] if r["blur_sigma"]==0]
    below = [r["px"] for r in clear if r["correct"]/d["dotted"] < .95]
    threshold = max(below, default=7) + 1
    if threshold <= 64:
        lines.append(f'بمعيار 95%، **{threshold} بكسل** هو أصغر حجم بقيت فيه نتيجة العدّ والموضع '
                     'صحيحة لما لا يقل عن 95% من الخلايا عنده وعند كل الأحجام الأكبر المجرّبة.')
    lines.extend(['', '| الصورة | الحروف الصحيحة بالحجم الأصلي | الخلايا المنقوطة | أصغر حجم نجحت فيه كلها | أصغر حجم استمرّ نجاحه حتى 64 |',
                  '|---|---:|---:|---:|---:|'])
    for b in d["boards"]:
        name=b["image"]
        lim=d["per_image"][name]
        lines.append(f'| [{name}](../../data/ar_grids/{name}) | {b["correct"]}/{b["total"]} | '
                     f'{d["dotted_by_image"][name]} | {lim["smallest"] or "—"} | {lim["stable_from"] or "—"} |')
    lines.extend(['', 'الشرطة تعني أن الشرط لم يتحقق ضمن المجال المجرّب.', '',
                  '## أثر التصغير وBlur', '',
                  'عند كل حجم أدناه أُعيد القياس بعد إضافة Gaussian Blur بانحراف معياري مقداره بكسل واحد '
                  'بعد التصغير وقبل إعادة التكبير. «اختفت النقاط» تعني أن الفاصل أعاد صفرًا لحرف منقوط.', '',
                  '| ضلع الخلية بالبكسل | عدد وموضع صحيحان دون تمويه | عدد وموضع صحيحان مع Blur | اختفت النقاط مع Blur |',
                  '|---:|---:|---:|---:|'])
    for blurry in (r for r in d["sweep"] if r["blur_sigma"]):
        normal = next(r for r in clear if r["px"]==blurry["px"])
        lines.append(f'| {normal["px"]} | {normal["correct"]}/{d["dotted"]} | '
                     f'{blurry["correct"]}/{d["dotted"]} | {blurry["lost"]} |')
    if d["examples"]:
        lines.extend(['', 'أمثلة عند 16 بكسل مع Blur. في الصورة الأصلية قُرئ الحرف ونقاطه صح، '
                      'وبعد التصغير وBlur عاد عدّ النقاط صفرًا وتغيّرت القراءة. الصف والعمود يبدآن من 1 من أعلى اليسار.', '',
                      '| الصورة | الصف | العمود | المطبوع | المقروء بعد التدهور |', '|---|---:|---:|---|---|'])
        for e in d["examples"]:
            lines.append(f'| {e["image"]} | {e["row"]} | {e["col"]} | {e["printed"]} | {e["read"]} |')
    return '\n'.join([*lines,'','</div>',''])


if __name__ == "__main__":
    main()
