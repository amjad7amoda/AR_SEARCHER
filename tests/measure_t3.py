"""Run from the repository root with venv/bin/python tests/measure_t3.py."""
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from wordsearch import solve_frame
from wordsearch.config import ALPHABET, FONTS
from wordsearch.recognition.orientation import solve_orientation
from wordsearch.search.words import search_words

from english_reading_fixture import DATA, LISTS, ROWS, measure_english_reading

OUTPUT = Path("results/T3")


def rotation_checks():
    frame = cv2.imread(str(DATA / "Screenshot (299).png"))
    truth = np.array([list(r) for r in ROWS["example"].split()])
    grid = solve_frame(frame, LISTS["example"])["grid"]
    checks = []
    for k in range(4):
        warped = np.ascontiguousarray(np.rot90(grid["ocr_warped"], k))
        answer = solve_orientation(warped, *truth.shape, grid["layout"]["cell"], LISTS["example"])
        # Compare with all four independent rotations of the printed reference.
        correct = [int((answer["matrix"] == np.rot90(truth, i)).sum()) for i in range(4)]
        ok = not answer["ambiguous"] and correct[0] > max(correct[1:])
        checks.append(dict(input_ccw=k*90, chosen_rotation=answer["rotation"], upright=ok,
                           correct_letters=correct[0], orientations=answer["orientations"]))
    return checks


def controlled_search():
    checks = {}
    for (dy, dx), name in zip(np.ndindex(3, 3), ("ul","u","ur","l","","r","dl","d","dr")):
        if not name:
            continue
        board = np.full((7, 7), "X")
        path = [(3+i*(dy-1), 3+i*(dx-1)) for i in range(4)]
        for pos, ch in zip(path, "WORD"):
            board[pos] = ch
        hit = search_words(board, ["WORD"])["WORD"]["matches"]
        checks[name] = len(hit) == 1 and hit[0]["cells"] == path and hit[0]["start"] == path[0] and hit[0]["direction"] == name
    board = np.array([list(row) for row in ["LEVEL", "XXAXX", "XXNXX", "XXXXX", "LEVEL"]])
    hits = search_words(board, ["LEVEL", "VAN", "DOG"])
    levels = hits["LEVEL"]["matches"]
    checks["repeated_palindrome"] = len(levels) == 2 and {h["start"][0] for h in levels} == {0, 4}
    checks["crossing"] = hits["VAN"]["matches"][0]["cells"] == [(0,2),(1,2),(2,2)] if hits["VAN"]["found"] else False
    checks["absent"] = hits["DOG"]["status"] == "not_found"
    for count in (1, 2):
        board = np.array([list("CAMERA")])
        candidates = {}
        confidence = np.ones(board.shape)
        for col in range(count):
            pos = (0, col)
            real = board[pos]
            board[pos] = "O"
            candidates[pos] = [dict(letter="O", score=.84), dict(letter=real, score=.82)]
            confidence[pos] = .65
        found = search_words(board, ["CAMERA", "CAMERO"], confidence, None, candidates)
        entry = found["CAMERA"]
        checks[f"tolerant_{count}"] = (entry["status"] == "uncertain" and
                                       len(entry["matches"][0]["changes"]) == count and
                                       entry["matches"][0]["cells"] == [(0,i) for i in range(6)])
        checks[f"absent_{count}"] = found["CAMERO"]["status"] == "not_found"
    return checks


def measure():
    images, errors, confusion = measure_english_reading()
    return dict(images=images, errors=errors, rotations=rotation_checks(), search=controlled_search()), confusion


def report(data, confusion):
    images = data["images"]
    total = sum(i["cells"] for i in images)
    correct = sum(i["correct"] for i in images)
    plain = sum(i["plain"] for i in images)
    top3 = sum(i["top3"] for i in images)
    words = sum((Counter(i["words"]) for i in images), Counter())
    lines = ['<div dir="rtl" lang="ar">', '', '# نتائج T3 — قراءة الحروف والبحث عن الكلمات', '',
             f'قرأ النظام **{correct} من {total} حرفًا ({correct/total:.2%})** بالاختيار الأول. '
             f'ظهر الحرف الصحيح ضمن أول ثلاثة اقتراحات في **{top3}** خلية.', '',
             'شملت التجربة الصور الإنكليزية التسع في مجلد الصور الموجبة. تمثل الصور أربعة ألغاز مطبوعة، '
             'بعضها مصوّر أكثر من مرة. قورنت القراءة بصفوف مرجعية منقولة من كل لغز. '
             'الصورة الأولى عربية وتقع خارج تقييم القارئ الإنكليزي.', '',
             '## دقة الحروف وأثرها على الكلمات', '',
             'تشير أعداد الكلمات إلى الكلمات التي تطابق مسارها مع مواقع حروفها على الرقعة المرجعية.', '',
             '| الصورة | الحروف الصحيحة | كلمات مطابقة مباشرة | استُعيدت مع شك | كلمات موجودة فاتت |',
             '|---|---:|---:|---:|---|']
    for i in images:
        w = i["words"]
        missed = [word for word, d in i["details"].items() if d["present"] and not d["valid_paths"]]
        label = i["image"].split("_2026")[0]
        lines.append(f'| [{label}](<../../{DATA / i["image"]}>) | {i["correct"]}/{i["cells"]} | '
                     f'{w.get("exact",0)} | {w.get("uncertain",0)} | {"، ".join(missed) or "—"} |')
    lines.extend(['', f'من أصل {words["present"]} كلمة موجودة عبر الصور، وُجدت {words["exact"]} مباشرة '
                  f'و{words["uncertain"]} بTolerant Search. كان عدد المسارات الخاطئة {words["wrong_paths"]}. '
                  f'تضم القوائم {words["absent"]} حالات لكلمة غائبة.', '',
                  '## أثر Aspect Ratio', '',
                  f'استُخدمت قوالب للحروف الإنكليزية بعدد {len(FONTS)} خطوط. مع تثبيت الخلايا والاتجاه، '
                  f'أعطت مطابقة الشكل وحده **{plain}/{total}**، وأعطت إضافة Aspect Ratio '
                  f'**{correct}/{total}**. الفرق في عدد الحروف الصحيحة على هذه العينة هو **{correct-plain:+d}**.', '',
                  '## أين أخطأ القارئ؟', '',
                  'في [Confusion Matrix الكاملة](t3-confusion.csv)، الصف هو الحرف المطبوع والعمود هو المقروء. '
                  'العدد في كل خانة هو عدد مرات حدوث تلك القراءة. أكثر الالتباسات تكرارًا في العينة:', '',
                  '| المطبوع | المقروء | عدد المرات |', '|---|---|---:|'])
    wrong = Counter({pair: n for pair, n in confusion.items() if pair[0] != pair[1]})
    for (real, read), n in wrong.most_common(5):
        lines.append(f'| {real} | {read} | {n} |')
    lines.extend(['', 'أمثلة من خلايا فعلية. يبدأ ترقيم الصف والعمود من 1 في الرقعة المعتدلة. '
                  'Confidence Score من 0 إلى 1.', '',
                  '| الصورة | الصف، العمود | المطبوع | المقروء | الثقة | تفسير النتيجة |', '|---|---|---|---|---:|---|'])
    seen = set()
    for e in data["errors"]:
        pair = (e["expected"], e["actual"])
        if pair in seen:
            continue
        seen.add(pair)
        candidates = e["candidates"]
        reason = (f'بقي الصحيح في المرتبة {candidates.index(pair[0])+1}.' if pair[0] in candidates
                  else 'غاب الصحيح عن أفضل ثلاثة، فتعذّر استعادته من البدائل.')
        if e["plain"] == pair[0]:
            reason += ' مطابقة الشكل وحده أعطت الحرف الصحيح.'
        elif e["confidence"] > .81:
            reason += ' تجاوزت الثقة الحدّ الذي يسمح للبحث بتبديل الحرف.'
        lines.append(f'| {e["image"].split("_2026")[0]} | {e["row"]}، {e["col"]} | {pair[0]} | {pair[1]} | '
                     f'{e["confidence"]:.2f} | {reason} |')
        if len(seen) == 7:
            break
    lines.extend(['', '## اتجاه الشبكة', '',
                  'دُوّرت الرقعة المصحّحة من لقطة الشاشة 299 أربع مرات. يختار القارئ الاتجاه بعدد الكلمات '
                  'المكتشفة ثم المطابقة مباشرة، ويستخدم تشابه القوالب لكسر التعادل. تحققنا من الاتجاه بمقارنة '
                  'القراءة مع الاتجاهات الأربعة للمرجع المطبوع.', '',
                  '| دوران الإدخال عكس الساعة | التصحيح المختار عكس الساعة | الاتجاه صحيح | الحروف الصحيحة من 100 |',
                  '|---:|---:|---|---:|'])
    for item in data["rotations"]:
        lines.append(f'| {item["input_ccw"]}° | {item["chosen_rotation"]}° | '
                     f'{"نعم" if item["upright"] else "لا"} | {item["correct_letters"]} |')
    lines.extend(['', '## حالات بحث بتحكّم مباشر في الحروف', '',
                  'استُخدمت شبكات صغيرة معروفة المسارات لعزل سلوك البحث عن أخطاء قراءة الصور.', '',
                  '| الاختبار | الحالات الناجحة |', '|---|---:|'])
    checks = data["search"]
    for title, names in [('بداية الكلمة واتجاهها وخلاياها في الاتجاهات الثمانية', ('ul','u','ur','l','r','dl','d','dr')),
                         ('كلمة Palindrome مكررة بموقعين دون عدّ المسار المعكوس مرتين', ('repeated_palindrome',)),
                         ('كلمة تتقاطع مع كلمة أخرى في خلية', ('crossing',)),
                         ('استعادة كلمة مع شك بعد استبدال حرف واحد أو حرفين', ('tolerant_1','tolerant_2')),
                         ('رفض كلمة غائبة في البحث المباشر ومع وجود بدائل', ('absent','absent_1','absent_2'))]:
        lines.append(f'| {title} | {sum(checks[n] for n in names)} من {len(names)} |')
    return '\n'.join([*lines, '', '</div>', ''])


if __name__ == "__main__":
    cv2.setNumThreads(3)
    data, confusion = measure()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "t3-confusion.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["المطبوع / المقروء", *ALPHABET, "?"])
        for letter in ALPHABET:
            writer.writerow([letter, *(confusion[letter, x] for x in ALPHABET + "?")])
    (OUTPUT / "t3.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "T3.md").write_text(report(data, confusion), encoding="utf-8")
