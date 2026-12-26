"""Measure B2 on the original Nature board."""
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import cv2
import numpy as np

from english_reading_fixture import ROWS
from wordsearch import load_words, solve_frame
from wordsearch.search.words import search_words

OUT = Path("results/B2")
SOURCE, = Path("data/test_detection/positive").glob("photo_9_*.jpg")


def benchmark(board, words):
    for _ in range(10):
        search_words(board, words, free=True)
    times = []
    for _ in range(200):
        start = perf_counter_ns()
        results = search_words(board, words, free=True)
        times.append((perf_counter_ns()-start)/1e6)
    return results, times


def main():
    words = load_words("data/words/nature.txt")[:10]
    truth = np.array([list(row) for row in ROWS["nature"].split()])
    frame = cv2.imread(str(SOURCE))
    answer = solve_frame(frame, words)["solution"]
    if answer is None or not np.array_equal(answer["matrix"], truth):
        raise ValueError("The reading did not match the printed Nature board")
    board = answer["matrix"]
    results, times = benchmark(board, words)
    straight = search_words(board, words)
    rows = []
    for word, result in results.items():
        paths = [hit["cells"] for hit in result["matches"]]
        for path in paths:
            assert len(set(path)) == len(path)
            assert "".join(board[pos] for pos in path) == word
            assert all(max(abs(r-y), abs(c-x)) == 1 for (r,c),(y,x) in zip(path,path[1:]))
        direct = {tuple(hit["cells"]) for hit in straight[word]["matches"]}
        assert direct <= {tuple(path) for path in paths}
        rows.append(dict(word=word, straight=len(direct), bent=len(paths)-len(direct), paths=paths))
    data = dict(source=str(SOURCE), shape=list(board.shape), runs=len(times), median_ms=median(times),
                p95_ms=quantiles(times,n=100)[94], max_ms=max(times), words=rows)
    # Extend only the benchmark matrix; the photographed board is kept intact.
    expanded = np.random.default_rng(42).choice(board.ravel(), size=(16, 16))
    expanded[:11, :11] = board
    _, expanded_times = benchmark(expanded, words)
    timing = dict(shape=list(expanded.shape), board=["".join(row) for row in expanded],
                  median_ms=median(expanded_times), p95_ms=quantiles(expanded_times, n=100)[94],
                  max_ms=max(expanded_times))
    data["expanded_benchmark"] = timing
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "b2.json").write_text(json.dumps(data,indent=2)+"\n")
    lines = ['<div dir="rtl" lang="ar">', '', '# نتائج B2 — المسارات المنعطفة على رقعة Nature', '',
             f'استُخدمت [صورة Nature الأصلية](../../{SOURCE}) بأبعادها **11 × 11**. '
             'طابقت قراءة الصورة الحروف المطبوعة. اختُبرت أول عشر كلمات من قائمة Nature.',
             '', f'Median لزمن البحث **{data["median_ms"]:.2f} مللي ثانية** خلال 200 تشغيل، '
             f'وP95 **{data["p95_ms"]:.2f} مللي ثانية**. يبدأ القياس بعد قراءة الحروف.',
             '', '| الكلمة | مسارات مستقيمة | مسارات منعطفة |', '|---|---:|---:|']
    for row in rows:
        lines.append(f'| {row["word"]} | {row["straight"]} | {row["bent"]} |')
    lines.extend(['', 'تحقّق الاختبار من ترتيب الحروف وتجاور الخلايا ومنع إعادة استخدام الخلية في كل مسار. '
                  'الجدول يخصّ الرقعة الأصلية 11 × 11.', '',
                  '## قياس الأداء المطلوب على 16 × 16', '',
                  'وُضعت مصفوفة Nature في أعلى يسار شبكة رقمية، ومُلئت الخلايا الإضافية بحروف اختيرت '
                  'من حروف Nature ببذرة ثابتة 42. استُخدمت الكلمات العشر نفسها و200 تشغيل. '
                  'التوسعة مخصّصة لقياس الزمن.', '',
                  f'Median **{timing["median_ms"]:.2f} مللي ثانية**، وP95 **{timing["p95_ms"]:.2f} مللي ثانية**، '
                  f'وMax **{timing["max_ms"]:.2f} مللي ثانية** مقابل 66.67 مللي ثانية للإطار عند 15 إطارًا/ثانية.',
                  '', '</div>', ''])
    (OUT / "B2.md").write_text('\n'.join(lines),encoding="utf-8")


if __name__ == "__main__":
    main()
