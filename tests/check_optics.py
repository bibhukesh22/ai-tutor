"""Score saved tests.optics output against the NCERT 2026–27 chapter."""
import json
import re
import sys
from pathlib import Path

import pymupdf

from tests.optics import questions

# Answer pattern, page, supporting passage, figure ID and figure page.
expected = [
    (r"toward.*away.*parallel", 14, "emerges parallel", "9_10", 14),
    (r"converg.*point", 18, "converging to a point", "9_12", 17),
    (r"diverg.*principal", 18, "appearing to diverge", "9_12", 17),
    (r"erect.*(larger|wider)", 9, "wider field", "9_8", 8),
    (r"diopt(re|er)", 25, "dioptre", None, None),
    (r"R\s*=\s*2\s*f", 4, "R = 2f", None, None),
    (r"incidence.*equal.*reflection.*same plane", 2, "same plane", None, None),
    (r"(?<![.\d-])2(?:\.0+)?\s*D\b", 25, "0.50 m", None, None),
]


def score(log, pdf):
    rows = [json.loads(line) for line in Path(log).read_text().splitlines()
            if line.startswith('{"q":')]
    assert [r['q'] for r in rows] == questions
    with pymupdf.open(pdf) as doc:
        pages = [' '.join(p.get_text().split()) for p in doc]
    failures = 0
    for i, row in enumerate(rows):
        answer, sources, image = row['answer'], row['sources'], row['image']
        if i >= len(expected):
            checks = {'refusal': 'uploaded chapter' in answer and not sources and not image}
        else:
            pattern, page, phrase, figure, image_page = expected[i]
            checks = {
                'fact': bool(re.search(pattern, answer, re.I | re.S))
                        and not (i == 2 and 'opposite side' in answer),
                'citation': phrase in pages[page-1] and
                            any(phrase in s['excerpt'] and page in s['pages'] for s in sources)
                            and all(page in s['pages'] for s in sources),
                'diagram': (image is None if not figure else
                            bool(image and image['id'] == 'figure_' + figure
                                 and image['page'] == image_page)),
            }
        print(i+1, checks)
        failures += not all(checks.values())
    return failures


if __name__ == '__main__':
    sys.exit(score(*sys.argv[1:]))
