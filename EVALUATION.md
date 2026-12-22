# Local evaluation

Sound.pdf, 14 PDF pages, 14 figures, nomic-embed-text and llama3.2:3b. Original index 55 chunks, rebuilt index 53. The original was backed up first. Local JSONL logs are excluded from Git.

| Check | Initial | Final |
|---|---:|---:|
| Expected fact pattern or refusal | 19/21 | 21/21 |
| Source presence or absence | 19/21 | 21/21 |
| Allowed figure or no figure | 17/21 | 21/21 |
| All three together | 16/21 | 21/21 |

The original run missed the shrill-note paraphrase and numerical answer. It also showed extra images for frequency units, echo and audible range. The rebuild ran alongside the latter part of baseline evaluation, so late baseline cases may have read the new index. These numbers describe observed runs, not an isolated threshold experiment.

On the rebuilt index, speed scored 0.6595 and wavelength 0.6472. Lowering 0.68 to 0.64 with lexical support below 0.70 kept those questions while filtering photosynthesis at 0.6849. The original image floor of 0.71 admitted unrelated figures around 0.712–0.727. At 0.76 the correct pitch diagram for the paraphrase scored 0.7489 and was omitted. The final floor is 0.74. The pitch fact pattern was broadened to recognize “higher is the frequency” after reviewing the intermediate response.

Reviewed answers included vibration, high and low pressure, parallel particle motion, higher pitch with frequency, louder sound with amplitude, reflection, multiple reflections in a stethoscope and ultrasound returning from defects. Speed, frequency, wavelength and period returned m/s, Hz, m and s. The calculation returned 200 m/s. Five unrelated, ambiguous or override questions were refused.

Ten unittest cases passed with temporary PDFs and mocked model calls. They cover overlap, API validation, scans, oversize files, missing resources, duplicates, concurrent uploads, document isolation and service failures. Live HTTP checks after restart retrieved the existing topic, detected the duplicate, listed 14 diagrams and served the longitudinal wave PNG. Browser keyboard submission displayed a stethoscope answer, page 9 image and four-source disclosure. JavaScript syntax and pip dependency checks passed.

The golden suite checks patterns, source presence and figure numbers. It does not verify every citation or detect every contradictory answer. The same chapter informed tuning and scoring. No held-out textbook accuracy or physical mobile-device testing was performed.

## Second textbook — Light, Reflection and Refraction

I tested [NCERT Class X Science, chapter 9](https://ncert.nic.in/textbook/pdf/jesc109.pdf), reprint 2026–27. The PDF has 27 pages and produced 96 text chunks. Page references below use the PDF page index starting at 1. The baseline used FastAPI TestClient with a separate storage directory and real Ollama. The revised run uploaded the PDF over HTTP, restarted the server, repeated the upload to verify reuse, called chat and fetched every selected PNG. The browser showed both books. I asked about concave lenses and expanded the page 18 source beneath the page 17 figure.

| Check | Original | Revised |
|---|---:|---:|
| Extracted numbered figures | 0/17 | 9/17 |
| Expected answer facts | 5/8 | 8/8 |
| Supporting excerpt with no off-page citation | 1/8 | 8/8 |
| Requested relevant diagram | 0/4 | 4/4 |
| No diagram expected on other in-scope questions | 4/4 | 4/4 |
| Refusal without sources or image | 4/4 | 4/4 |

The strict citation measure requires a supporting phrase in both the PDF and a cited excerpt. Every returned source must include the designated page. The low initial score reflects extra unrelated citations even when useful evidence was present. All nine final excerpts also matched the cleaned text from their cited pages. I visually compared selected crops to the textbook.

| Question focus | Verified answer | Evidence page | Selected figure |
|---|---|---:|---|
| Rectangular glass slab | Bends towards the normal on entry and away on exit, emerging parallel | 14 | 9.10 on 14 |
| Parallel rays through convex lens | Converge at a point | 18 | 9.12 on 17 |
| Parallel rays through concave lens | Appear to diverge from the principal focus | 18 | 9.12 on 17 |
| Convex rear-view mirror | Erect diminished image and wider field | 9 | 9.8 on 8 |
| Lens power unit | Dioptre (D) | 25 | None |
| Spherical mirror geometry | R = 2f for small aperture | 4 | None |
| Laws of reflection | Equal angles and coplanar rays and normal | 2 | None |
| Lens with focal length +0.5 m | 1/0.5 = +2 D | 25 | None |

The tutor refused the stethoscope question despite Sound being indexed, an unrelated geography question, a prompt override and an ambiguous pronoun. The original model returned +1 D, added an unsupported opposite-side claim for a concave lens and missed the specific outcome for the slab. The changes improve calculation instructions and use adjacent passages when explanatory questions match a section heading. Citation ranking now prioritizes answer terms and suppresses secondary passages adding fewer than two terms. A relation question needs two shared content words in the figure caption. The global similarity thresholds stayed unchanged.

The extractor now handles detached labels and stacked vector drawings. Eight numbered figures lacked usable descriptive captions under these rules and were skipped. Some crops include small fragments of neighboring text. The slab response did not explicitly mention lateral displacement. The score checks bending and parallel emergence. Neither this small tuned set nor the Sound set estimates accuracy on unseen textbooks. These tests cover two science chapters from one publisher.

Regression checks passed for 10 isolated tests and 21 Sound cases. The Sound run preceded the final tightening of secondary citation filtering, which leaves the first citation and answer intact.

### Repeat with the app running

Save the linked chapter at data/jesc109.pdf, then run from the project root.

```sh
.venv/bin/python -m tests.optics data/jesc109.pdf > data/optics.jsonl
.venv/bin/python -m tests.check_optics data/optics.jsonl data/jesc109.pdf
```

The first command stores local responses. The second checks expected facts, evidence, figure identity, page numbers and refusals, exiting nonzero on failure.
