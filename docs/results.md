# Results

Measured on 2026-12-29 with the pinned data of [`data.md`](data.md), which also says how
the test tables are built: texts of four length buckets, held out by group, and
deduplicated against every training split. Accuracy is the share of texts of the 13
languages given their language (Bokmål and Nynorsk count as one), and the share of texts
of other languages given `other`. `uv run python report.py` writes the full tables,
per class and with the confusions, to `training/out/report.md`.

The numbers of the linear models are those of their `model.bin` as the crate reads it,
from `language-detector-tools predict model:NAME`. Its int8 weights give the same
language as the float model on 99.86 % (729,662 of 730,705) of the test texts.

## Decision

`models/language.bin` is `linear-18-clean`: logistic regression over 2^18 hashed
character n-grams of one to five characters and words, trained on every training source
with C4 and without the English lookalikes.

- On the evaluation-only sources it gains 6 points over the previous model on texts of
  12 to 19 characters and 5 points at 20 to 49, and 9 points on telling other languages
  apart at 12 to 19.
- On the emails it agrees with the reference as often as the previous model (99.4 %),
  and more often on the 12 languages other than English (99.1 % against 97.9 %).
- It is 3.9 MB against 1 MB, and takes a median of 3.4 µs per text against 2.7 µs.
  `linear-16-clean` keeps the previous size and speed and is up to 1.5 points less
  accurate; the difference in latency is too small to matter for short texts.
- lingua is more accurate on the 13 languages at 12 to 19 characters (82.5 % against
  77.9 %), but calls a quarter of other-language texts one of its languages, and it
  takes 130 times as long.
- Nothing runs on the GPU: the character network is less accurate and slower
  ([Latency](#latency)).

## Evaluation-only sources

The models never see these sources: UD (29 treebanks, news, web, fiction, legal and
parliament text), NTREX (news), Keycloak (email templates) and FastSpell (web sentences
with gold labels). Mean over the four sources:

| Model                       | 12-19 | 20-49 | 50-99 | 100-300 | other, 12-19 | 20-49 | 50-99 | 100-300 |
| --------------------------- | ----: | ----: | ----: | ------: | -----------: | ----: | ----: | ------: |
| previous                    |  72.0 |  91.6 |  97.5 |    99.7 |         67.0 |  89.3 |  95.8 |    98.3 |
| linear 2^16, web            |  77.3 |  96.0 |  99.0 |    99.8 |         74.0 |  94.3 |  98.5 |    99.9 |
| linear 2^18, web            |  77.7 |  96.4 |  99.1 |    99.9 |         75.8 |  94.7 |  98.8 |    99.9 |
| linear 2^18, web, augmented |  78.0 |  96.0 |  99.2 |    99.8 |         76.0 |  94.7 |  98.7 |    99.9 |
| linear 2^16, clean          |  77.6 |  96.0 |  99.0 |    99.9 |         74.7 |  94.5 |  98.8 |    99.9 |
| **linear 2^18, clean**      |  77.9 |  96.4 |  99.1 |    99.9 |         76.2 |  95.1 |  98.9 |   100.0 |
| lingua 1.8, 22 languages    |  82.5 |  93.3 |  98.5 |    99.7 |         73.7 |  76.3 |  76.7 |    75.6 |
| langid-rs 1.1               |  70.2 |  87.9 |  95.9 |    99.2 |         78.0 |  92.6 |  97.7 |    99.6 |
| whatlang 0.18               |  58.0 |  76.2 |  89.8 |    97.6 |         81.5 |  85.8 |  88.1 |    87.1 |

The previous model is the detector's first model (`linear-16`'s features, Tatoeba
only, an older split). The recipes, in `training/recipes/`:

- **web** (`linear-16-web`, `linear-18-web`): Tatoeba, Thunderbird, MASSIVE, Common
  Voice, FineWeb-2, NPK and C4, Hungarian and Indonesian left out of the training texts
  of `other` so that they test unseen languages.
- **augmented**: 5 % of the training texts in upper case, 5 % without accents.
- **clean** (`linear-16-clean`, `linear-18-clean`): web, without the 34,035 training
  texts (2.5 %) of other labels that langid reads as English.

Per source:

**ud**

| Detector                 | 12-19 | 20-49 | 50-99 | 100-300 | other, 12-19 | 20-49 | 50-99 | 100-300 |
| ------------------------ | ----: | ----: | ----: | ------: | -----------: | ----: | ----: | ------: |
| previous                 |  75.0 |  94.9 |  98.6 |    99.9 |         68.5 |  90.2 |  95.9 |    98.9 |
| linear 2^16, clean       |  79.0 |  96.7 |  99.3 |    99.9 |         75.2 |  94.7 |  98.9 |    99.9 |
| **linear 2^18, clean**   |  79.8 |  96.9 |  99.4 |   100.0 |         77.5 |  95.8 |  99.0 |    99.9 |
| lingua 1.8, 22 languages |  87.6 |  96.1 |  99.1 |    99.8 |         76.3 |  78.1 |  79.4 |    74.6 |
| langid-rs 1.1            |  74.3 |  90.9 |  97.2 |    99.7 |         78.1 |  91.7 |  97.1 |    99.2 |

**ntrex**

| Detector                 | 12-19 | 20-49 | 50-99 | 100-300 | other, 12-19 | 20-49 | 50-99 | 100-300 |
| ------------------------ | ----: | ----: | ----: | ------: | -----------: | ----: | ----: | ------: |
| previous                 |  73.9 |  93.9 |  98.2 |    99.6 |         63.6 |  86.5 |  93.0 |    95.6 |
| linear 2^16, clean       |  77.8 |  96.2 |  99.3 |    99.9 |         71.4 |  93.7 |  98.7 |    99.9 |
| **linear 2^18, clean**   |  78.3 |  96.5 |  99.4 |    99.9 |         72.8 |  94.3 |  99.0 |    99.9 |
| lingua 1.8, 22 languages |  84.8 |  93.7 |  98.7 |    99.7 |         60.4 |  61.3 |  60.9 |    59.8 |
| langid-rs 1.1            |  73.5 |  90.1 |  97.5 |    99.4 |         75.3 |  91.2 |  97.5 |    99.5 |

**keycloak**

| Detector                 | 12-19 | 20-49 | 50-99 | 100-300 | other, 12-19 | 20-49 | 50-99 | 100-300 |
| ------------------------ | ----: | ----: | ----: | ------: | -----------: | ----: | ----: | ------: |
| previous                 |  75.0 |  92.3 |  99.1 |   100.0 |         72.4 |  94.7 |  99.7 |   100.0 |
| linear 2^16, clean       |  84.0 |  99.0 |  99.4 |   100.0 |         82.8 |  98.3 | 100.0 |   100.0 |
| **linear 2^18, clean**   |  82.8 |  99.2 |  99.4 |   100.0 |         84.9 |  99.0 | 100.0 |   100.0 |
| lingua 1.8, 22 languages |  83.2 |  95.6 |  99.7 |   100.0 |         88.6 |  91.8 |  91.8 |    93.5 |
| langid-rs 1.1            |  74.2 |  92.0 |  96.1 |    99.0 |         83.3 |  96.8 |  99.7 |   100.0 |

**fastspell**

| Detector                 | 12-19 | 20-49 | 50-99 | 100-300 | other, 12-19 | 20-49 | 50-99 | 100-300 |
| ------------------------ | ----: | ----: | ----: | ------: | -----------: | ----: | ----: | ------: |
| previous                 |  63.9 |  85.2 |  94.2 |    99.3 |         63.6 |  86.0 |  94.6 |    98.8 |
| linear 2^16, clean       |  69.6 |  92.3 |  97.9 |    99.7 |         69.4 |  91.1 |  97.5 |    99.9 |
| **linear 2^18, clean**   |  70.7 |  92.9 |  98.1 |    99.7 |         69.8 |  91.3 |  97.7 |   100.0 |
| lingua 1.8, 22 languages |  74.6 |  87.7 |  96.4 |    99.2 |         69.4 |  74.0 |  74.7 |    74.5 |
| langid-rs 1.1            |  58.9 |  78.7 |  92.8 |    98.5 |         75.4 |  90.7 |  96.5 |    99.6 |

**ud-unaccented**

| Detector                 | 12-19 | 20-49 | 50-99 | 100-300 | other, 12-19 | 20-49 | 50-99 | 100-300 |
| ------------------------ | ----: | ----: | ----: | ------: | -----------: | ----: | ----: | ------: |
| previous                 |  71.5 |  92.3 |  97.7 |    99.7 |         61.0 |  85.6 |  93.8 |    98.3 |
| linear 2^16, clean       |  75.6 |  94.9 |  98.8 |    99.9 |         66.5 |  90.3 |  97.5 |    99.5 |
| **linear 2^18, clean**   |  76.6 |  94.8 |  98.9 |    99.8 |         70.5 |  92.3 |  98.1 |    99.7 |
| lingua 1.8, 22 languages |  82.5 |  93.6 |  98.2 |    99.7 |         72.8 |  76.2 |  78.6 |    78.6 |
| langid-rs 1.1            |  67.5 |  86.7 |  95.8 |    99.4 |         61.7 |  82.1 |  92.8 |    98.0 |

**ntrex-unaccented**

| Detector                 | 12-19 | 20-49 | 50-99 | 100-300 | other, 12-19 | 20-49 | 50-99 | 100-300 |
| ------------------------ | ----: | ----: | ----: | ------: | -----------: | ----: | ----: | ------: |
| previous                 |  70.1 |  91.0 |  96.9 |    99.3 |         57.2 |  82.6 |  90.4 |    94.0 |
| linear 2^16, clean       |  74.2 |  93.9 |  98.4 |    99.8 |         63.3 |  89.0 |  96.7 |    99.5 |
| **linear 2^18, clean**   |  74.3 |  94.1 |  98.5 |    99.9 |         65.8 |  90.6 |  97.6 |    99.7 |
| lingua 1.8, 22 languages |  79.7 |  90.8 |  97.5 |    99.4 |         57.3 |  58.9 |  59.1 |    59.2 |
| langid-rs 1.1            |  67.4 |  85.9 |  95.5 |    98.8 |         58.7 |  80.5 |  91.7 |    97.6 |

## Emails

A local evaluation on a private collection of about 19,000 emails of several kinds,
which never leave the machine they are stored on; only aggregates are reported. The
text is the first 600 characters of each email's visible text. There are no gold
labels: the reference is the language that lingua (22 languages) and langid agree on,
which holds for 94 % of the emails (77.8 % of those English, 12.4 % one of the 12 other
languages, 9.8 % another language).

The clean recipes filter their training texts with langid, which is half of the
reference. Agreement with langid alone does not rise (95.94 % for `linear-18-clean`,
95.97 % for the previous model), while agreement with lingua alone does (98.67 % against
98.33 %).

Agreement with the reference, in %:

| Detector                    | Agreement |
| --------------------------- | --------: |
| previous                    |     99.32 |
| linear 2^16, mixed          |     68.20 |
| linear 2^18, mixed          |     67.36 |
| linear 2^16, web            |     90.81 |
| linear 2^18, web            |     91.06 |
| linear 2^18, web, augmented |     88.81 |
| linear 2^16, clean          |     99.33 |
| **linear 2^18, clean**      |     99.37 |
| whatlang 0.18               |     98.85 |
| lingua 1.8, 13 languages    |     90.18 |

By the reference's language, in %:

| Reference        | previous | linear 2^16, clean | linear 2^18, clean | whatlang |
| ---------------- | -------: | -----------------: | -----------------: | -------: |
| English          |     99.6 |               99.4 |               99.5 |     98.9 |
| the 12 others    |     97.9 |               99.1 |               99.1 |     98.6 |
| another language |     98.9 |               98.8 |               98.9 |     98.6 |

The "mixed" recipes of the first round, without C4, got only about 68 % of the emails
right: they called English email text `other`, Danish, Norwegian or Finnish. FineWeb-2
has no English, so every target language but English had web paragraphs, and web and
email style text was learned as anything but English. The held-out sentence corpora did
not show it. C4's English web paragraphs (the `-web` recipes) raised the agreement to
91 %; text with digits was still the weak spot (64 % of the English emails with at
least 5 % digits right, against 99 % for the previous model). The rest came from
English among the training texts of other labels: untranslated interface strings and
English paragraphs of other languages' web documents. Dropping the training texts that
langid reads as English (the `-clean` recipes) brought the agreement to 99.4 %.

## Texts in several languages

Emails often hold their message in two or more languages: English and a local
language, or German, French and Italian in Switzerland. `detect` gives one class for the
whole text. `languages` gives the language of each line, or of each sentence of a line
of 80 characters or more, leaving out segments too short to detect and merging
neighbours of the same language, and each language's share of the characters.
`uv run python mixed.py` scores it on the mixed tables of [`data.md`](data.md) and
writes `training/out/mixed.md`, per source and combination. Bokmål and Nynorsk count as
one language. Per text, in %:

- **Found**: every language present is reported.
- **False**: a language that is not there, or `other`, is reported.
- **Share error**: half the sum of the absolute differences between the reported and the
  true shares of characters, in points: the part of the text given to a wrong language.
- **Dominant**: `detect` gives the language with the most characters. **Largest**:
  the largest share of `languages` is that language.

| Languages           | Layout    | Texts | Found | False | Share error | Dominant | Largest |
| ------------------- | --------- | ----: | ----: | ----: | ----------: | -------: | ------: |
| English and another | lines     | 7,600 |  98.7 |   1.4 |         0.4 |     85.0 |    99.5 |
| English and another | paragraph | 7,600 |  87.4 |   1.5 |         4.2 |     85.1 |    96.8 |
| de, fr              | lines     |   600 |  99.3 |   1.3 |         0.3 |     89.3 |    99.7 |
| de, fr              | paragraph |   600 |  86.3 |   1.0 |         4.2 |     94.5 |    96.8 |
| de, it              | lines     |   600 |  99.7 |   1.8 |         0.2 |     94.5 |    99.8 |
| de, it              | paragraph |   600 |  89.8 |   1.2 |         3.5 |     94.7 |    97.0 |
| fr, it              | lines     |   600 |  99.3 |   0.8 |         0.3 |     93.0 |    99.5 |
| fr, it              | paragraph |   600 |  90.3 |   1.2 |         3.4 |     94.3 |    97.7 |
| de, fr, it          | lines     |   600 |  99.2 |   1.5 |         0.2 |     72.3 |    99.7 |
| de, fr, it          | paragraph |   600 |  81.0 |   1.7 |         4.3 |     70.5 |    94.2 |

- **On separate lines**, as emails usually are, `languages` finds every language of 99 %
  of the texts and reports a language that is not there in 1 to 2 %.
- **In one paragraph** it can only split at the ends of sentences: a block whose last
  sentence has no final punctuation is read with the next block's first sentence. It
  finds every language of 81 to 90 % of the texts: 96 % for NTREX's news sentences, 93 %
  for UD's, and 72 % for Keycloak's strings, which often have no final punctuation.
- **`detect`** gives the language with the most text for 85 % of the texts of English
  and another language, 89 to 95 % of the Swiss pairs, and 71 % of the texts in three
  languages. Most misses are texts of nearly equal shares
  (1,957 of the 2,510 misses in two languages have no language above 60 %). For German,
  French and Italian together it gives `other` for a quarter of the texts: the features
  of the whole text look like none of the three.

So callers who need every language should use `languages`; `detect` is the answer for
the whole text, usually the language with the most text, and `languages(text).dominant()`
gives that language more reliably. `languages` takes under 80 µs on one thread for a
mixed text of 390 characters (the mean of the UD mixed table, with `detect` and the JSON
input and output of `language-detector-tools languages`).

### Smoothing

A change of language between neighbouring segments costs 3 in natural log-probability
(`SWITCH_PENALTY`): the detections are the sequence with the highest sum of the
segments' log-probabilities less 3 per change, so that a short sentence of uncertain
language takes its neighbours'. Without it, each segment its own detection, long blocks
split into sentences gave more false languages. On the texts of English and another
language, and on the single-language test texts of 100 to 300 characters (its language
only, UD, NTREX and Keycloak):

| Penalty | Lines, found | Lines, false | Paragraph, found | Paragraph, false | Single-language, 100-300 |
| ------- | -----------: | -----------: | ---------------: | ---------------: | -----------------------: |
| none    |         98.8 |          3.5 |             87.9 |              3.5 |         98.1, 98.6, 98.9 |
| 2       |         98.8 |          1.6 |             87.6 |              1.7 |         99.3, 99.4, 99.8 |
| **3**   |         98.7 |          1.4 |             87.4 |              1.5 |         99.5, 99.6, 99.8 |
| 4       |         98.4 |          1.1 |             87.1 |              1.2 |         99.6, 99.6, 99.8 |
| 8       |         96.2 |          0.4 |             85.4 |              0.6 |        99.9, 99.8, 100.0 |

The penalty was chosen on these tables. Splitting every line into sentences, not only
lines of 80 characters or more, changed the mixed results by under half a point and
cost 4 points on Keycloak's single-language texts of 12 to 19 characters.

On the single-language test tables of the same sources, other languages included,
`languages` gives the text's language and no other as often as `detect` gives the right
answer, but on texts of 100 to 300 characters, which it may split into sentences:

| Length  | UD, `languages` | UD, `detect` | NTREX, `languages` | NTREX, `detect` | Keycloak, `languages` | Keycloak, `detect` |
| ------- | --------------: | -----------: | -----------------: | --------------: | --------------------: | -----------------: |
| 12-19   |            78.7 |         78.7 |               74.6 |            74.6 |                  83.9 |               83.9 |
| 20-49   |            96.4 |         96.4 |               95.0 |            95.0 |                  99.1 |               99.1 |
| 50-99   |            99.2 |         99.2 |               99.1 |            99.1 |                  99.7 |               99.7 |
| 100-300 |            99.5 |        100.0 |               99.6 |            99.9 |                  99.8 |              100.0 |

`detect` is unchanged, so every other result of this page holds.

## Architectures

The first round, before C4 (the "mixed" recipes), on the same evaluation-only tables:
only Tatoeba's test table changed when C4 was added. The numbers are of the float
models in Python. Mean over UD, NTREX, Keycloak and FastSpell:

| Model                                     | 12-19 | 20-49 | 50-99 | 100-300 | other, 12-19 | 20-49 | 50-99 | 100-300 |
| ----------------------------------------- | ----: | ----: | ----: | ------: | -----------: | ----: | ----: | ------: |
| previous: linear 2^16, Tatoeba, old split |  72.0 |  91.6 |  97.5 |    99.7 |         67.0 |  89.3 |  95.8 |    98.3 |
| linear 2^16, Tatoeba                      |  73.9 |  93.0 |  97.6 |    99.6 |         69.7 |  91.6 |  97.0 |    98.9 |
| naive Bayes 2^16, Tatoeba                 |  73.1 |  91.3 |  96.7 |    99.5 |         69.6 |  85.7 |  88.1 |    87.8 |
| naive Bayes 2^16, mixed                   |  75.2 |  94.6 |  98.7 |    99.8 |         65.1 |  83.0 |  86.3 |    86.3 |
| linear 2^16, mixed                        |  77.1 |  95.8 |  98.9 |    99.6 |         74.8 |  94.5 |  98.7 |    99.9 |
| linear 2^18, mixed                        |  78.0 |  95.8 |  98.7 |    99.6 |         76.4 |  95.0 |  98.8 |    99.9 |
| linear 2^18, mixed, augmented             |  77.7 |  95.9 |  98.8 |    99.6 |         76.4 |  95.2 |  98.6 |    99.9 |
| hidden layer of 48, 2^16, mixed           |  76.2 |  95.3 |  98.8 |    99.6 |         74.8 |  94.6 |  98.8 |   100.0 |
| character network, mixed                  |  76.0 |  95.2 |  98.3 |    99.0 |         68.2 |  90.5 |  96.3 |    98.6 |
| lingua 1.8, 22 languages                  |  82.5 |  93.3 |  98.5 |    99.7 |         73.7 |  76.3 |  76.7 |    75.6 |
| langid-rs 1.1                             |  70.2 |  87.9 |  95.9 |    99.2 |         78.0 |  92.6 |  97.7 |    99.6 |
| whatlang 0.18                             |  58.0 |  76.2 |  89.8 |    97.6 |         81.5 |  85.8 |  88.1 |    87.1 |

- **Data matters most.** The same features and data retrained by this pipeline
  (`linear-16`, Tatoeba only) gain 1 to 2 points over the previous model; the mixed
  sources (Tatoeba, Thunderbird, MASSIVE, Common Voice, FineWeb-2, NPK) add about 3
  more on short texts, and 3 to 5 on telling other languages apart. The previous model
  held out the Tatoeba sentences whose id is a multiple of 5, so most of this
  pipeline's Tatoeba test sentences were in its training: its Tatoeba numbers are not
  held out.
- **2^18 features** add about a point on short texts and on other languages, for a
  model 4 times as large (3.9 MB against 1 MB) and about 30 % slower.
- **Augmentation** (5 % of the training texts in upper case, 5 % without accents) helps
  only the tables without accents, by about a point (UD 75.5 to 76.5, NTREX 74.4 to 75.7
  at 12-19 characters), and costs 2 points on the emails. Upper case changes nothing:
  the features are lower-cased.
- **Naive Bayes** is 1 to 2 points behind on the 13 languages, and 10 to 12 behind
  at telling other languages apart.
- **A hidden layer** of 48 units adds nothing over the linear model.
- **The character network** (hashed character embeddings, convolutions of widths 3, 5
  and 7, 256 filters each, the first 256 characters) is less accurate than the linear
  model on every evaluation-only source.
- **lingua** is the best at 12-19 characters on the 13 languages, but it labels a
  quarter of other-language texts as one of its 22 languages.

## Latency

`language-detector-tools speed`: one text per call on one thread of an Intel Core
i9-12900H, after 20 warm-up calls, over 2,000 UD texts (median 77 characters):

| Detector                 | Median per text | p99 per text | Per KB |
| ------------------------ | --------------: | -----------: | -----: |
| previous, linear 2^16    |          2.7 µs |        22 µs |  84 µs |
| linear 2^16, clean       |          2.7 µs |        22 µs |  83 µs |
| **linear 2^18, clean**   |          3.4 µs |        27 µs | 103 µs |
| character network, CPU   |          240 µs |       1.5 ms | 6.9 ms |
| character network, CUDA  |          4.1 ms |       5.5 ms |  65 ms |
| lingua 1.8, 22 languages |          430 µs |       1.6 ms | 9.4 ms |
| langid-rs 1.1            |          480 µs |       690 µs | 8.7 ms |

The character network ran through ONNX Runtime (`ort` 2.0.0-rc.13) on the CPU, and on
an NVIDIA GeForce RTX 3070 Ti Laptop GPU under WSL2. One text per call leaves the GPU
idle: the launches and copies cost more than the computation. So a GPU does not lower
the latency of language detection, and no GPU path ships.

## Non-commercial data in an earlier comparison

A first comparison, before this repository's pipeline, read UD treebanks under CC BY-NC-SA
(Greek-GDT, Italian-ISDT, Polish-PDB, Czech-FicTree, Hungarian-Szeged, Turkish-IMST).
They are replaced by permissive treebanks of the same languages, or dropped where UD has
none ([`data.md`](data.md)), and none of its numbers are used here.
