# Results

- From 20 characters on, the detector gives the right answer for 94 to 100 % of the texts, on
  sources it was not trained on. It is more accurate there than lingua, langid and
  whatlang, and it also tells reliably that a text is in another language.
- Shorter texts get a language only if one is more probable than not. At 12 to 19
  characters it gives the right one for 87 % of the texts, at 3 to 5 characters for 55 %.
  Many of the others are the same in several languages.
- `languages` finds every language of 96 to 98 % of the texts whose languages are on
  separate lines, but of only 71 to 84 % if these lines are short. It gives a wrong language
  for 0.9 % of the texts that have only one.

The data and the test tables are described in [`data.md`](data.md). The commands in the
[README](../README.md#reproducing) write the full tables, by source and by language, to
`training/out/`.

## Accuracy by length

Percentage of texts by their number of characters, first for texts in the 13 languages, then
for texts in other languages, where the right answer is `other`. The numbers are means over
four sources that no model here was trained on: treebanks, news, email templates and web
sentences. The other detectors always answer, so the rest is wrong.

| Texts in the 13 languages       |  3-5 |  6-8 | 9-11 | 12-19 | 20-49 | 50-99 | 100-300 |
| ------------------------------- | ---: | ---: | ---: | ----: | ----: | ----: | ------: |
| **this one, right**             | 54.9 | 68.8 | 78.4 |  87.1 |  95.7 |  99.0 |    99.9 |
| this one, wrong                 |  9.3 | 10.9 |  9.3 |   7.5 |   2.8 |   0.8 |     0.1 |
| this one, unsure                | 35.9 | 20.3 | 12.3 |   5.4 |   1.5 |   0.1 |     0.0 |
| lingua 1.8, 22 languages, right | 54.8 | 70.1 | 74.5 |  82.6 |  93.2 |  98.5 |    99.7 |
| langid-rs 1.1, right            | 32.9 | 46.5 | 56.5 |  70.2 |  87.9 |  95.9 |    99.1 |
| whatlang 0.18, right            | 38.2 | 37.7 | 47.3 |  58.0 |  76.1 |  89.8 |    97.6 |

| Texts in other languages        |  3-5 |  6-8 | 9-11 | 12-19 | 20-49 | 50-99 | 100-300 |
| ------------------------------- | ---: | ---: | ---: | ----: | ----: | ----: | ------: |
| **this one, right**             | 49.3 | 59.7 | 72.5 |  82.7 |  94.3 |  98.8 |   100.0 |
| this one, wrong                 | 17.6 | 18.1 | 15.0 |   9.5 |   4.0 |   1.0 |     0.0 |
| this one, unsure                | 33.0 | 22.2 | 12.4 |   7.8 |   1.7 |   0.2 |     0.0 |
| lingua 1.8, 22 languages, right | 64.2 | 68.0 | 71.3 |  73.7 |  76.3 |  76.7 |    75.6 |
| langid-rs 1.1, right            | 38.7 | 54.1 | 64.2 |  78.0 |  92.6 |  97.7 |    99.6 |
| whatlang 0.18, right            | 77.4 | 80.8 | 81.4 |  81.5 |  85.9 |  88.1 |    87.1 |

The texts of fewer than 12 characters are one to three words in a row, cut from the
sentences of the same sources. In other
languages, lingua and whatlang are right more often on them, but they also call many texts
in the 13 languages another language or a wrong one.

For the same texts, lingua takes about 130 times and langid about 80 times as long.

## Short texts

- **`detect` gives `None` if no language has a probability of at least 50 %.** `candidates`
  then gives the languages the text may be in. This also costs right answers: at 20 to 49
  characters, answering always would be right for 96.3 % of the texts instead of 95.7 %, and
  wrong for 3.6 % instead of 2.8 %. In other languages, 95.1 % would be right instead of
  94.3 %.
- **The probabilities are corrected for the length of the text**, because the model is too
  sure of short texts. The correction has one number, chosen on development texts. On test
  texts of 3 to 99 characters, 77 to 83 % of the answers with a probability of 70 to 90 %
  are right, depending on the length.
- **The languages differ.** Of the texts of 3 to 11 characters, 95 % of the Greek and 84 % of
  the English, German and Polish ones are right, but 63 % of the Portuguese, 55 % of the
  Nynorsk and 44 % of the Bokmål and Danish ones. Most of the wrong Danish ones are given as
  Norwegian.
- **Training with short texts is not worth its price yet.** The recipe `linear-18-short` adds
  segments and cuts of one to three words. At 3 to 11 characters, it is right for 67 %
  instead of 62 % of the texts in other languages, 84 % instead of 72 % of the Dutch and
  90 % instead of 80 % of the Finnish ones, but 77 % instead of 84 % of the English ones. It also
  takes longer texts in Maltese, Afrikaans and Galician for one of the 13 languages more
  often: at 50 to 99 characters, 98.5 % instead of 98.8 % of the texts in other languages are
  right.

## Texts in several languages

**Use `languages`: it detects the language of each line, and counts the lines whose
language has a probability of at least 99 %.** Split by sentences instead if a line can have
several languages, for example when a program puts the whole text on one line: the
[README](../README.md#texts-in-several-languages) shows how.

The texts are laid out like emails, and made from sentences the model was not trained on.
_Found_ is the percentage of the texts in two or three languages for which every language
is reported. _False_ is the percentage of the texts in one language for which another one
is reported. Bokmål and Nynorsk count as one language.

| Layout                                 | Lines: found | False | Sentences: found | False |
| -------------------------------------- | -----------: | ----: | ---------------: | ----: |
| Paragraphs, each on one line           |         96.0 |   0.0 |             96.0 |   0.3 |
| A long notice at the end               |         98.0 |   0.0 |             98.0 |   0.7 |
| Lines broken at 72 to 78 characters    |         95.7 |   0.9 |             95.7 |   2.1 |
| The same, quoted with `>`              |         95.9 |   1.1 |             95.8 |   2.5 |
| Bullets                                |         96.0 |   0.4 |             96.0 |   0.7 |
| Short lines, with amounts and numbers  |         84.3 |   3.1 |             84.3 |   3.2 |
| One short line in the middle of others |         71.0 |   2.7 |             71.0 |   2.7 |
| The whole text on one line             |          0.0 |   0.0 |             90.5 |   0.5 |
| Bilingual lines, `Danke. / Merci.`     |         20.9 |   0.1 |             94.8 |   5.3 |
| Bilingual lines, `Rechnung / Facture`  |          8.4 |   0.2 |              8.4 |   0.2 |
| **All**                                |         72.6 |   0.9 |             88.2 |   1.8 |

Of the three sources of these texts, only one has texts of emails: short templates. It is
the hardest: all languages are found in 67.1 % of its texts by lines, and in 75.9 % by
sentences.

The first language of `languages` is also the better answer to "what is the main language"
of a text in several languages: it is right for 88.9 % of them, `detect` for 83.3 %. For
texts in one language it is right for 99.2 %, `detect` for 100.0 %, because `languages` is
empty if no line is sure. Use `detect` then.

### Why this way

- **Lines, not sentences,** because sentences give a false language twice as often, and find
  more only where a line has several languages. That was rare in a sample of public emails,
  which is not in this repository.
- **Only sure lines count,** because a text has many lines, and one wrong line is enough to
  report a false language. On the development texts, 13.1 % of the texts in one language get
  another one if every line counts, and 2.6 % if a line needs 99 % (`SURE_PROBABILITY`). The
  price is that all languages are found in 72.5 % of the texts instead of 83.5 %. This
  is the right choice if most texts have one language.

### Limits

- Two languages in one line are read as one, and by sentences too if no sentence ends
  between them.
- A sentence ends at `.`, `!`, `?` or `…` before white space, so also after abbreviations
  such as "z. B.". It does not end at the Greek question mark `;`.
- A single word can get a wrong language with a high probability: "Ja" is given as Finnish
  and "Buenos dias", without its accent, as Portuguese.
- A text with no more letters than digits, such as `Tel. +41 44 555 01 23` or an IBAN, gets no
  language.
- Words that mix letters and digits, as in base64, quoted-printable text and identifiers,
  are not read. Undecoded text without digits, such as random letters, can still get a
  language.
- The texts of the table are put together from unrelated sentences, and real emails do not
  have its layouts equally often.

## The model

`models/language.bin` is the recipe `linear-18-clean`: logistic regression over 2^18
hashed character n-grams of one to five characters and words. It has 3.9 MB.

- **Smaller:** `linear-16-clean` has 1 MB and is up to 1.5 points less accurate.
- **More complex models are no better.** With the same data, a hidden layer added nothing,
  and a character network was less accurate, much slower on the processor, and slower still
  on a graphics card with one text per call. Naive Bayes was 10 to 14 points worse at telling
  other languages apart.

If you retrain it:

- **Use many sources.** Tatoeba alone is 3 to 4 points worse on texts under 50 characters.
- **Include English web text.** FineWeb-2 has none. Without C4, an earlier model took much
  English text for another language.
- **Remove English texts labelled as another language** (`drop_english`), such as
  untranslated strings.
- **Test on more than sentences.** The tables above show neither of these two faults.
