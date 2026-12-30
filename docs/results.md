# Results

- From 20 characters on, the detector gives the right language for 96 % of the texts or
  more, on sources it was not trained on. It is more accurate there than lingua, langid and
  whatlang, and it also tells reliably that a text is in another language.
- Texts of 12 to 19 characters are harder: 78 % are right. lingua is better on them, but it
  takes a quarter of the texts in other languages for one of the 13.
- `languages` finds every language of 97 to 99 % of the texts whose languages are on
  separate lines, and gives a second language to 2.5 % of the texts that have only one.

The data and the test tables are described in [`data.md`](data.md). The commands in the
[README](../README.md#reproducing) write the full tables, by source and by language, to
`training/out/`.

## Accuracy by length

Percentage of texts whose language is right, by their number of characters. The left half
is for texts in the 13 languages, the right half for texts in other languages, where the
right answer is `other`. The numbers are means over four sources that no model here was
trained on: treebanks, news, email templates and web sentences.

| Detector                 | 12-19 | 20-49 | 50-99 | 100-300 | other, 12-19 | 20-49 | 50-99 | 100-300 |
| ------------------------ | ----: | ----: | ----: | ------: | -----------: | ----: | ----: | ------: |
| **this one**             |  77.8 |  96.4 |  99.1 |    99.9 |         76.1 |  95.1 |  98.9 |   100.0 |
| lingua 1.8, 22 languages |  82.6 |  93.2 |  98.5 |    99.7 |         73.7 |  76.3 |  76.7 |    75.6 |
| langid-rs 1.1            |  70.2 |  87.9 |  95.9 |    99.1 |         78.0 |  92.6 |  97.7 |    99.6 |
| whatlang 0.18            |  58.0 |  76.1 |  89.8 |    97.6 |         81.5 |  85.9 |  88.1 |    87.1 |

For the same texts, lingua takes about 130 times and langid about 80 times as long.

## Texts in several languages

**Use `languages`: it splits the text into sentences and chooses the languages of
neighbouring sentences together.** Emails can have two languages on one line, for example
when a program puts the whole text on one line. Lines never separate them, sentences do in
92 % of such texts. Where the languages are on separate lines, both ways find the same, and
sentences add at most one point of false languages.

Use `Split::Lines` to show the language of each line, or if you know that every line has
only one language.

The texts are laid out like emails, and made from sentences the model was not trained on.
_Found_ is the percentage of the texts in two or three languages for which every language
is reported. _False_ is the percentage of the texts in one language for which a second one
is reported.

| Layout                                | Lines: found | False | Sentences: found | False |
| ------------------------------------- | -----------: | ----: | ---------------: | ----: |
| Paragraphs, each on one line          |         99.0 |   0.0 |             99.0 |   0.3 |
| A long notice at the end              |         99.3 |   0.0 |             99.3 |   0.5 |
| Lines broken at 72 to 78 characters   |         99.0 |   0.9 |             99.0 |   1.8 |
| The same, quoted with `>`             |         98.9 |   1.1 |             98.9 |   1.9 |
| Bullets                               |         98.7 |   0.5 |             98.7 |   0.6 |
| Short lines, with amounts and numbers |         97.2 |  13.1 |             97.2 |  10.7 |
| The whole text on one line            |          0.0 |   0.0 |             91.8 |   0.4 |
| Bilingual lines, `Rechnung / Facture` |         18.7 |   0.1 |             70.5 |   4.2 |
| **All**                               |         76.4 |   2.0 |             94.3 |   2.5 |

The largest share of `languages` is also the better answer to "what is the main language":
in texts in several languages it is right for 94 %, `detect` for 82 %. In texts in one
language both are right.

### Why this way

- **Neighbours are chosen together** because each part alone is wrong too often: a long
  text has many parts, and one wrong part is enough to report a false language. Without
  this step, 25.6 % of the texts in one language get a second one, instead of 2.5 %. It
  finds all languages slightly less often, 94.3 % instead of 96.6 %, mostly in bilingual
  lines. Leaving out the parts the model is not sure of, or a cost for each further
  language in place of each change, gave about four times as many false languages or more
  when they found as many of the true ones.
- **A change of language costs 6** (`CHANGE_COST`). On the development texts, costs from 5 to
  7 give nearly the same share error, and others a larger one. The table above is of other
  texts.
- **A sentence ends at `.`, `!`, `?` or `…` before white space, and at the end of a line.**
  It also ends after abbreviations such as "z. B.". The rule of the Unicode standard finds
  the sentences of the treebanks no better (F1 92.9 % against 93.3 %) and gives the same
  languages, so the library needs no dependency for it.

The alternatives were compared on the same texts, by a program that is not in this
repository.

### Limits

- Two languages in one sentence, or in a line without final punctuation, are read as one
  part.
- A short line of a few letters among numbers, such as `Tel. +41 44 555 01 23` or an IBAN,
  can get any language, even with a high probability.
- Words that mix letters and digits, as in base64, quoted-printable text and identifiers,
  are not read. Undecoded text without digits, such as random letters, can still get a
  language.
- The texts of the tables are put together from unrelated sentences. The blocks of one
  language are one to six sentences long, which suits a method that uses the neighbours.

## Emails

On about 19,000 emails, the detector gives the same language as lingua and langid for
99.5 % of those on which these two agree, 94 % of all. **This reference is no gold
standard**: the two can be wrong together, and the emails on which they disagree, probably
the harder ones, are not counted. Only the first 600 characters of each email were read,
and only totals were kept.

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
- **Include English web text.** FineWeb-2 has none. Without C4, the model called 38 % of the
  English emails another language.
- **Remove English texts labelled as another language** (`drop_english`). With them, the
  agreement on emails was 95 %.
- **Test on more than sentences.** The tables above showed neither of these two faults.
