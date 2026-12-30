# Data

Every file the training and the evaluation read is pinned in
[`training/sources.toml`](../training/sources.toml) by its URL and SHA-256, with its
source's description and licence. `uv run python sources.py` fetches the files into
`training/data/` and verifies them; a file whose digest differs is removed.

## Roles and splits

A source either trains or only evaluates:

- **train**: each segment goes to the test, development or training split by a hash
  of its source and group (10 %, 10 %, 80 %). A group is a unit that must not be split,
  such as a Tatoeba sentence id, a Thunderbird string key (the same in every locale)
  or a FineWeb-2 or C4 document. Files with partitions of their own (MASSIVE, NPK) keep them.
- **evaluate**: every segment is a test segment. The models never see these sources.

A test or development segment is dropped if its normalised text (case folded,
letters and digits only) occurs in any training split.

The test tables are built from the test segments in four length buckets
(12-19, 20-49, 50-99 and 100-300 characters), with up to 500 texts per language and
bucket. A text joins shuffled segments up to a length drawn in the bucket, or takes a
window of words from a longer segment. `ud` and `ntrex` also have tables in upper case
and without accents.

Short texts have tables of their own, with up to 600 texts per language, 150 for a language
that is none of the model's:

- `NAME-whole`: distinct segments of one to three words, such as a greeting or a button.
- `NAME-cut`: one to three words in a row, from a random place in a longer segment.

`dev-short` holds the same from the development segments of every training source.

[`training/everyday.toml`](../training/everyday.toml) lists about 40 everyday words and
phrases per language, written for this repository: greetings, thanks, yes and no, days, and
words of emails. A word is right in every language that lists it. It only tests: no model is
trained on it or chosen by it.

The mixed tables (`out/sets/mixed/`) hold texts laid out as the visible text of emails,
100 per layout and choice of languages: each language alone, English with each other
language, and German, French and Italian in pairs and all three. Each language gets a
block of one to six segments, in a random order; a text in one language has three blocks
of it. The blocks are not translations of each other. The layouts are:

| Layout             | What                                                                                                         |
| ------------------ | ------------------------------------------------------------------------------------------------------------ |
| paragraphs         | Each block is one long line, with an empty line between blocks                                               |
| notice             | The same, and the last block is long: 6 to 12 segments                                                       |
| wrapped            | Each block is broken into lines of at most 72 to 78 characters                                               |
| quoted             | The same, and the lines after the first block start with `>`                                                 |
| bullets            | Each segment is a line of its own after a bullet                                                             |
| short lines        | Each segment has at most 40 characters and is followed by a line such as an amount, a date or a phone number |
| short line between | One segment of at most 40 characters is a line in the middle of such lines of the other languages            |
| one line           | The whole text is one line                                                                                   |
| bilingual lines    | Each line has a segment of at most 40 characters of each language, separated by slashes                      |

The `dev-` tables are made from development segments of Tatoeba, Thunderbird, and
FineWeb-2 with C4, and are for choosing parameters. The `test-` tables are made from
`ud`, `ntrex` and `keycloak`, and are for reporting. Keycloak has no Nynorsk.

## Sources

| Source       | Role     | What                                                | Licence                    |
| ------------ | -------- | --------------------------------------------------- | -------------------------- |
| tatoeba      | train    | Short sentences written by volunteers               | CC BY 2.0 FR               |
| thunderbird  | train    | An email client's interface strings, 78 locales     | MPL-2.0                    |
| massive      | train    | Voice assistant utterances, 34 locales              | CC BY 4.0                  |
| common-voice | train    | Sentences collected for reading aloud               | CC0                        |
| fineweb-2    | train    | Web paragraphs, test shard, language score ≥ 0.9    | ODC-By                     |
| c4           | train    | English web paragraphs, first validation shard      | ODC-By                     |
| npk          | train    | Norwegian Bokmål and Nynorsk sentences              | CC0, Apache-2.0            |
| ud           | evaluate | Universal Dependencies test sentences, 29 treebanks | CC BY-SA, CC BY or LGPL-LR |
| ntrex        | evaluate | News translated into 43 languages                   | CC BY-SA 4.0               |
| keycloak     | evaluate | Email templates of an identity server, 26 locales   | Apache-2.0                 |
| fastspell    | evaluate | Gold language labels of web sentences               | CC BY 4.0                  |

The Tatoeba export is a dated snapshot attached to this repository's release
`data-tatoeba-2026-12-29`, because Tatoeba publishes only its latest export.

FineWeb-2's languages are assigned by a model (GlotLID), and the language score filter
keeps texts that model is sure of. Its test table is therefore easier than real mail,
and it agrees with GlotLID's mistakes by construction. FineWeb-2 has no English; C4,
whose documents langdetect labelled English, gives the English web text.

A recipe with `drop_english = true` drops training texts of other labels that langid
reads as English: untranslated interface strings, and English paragraphs of web
documents of another language.

## Licence rules

- Non-commercial data is excluded, also for evaluation.
- Share-alike data only evaluates: it never trains a model this repository ships.
- The shipped model is trained on the permissive sources only. Their attributions
  are in [`crates/language-detector/NOTICE.md`](../crates/language-detector/NOTICE.md).

## Excluded

| Data                                                                | Why                                                |
| ------------------------------------------------------------------- | -------------------------------------------------- |
| Leipzig Corpora Collection                                          | CC BY-NC                                           |
| OpenLID-v2 and v3 training data                                     | Contains non-commercial sources                    |
| UD Greek-GDT, Italian-ISDT, Polish-PDB, Czech-FicTree, Turkish-IMST | CC BY-NC-SA; GUD, PUD, PUD, CAC and BOUN instead   |
| UD Hungarian-Szeged, Estonian-EDT, Basque-BDT, Ukrainian-IU         | CC BY-NC-SA; Ukrainian-ParlaMint instead, no other |
| FLORES+                                                             | Gated on Hugging Face: needs an account's token    |
| Common Voice Estonian                                               | No sentence collector file at the pinned commit    |
