# language-detector

Detects the language of short texts, such as email subjects and lines, in 13 European
languages (da, de, el, en, es, fi, fr, it, nb, nl, pl, pt, sv) and Norwegian Nynorsk,
or tells that a text is in another language.

Try it in your browser: <https://simlab-vs.ch/language-detector/>

The embedded model is a linear model over 2^18 hashed character n-grams and words,
trained by the recipe `training/recipes/linear-18-clean.toml`. It has 3.9 MB and reads a
short text in a few microseconds on one CPU thread. The library has no dependencies and
needs Rust 1.85.

```rust
use language_detector::{detect, Detection, Language};

assert_eq!(detect("Tak for dit hurtige svar, vi ses i morgen."), Some(Detection::Language(Language::Danish)));
```

A text of any length gets a language if one is more probable than not. Some short texts
are the same in several languages, such as "Hotel": `detect` gives `None` for them, and
`Detector::candidates` the languages they may be in, with their probabilities.

Results and decisions are in [`docs/`](docs): the data and its licences in
[`docs/data.md`](docs/data.md), the evaluation in [`docs/results.md`](docs/results.md).

## Texts in several languages

Emails often hold their message in two or more languages, such as English and a local
language, or German, French and Italian in Switzerland. `detect` gives one answer for
the whole text, usually the language with the most text. `languages` gives the languages
of the lines and their shares of the text, largest first:

```rust
use language_detector::languages;

for share in languages("Die Sitzung findet am Montag statt.\nLa séance aura lieu lundi.") {
    println!("{}: {:.0} %", share.detection.tag(), 100.0 * share.fraction);
}
```

Its steps can also be used alone, for example to show the language of each line, or to
split by sentences instead:

```rust
use language_detector::{Detector, SURE_PROBABILITY, Split, shares};

let text = "Die Sitzung findet am Montag statt. La séance aura lieu lundi. Ok";
let mut parts = Detector::embedded().parts(text, Split::Sentences);
parts.retain(|part| part.probability >= Some(SURE_PROBABILITY));
let shares = shares(&parts);
```

1. `parts` splits the text by `Split::Lines` or `Split::Sentences` and detects the
   language of each part. A part has its byte range, its language, and the probability the
   model gives that language. A part has no language if none is probable enough.
   `part` does the same for a range of your own.
2. `shares` sums parts up.

`languages` splits by lines and counts only those whose language has a probability of at
least 99 %. It can be empty for a short text for which `detect` gives a language. Split by
sentences if a line can have several languages. How often each way is right is in
[`docs/results.md`](docs/results.md#texts-in-several-languages).

## Layout

| Path                       | What                                                                      |
| -------------------------- | ------------------------------------------------------------------------- |
| `crates/language-detector` | The library and its embedded model, `models/language.bin`                 |
| `tools`                    | Feature dumps for training, and comparisons with lingua, whatlang, langid |
| `training`                 | Pinned data sources, recipes, training and evaluation (Python, uv)        |
| `web`                      | The page that shows the language of each line or sentence as you type     |
| `docs`                     | Results and decisions                                                     |

## Networks

`training/` can also train a character network and export it to ONNX. The tools run it
through ONNX Runtime, on CUDA (`network-cuda:NAME`) or the CPU (`network-cpu:NAME`).
The CUDA provider needs the CUDA 13 runtime, cuBLAS, cuRAND and cuDNN 9 on the library
path, for example from the `nvidia-*` Python wheels. No network ships: the linear model
is more accurate on the held-out texts and much faster
([`docs/results.md`](docs/results.md)).

## Reproducing

Requirements: Rust (the toolchain of `rust-toolchain.toml`), [uv](https://docs.astral.sh/uv/),
about 3 GB of disk for the data, 8 GB of memory, and for the networks an NVIDIA GPU with
CUDA 13. The Tatoeba snapshot is a release asset of this repository.

```sh
cargo build --release -p language-detector-tools
cd training
uv run python sources.py                  # fetch and verify every pinned file
uv run python pipeline.py held-out        # write the development, test and mixed tables to out/sets/
uv run python pipeline.py train recipes/linear-18-clean.toml   # out/runs/linear-18-clean/
uv run python sureness.py out/runs/linear-18-clean/model.bin   # how honest its probabilities are: out/sureness.md
mkdir -p out/predictions
for table in out/sets/test/*.tsv; do      # predictions of the other detectors
  ../target/release/language-detector-tools predict own,lingua-22,langid,whatlang "$table" "out/predictions/$(basename "$table")"
done
uv run python report.py own lingua-22 langid whatlang   # out/report.md
uv run python everyday.py                 # greetings, days and other everyday words
uv run python mixed.py                    # languages of the parts of email-like texts: out/mixed.md
```

A run writes `model.bin` for a linear model, `model.onnx` for a character network, and
its predictions on every test table. `language-detector-tools predict model:NAME` reads
a `model.bin` as the crate does, `network-cuda:NAME` and `network-cpu:NAME` a
`model.onnx`, and `speed` times them. `models/language.bin` is the `model.bin` of
`linear-18-clean`, trained on texts whose codes, such as `A4`, were read. The crate now
skips them, so a new run gives a slightly different file.

The splits depend only on the pinned files, and each recipe fixes its seed. A GPU run
is reproducible up to the nondeterminism of CUDA kernels.

## Licence

The code and the embedded model are licensed under the Apache License 2.0
([`LICENSE`](LICENSE)). The model's training data keeps its own licences and
attributions, listed in [`NOTICE.md`](crates/language-detector/NOTICE.md); the Tatoeba
snapshot of the release is under CC BY 2.0 FR, by the Tatoeba contributors.
