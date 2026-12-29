# language-detector

Detects the language of short texts, such as email subjects and lines, in the 13
languages of Infomaniak's mail apps (da, de, el, en, es, fi, fr, it, nb, nl, pl,
pt, sv) and Norwegian Nynorsk, or tells that a text is in another language.

The embedded model is a linear model over 2^18 hashed character n-grams and words,
trained by the recipe `training/recipes/linear-18-clean.toml`: 3.9 MB, a median of
3.5 µs per text on one CPU thread, no dependencies.

```rust
use language_detector::{detect, Detection, Language};

assert_eq!(detect("Tak for dit hurtige svar, vi ses i morgen."), Some(Detection::Language(Language::Danish)));
```

Results and decisions are in [`docs/`](docs): the data and its licences in
[`docs/data.md`](docs/data.md), the evaluation in [`docs/results.md`](docs/results.md).

## Layout

| Path                       | What                                                                      |
| -------------------------- | ------------------------------------------------------------------------- |
| `crates/language-detector` | The library and its embedded model, `models/language.bin`                 |
| `tools`                    | Feature dumps for training, and comparisons with lingua, whatlang, langid |
| `training`                 | Pinned data sources, recipes, training and evaluation (Python, uv)        |
| `docs`                     | Results and decisions                                                     |

## Networks

`training/` can also train a character network and export it to ONNX. The tools run it
through ONNX Runtime, on CUDA (`network-cuda:NAME`) or the CPU (`network-cpu:NAME`).
The CUDA provider needs the CUDA 13 runtime, cuBLAS, cuRAND and cuDNN 9 on the library
path, for example from the `nvidia-*` Python wheels. No network ships: the linear model
is more accurate on the held-out texts and about 100 times faster
([`docs/results.md`](docs/results.md)).

## Reproducing

Requirements: Rust (the toolchain of `rust-toolchain.toml`), [uv](https://docs.astral.sh/uv/),
about 3 GB of disk for the data, 8 GB of memory, and for the networks an NVIDIA GPU with
CUDA 13. The Tatoeba snapshot is a release asset of this private repository:
downloading it needs `GITHUB_TOKEN` or a `gh` login with access to it.

```sh
cargo build --release -p language-detector-tools
cd training
uv run python sources.py                  # fetch and verify every pinned file
uv run python pipeline.py held-out        # write the development and test tables to out/sets/
uv run python pipeline.py train recipes/linear-18-clean.toml   # out/runs/linear-18-clean/
for table in out/sets/test/*.tsv; do      # predictions of the other detectors
  ../target/release/language-detector-tools predict own,lingua-22,langid,whatlang "$table" "out/predictions/$(basename "$table")"
done
uv run python report.py own lingua-22 langid run:linear-18-clean   # out/report.md
```

A run writes `model.bin` for a linear model, `model.onnx` for a character network, and
its predictions on every test table. `language-detector-tools predict model:NAME` reads
a `model.bin` as the crate does, `network-cuda:NAME` and `network-cpu:NAME` a
`model.onnx`, and `speed` times them. `models/language.bin` is the `model.bin` of
`linear-18-clean`.

The splits depend only on the pinned files, and each recipe fixes its seed. A GPU run
is reproducible up to the nondeterminism of CUDA kernels.

## Licence

The code and the embedded model are licensed under the Apache License 2.0
([`LICENSE`](LICENSE)). The model's training data keeps its own licences and
attributions, listed in [`NOTICE.md`](crates/language-detector/NOTICE.md); the Tatoeba
snapshot of the release is under CC BY 2.0 FR, by the Tatoeba contributors.
