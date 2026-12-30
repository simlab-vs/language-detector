# The page

`page/` is a web page that colours each line or sentence of a text by its language while
you type, and shows the share of each language. The detector runs in the browser as a
WebAssembly module, so the text stays there. It is published at
<https://simlab-vs.github.io/language-detector/> on every push to `main`.

Requirements: the Rust toolchain of `rust-toolchain.toml`, and

```sh
cargo install wasm-bindgen-cli --version 0.2.131 --locked
```

Build the module into `page/detector/`, then serve `page/` with any static file server:

```sh
web/build.sh
python3 -m http.server --directory web/page   # http://localhost:8000
```

`src/lib.rs` wraps the library for JavaScript: it gives positions in UTF-16 code units.
The page holds no detection or splitting rules. Test the wrapper and the built page with:

```sh
cargo test -p language-detector-web
uv run --with playwright==1.66.0 playwright install chromium
uv run web/page_test.py
```
