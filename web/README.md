# The page

`page/` is a web page that colours each line or sentence of a text by its language while
you type, and shows the share of each language. The detector runs in the browser as a
WebAssembly module, so the text stays there. It is published at
<https://simlab-vs.ch/language-detector/> on every push to `main` that passes the tests.

The colours need Chrome or Edge 123, Firefox 140, Safari 17.5, or a later version. In an
older browser, or with the forced colours of a high contrast mode, the text has no colours
and the list of the parts is open instead. The page reads the first 100,000 characters.

Requirements: the Rust toolchain of `rust-toolchain.toml`, and

```sh
cargo install wasm-bindgen-cli --version 0.2.131 --locked
```

or the same version from its
[releases](https://github.com/wasm-bindgen/wasm-bindgen/releases/tag/0.2.131).

Build the module into `page/detector/`, then serve `page/` with any static file server:

```sh
web/build.sh
python3 -m http.server --directory web/page   # http://localhost:8000
```

`src/lib.rs` wraps the library for JavaScript: it gives positions in UTF-16 code units.
The page holds no detection or splitting rules: `page/layer.js` shows the text again behind
the field, and colours ranges of it with the browser's highlights. As these do not change
the layout, the colours stay behind their words. Test the wrapper and the built page with:

```sh
cargo test -p language-detector-web
uvx playwright@1.66.0 install chromium firefox webkit
uv run web/page_test.py
```
