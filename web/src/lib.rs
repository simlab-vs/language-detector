//! The language detector for the page in `page/`, as a WebAssembly module.
//!
//! Positions in a text are in UTF-16 code units, as JavaScript counts them.

use language_detector::{Detector, shares};
use wasm_bindgen::prelude::wasm_bindgen;

/// How a text is split into parts.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// A part is a line.
    Lines,
    /// A part is a sentence.
    Sentences,
}

impl From<Split> for language_detector::Split {
    fn from(split: Split) -> Self {
        match split {
            Split::Lines => Self::Lines,
            Split::Sentences => Self::Sentences,
        }
    }
}

/// Part of a text and its language.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// Position of the first code unit.
    pub start: usize,
    /// Position after the last code unit.
    pub end: usize,
    /// Tag of the language, or `other`; `None` iff the part is too short or has no letters.
    pub tag: Option<String>,
    /// Probability of the language, `None` iff `tag` is.
    pub probability: Option<f32>,
}

/// Share of a text in one language.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, Clone, PartialEq)]
pub struct Share {
    /// Tag of the language, or `other`.
    pub tag: String,
    /// Share of the characters of the detected parts, in (0, 1].
    pub fraction: f32,
}

/// Parts of a text and the shares of their languages.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, Clone, PartialEq)]
pub struct Analysis {
    /// Parts, in the order of the text.
    pub parts: Vec<Part>,
    /// Share of each language, largest first.
    pub shares: Vec<Share>,
}

/// Position in a text, in bytes and in UTF-16 code units.
struct Position<'text> {
    text: &'text str,
    bytes: usize,
    code_units: usize,
}

impl Position<'_> {
    /// Move to `bytes` and give the position in UTF-16 code units.
    ///
    /// # Preconditions
    ///
    /// `bytes` is not before the current position and is on a character boundary.
    fn advance(&mut self, bytes: usize) -> usize {
        self.code_units += self.text[self.bytes..bytes].encode_utf16().count();
        self.bytes = bytes;
        self.code_units
    }
}

/// Give the parts of `text` by `split`, and the share of each language.
#[wasm_bindgen]
pub fn analyse(text: &str, split: Split) -> Analysis {
    let found = Detector::embedded().parts(text, split.into());
    let mut position = Position { text, bytes: 0, code_units: 0 };
    let shares = shares(&found)
        .into_iter()
        .map(|share| Share { tag: share.detection.tag().to_owned(), fraction: share.fraction })
        .collect();
    let parts = found
        .into_iter()
        .map(|part| Part {
            start: position.advance(part.range.start),
            end: position.advance(part.range.end),
            tag: part.detection.map(|detection| detection.tag().to_owned()),
            probability: part.probability,
        })
        .collect();
    Analysis { parts, shares }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Give the parts of `text` as JavaScript cuts them out, with their tags.
    fn cut(text: &str, split: Split) -> Vec<(String, Option<String>)> {
        let code_units: Vec<u16> = text.encode_utf16().collect();
        let part_text = |part: &Part| String::from_utf16(&code_units[part.start..part.end]).expect("whole characters");
        analyse(text, split).parts.iter().map(|part| (part_text(part), part.tag.clone())).collect()
    }

    #[test]
    fn positions_are_in_utf16_code_units() {
        let lines = [
            ("🎉👩‍👩‍👧 Vielen Dank für Ihre schnelle Antwort 🎉", Some("de")),
            ("Η συνάντηση θα γίνει τη Δευτέρα το πρωί.", Some("el")),
            ("La re\u{301}union aura lieu lundi a\u{300} dix heures.", Some("fr")),
            ("🎉", None),
            ("The meeting takes place on Monday morning.", Some("en")),
        ];
        let text = lines.map(|(line, _)| line).join("\n\n");
        let expected = lines.map(|(line, tag)| (line.to_owned(), tag.map(str::to_owned)));
        assert_eq!(cut(&text, Split::Lines), expected);
        assert_eq!(cut(&text, Split::Sentences).len(), lines.len());
    }

    #[test]
    fn an_empty_text_has_no_parts_and_no_shares() {
        assert_eq!(analyse(" \n", Split::Lines), Analysis { parts: Vec::new(), shares: Vec::new() });
    }
}
