//! The language of each line or sentence of a text, for texts in several languages, such as
//! English and a local language, or German, French and Italian.
//!
//! [`Detector::languages`] gives the languages of a text and their shares. Its steps can be
//! used alone: [`Split::ranges`] splits a text, [`Detector::part`] detects the language of a
//! range of it, [`Detector::smoothed`] chooses the languages of neighbouring parts together,
//! and [`shares`] sums the parts up.
//!
//! ```
//! use language_detector::{Detection, Detector, Language, Split, shares};
//!
//! let text = "Vielen Dank für Ihre schnelle Antwort.\nMerci beaucoup pour votre réponse.\nHotel";
//! let parts = Detector::embedded().parts(text, Split::Lines);
//! assert_eq!(&text[parts[1].range.clone()], "Merci beaucoup pour votre réponse.");
//! assert_eq!(parts[1].detection, Some(Detection::Language(Language::French)));
//! assert_eq!(parts[2].detection, None);
//! assert_eq!(shares(&parts).len(), 2);
//! ```

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::ops::Range;

use crate::{CHANGE_COST, Detection, Detector, words};

/// Characters that end a line: the mandatory breaks of the Unicode standard.
const LINE_ENDS: [char; 7] = ['\n', '\u{b}', '\u{c}', '\r', '\u{85}', '\u{2028}', '\u{2029}'];

/// Characters that end a sentence when white space follows them.
const SENTENCE_ENDS: [char; 4] = ['.', '!', '?', '…'];

/// Characters that may stand between the end of a sentence and the white space after it.
const CLOSING: [char; 12] = ['"', '\'', '”', '’', '“', '‘', '»', '«', '›', '‹', ')', ']'];

/// How a text is split into parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Split {
    /// A part is a line, ended by any of the line breaks of the Unicode standard.
    Lines,
    /// A part is a sentence. A sentence ends at the end of its line, or before white space
    /// that follows `.`, `!`, `?` or `…` and any closing quotes and brackets. It also ends
    /// after an abbreviation, as in "z. B.", but not at the Greek question mark `;`, which
    /// is a semicolon in other languages.
    Sentences,
}

impl Split {
    /// Give the byte ranges of the parts of `text`, in its order.
    ///
    /// The ranges are disjoint, not empty, and start and end with a character that is not
    /// white space. Every such character of `text` is in one of them.
    pub fn ranges(self, text: &str) -> Vec<Range<usize>> {
        let mut ranges = Vec::new();
        let mut start = 0;
        let mut ended = false;
        for (index, character) in text.char_indices() {
            if LINE_ENDS.contains(&character) || (self == Split::Sentences && ended && character.is_whitespace()) {
                ranges.extend(trimmed(text, start..index));
                start = index;
            }
            ended = SENTENCE_ENDS.contains(&character) || (ended && CLOSING.contains(&character));
        }
        ranges.extend(trimmed(text, start..text.len()));
        ranges
    }
}

/// Give `range` of `text` without the white space at its ends, `None` iff nothing is left.
fn trimmed(text: &str, range: Range<usize>) -> Option<Range<usize>> {
    let part = text[range.clone()].trim_start();
    let start = range.end - part.len();
    let end = start + part.trim_end().len();
    (start < end).then_some(start..end)
}

/// Part of a text and its language.
///
/// # Invariants
///
/// `probability` is `None` iff `detection` is, and `probabilities` is `None` only if
/// `detection` is.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// Byte range in the text.
    pub range: Range<usize>,
    /// Language: of the part alone, [`Detector::detect`], or chosen with its neighbours',
    /// [`Detector::smoothed`]. `None` iff the part alone has none, for
    /// example because it could be in several languages: [`Detector::candidates`] gives them.
    pub detection: Option<Detection>,
    /// Probability of `detection` for the part alone, in [0, 1].
    pub probability: Option<f32>,
    /// [`Detector::probabilities`] of the part alone.
    pub probabilities: Option<Vec<f32>>,
    /// Characters, white space left out, of the words that [`crate::cleaned`] keeps.
    pub characters: usize,
}

/// Share of a text's characters in one detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Share {
    /// Detection.
    pub detection: Detection,
    /// Sum of [`Part::characters`] of the parts of `detection`.
    pub characters: usize,
    /// `characters` over the characters of every part with a detection, in (0, 1].
    pub fraction: f32,
}

impl Detector {
    /// Give the languages of `text` and their shares, largest first: the [`shares`] of its
    /// lines, their detections chosen together at [`CHANGE_COST`].
    ///
    /// Of a line in several languages only one is given.
    pub fn languages(&self, text: &str) -> Vec<Share> {
        shares(&self.smoothed(self.parts(text, Split::Lines), CHANGE_COST))
    }

    /// Give the parts of `text` by `split` with their languages, in the order of the text.
    ///
    /// Parts without a detection are included.
    pub fn parts(&self, text: &str, split: Split) -> Vec<Part> {
        split.ranges(text).into_iter().map(|range| self.part(text, range)).collect()
    }

    /// Give the part of `text` at the byte range `range` with its language.
    ///
    /// # Panics
    ///
    /// Iff `range` is not a range of `text` that starts and ends at character boundaries.
    pub fn part(&self, text: &str, range: Range<usize>) -> Part {
        let part = &text[range.clone()];
        let probabilities = self.probabilities(part);
        let (detection, probability) = probabilities.as_deref().and_then(|found| self.most_probable(found)).unzip();
        let characters = words(part).map(|word| word.chars().count()).sum();
        Part { range, detection, probability, probabilities, characters }
    }
}

/// Give the share of each detection of `parts`, largest first, equal shares in the order of
/// [`Detection`].
///
/// Parts without a detection are left out. The fractions sum to one iff a part has a
/// detection.
pub fn shares(parts: &[Part]) -> Vec<Share> {
    let mut totals: BTreeMap<Detection, usize> = BTreeMap::new();
    for part in parts {
        if let Some(detection) = part.detection {
            *totals.entry(detection).or_default() += part.characters;
        }
    }
    let all: usize = totals.values().sum();
    let mut shares: Vec<Share> = totals
        .into_iter()
        .map(|(detection, characters)| Share { detection, characters, fraction: characters as f32 / all as f32 })
        .collect();
    shares.sort_by_key(|share| Reverse(share.characters));
    shares
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Language;

    fn split(split: Split, text: &str) -> Vec<&str> {
        split.ranges(text).into_iter().map(|range| &text[range]).collect()
    }

    #[test]
    fn lines_end_at_line_breaks_only() {
        assert_eq!(split(Split::Lines, "  Eins. Zwei!\r\n\n\u{a0}\nDrei "), ["Eins. Zwei!", "Drei"]);
        for line_end in LINE_ENDS {
            for strategy in [Split::Lines, Split::Sentences] {
                assert_eq!(split(strategy, &format!("eins{line_end}zwei")), ["eins", "zwei"], "{line_end:?}");
            }
        }
    }

    #[test]
    fn sentences_end_at_line_breaks_and_final_punctuation() {
        assert_eq!(
            split(Split::Sentences, "Eins. Zwei! Er sagt: «Drei?» Vier …\nfünf\r\nsechs 7.5"),
            ["Eins.", "Zwei!", "Er sagt: «Drei?»", "Vier …", "fünf", "sechs 7.5"]
        );
        for quoted in ["„Drei.“", "‚Drei.‘", "“Three.”", "‘Three.’", "»Drei.«", "›Drei.‹", "(Drei.)"]
        {
            assert_eq!(split(Split::Sentences, &format!("{quoted} Vier")).last(), Some(&"Vier"), "{quoted}");
        }
    }

    #[test]
    fn ranges_are_ordered_disjoint_trimmed_and_cover_all_but_white_space() {
        let pieces = ["a", "é", "。", ".", "!", "»", " ", "\u{a0}", "\n", "\r", "\u{200b}", "👍🏽"];
        for number in 0..pieces.len().pow(4) {
            let text: String = (0..4).map(|place| pieces[number / pieces.len().pow(place) % pieces.len()]).collect();
            for strategy in [Split::Lines, Split::Sentences] {
                let ranges = strategy.ranges(&text);
                assert!(ranges.windows(2).all(|pair| pair[0].end <= pair[1].start), "{text:?}");
                let parts: Vec<&str> = ranges.into_iter().map(|range| &text[range]).collect();
                assert!(parts.iter().all(|part| !part.is_empty() && part.trim() == *part), "{text:?}");
                assert_eq!(visible(&parts.concat()), visible(&text), "{text:?}");
            }
        }
    }

    fn visible(text: &str) -> String {
        text.chars().filter(|character| !character.is_whitespace()).collect()
    }

    #[test]
    fn shares_are_largest_first_leave_out_undetected_parts_and_sum_to_one() {
        let part =
            |detection, characters| Part { range: 0..1, detection, probability: None, probabilities: None, characters };
        let german = Detection::Language(Language::German);
        let parts = [
            part(Some(Detection::Other), 10),
            part(Some(german), 30),
            part(None, 50),
            part(Some(Detection::Other), 30),
        ];
        let found = shares(&parts);
        let counts: Vec<(Detection, usize)> = found.iter().map(|share| (share.detection, share.characters)).collect();
        assert_eq!(counts, [(Detection::Other, 40), (german, 30)]);
        assert!((found.iter().map(|share| share.fraction).sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(shares(&[part(None, 50)]), []);
    }
}
