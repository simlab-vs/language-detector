//! The languages of a text by segment, for texts that hold a message in several languages,
//! such as English and a local language, or German, French and Italian.
//!
//! A segment is a line, or a sentence of a line of at least [`LONG_LINE`] characters.
//! Segments that [`Detector::detect`] gives no answer for are left out. Each segment's
//! detection is chosen with its neighbours': a change of detection between neighbouring
//! segments costs [`SWITCH_PENALTY`], so that a short segment whose language is uncertain
//! takes its neighbours'. Neighbouring segments of the same detection are merged.
//!
//! ```
//! use language_detector::{languages, Detection, Language};
//!
//! let found = languages("Vielen Dank für Ihre schnelle Antwort.\nMerci beaucoup pour votre réponse rapide.");
//! let detections: Vec<Detection> = found.shares.iter().map(|share| share.detection).collect();
//! assert_eq!(detections.len(), 2);
//! assert!(detections.contains(&Detection::Language(Language::German)));
//! assert!(detections.contains(&Detection::Language(Language::French)));
//! ```

use std::ops::Range;

use crate::{Detection, Detector, cleaned};

/// Fewest characters, white space left out, of a line that is split into sentences.
pub const LONG_LINE: usize = 80;

/// Cost of a change of detection between neighbouring segments, in natural logarithm of
/// probability.
///
/// The detections of a text's segments are those whose sum of log-probabilities, less this
/// cost per change, is the highest.
pub const SWITCH_PENALTY: f32 = 3.0;

/// Characters that end a sentence when white space follows them.
const SENTENCE_ENDS: [char; 4] = ['.', '!', '?', '…'];

/// Characters that may stand between the end of a sentence and the white space after it.
const CLOSING: [char; 8] = ['"', '\'', '”', '’', '»', '«', ')', ']'];

/// Part of a text in one language: one segment, or neighbouring segments of the same
/// detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// Byte range in the text, from the start of the first segment to the end of the last,
    /// white space around them left out.
    pub range: Range<usize>,
    /// Detection chosen for the segments, with their neighbours' as [`SWITCH_PENALTY`] says.
    pub detection: Detection,
    /// Characters, white space left out, the model read in the segments: their words that
    /// are not URLs, host names or email addresses.
    pub characters: usize,
}

/// Share of a text's characters in one detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Share {
    /// Detection.
    pub detection: Detection,
    /// Sum of [`Segment::characters`] of the segments of `detection`.
    pub characters: usize,
    /// `characters` over the characters of every segment, in (0, 1].
    pub fraction: f32,
}

/// Languages of a text by segment.
///
/// # Invariants
///
/// - The ranges of `segments` are disjoint and in the order of the text, and neighbouring
///   segments have different detections.
/// - `shares` has one share per detection of `segments`, and its fractions sum to one iff
///   it is not empty.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Languages {
    /// Segments, in the order of the text.
    pub segments: Vec<Segment>,
    /// Share of each detection, largest first, equal shares in the order of [`Detection`].
    pub shares: Vec<Share>,
}

impl Languages {
    /// Give the detection with the most characters, `None` iff no segment is detected.
    pub fn dominant(&self) -> Option<Detection> {
        self.shares.first().map(|share| share.detection)
    }
}

impl Detector {
    /// Give the languages of `text` by segment.
    ///
    /// Unlike [`Detector::detect`], which gives one class for the whole text, it tells every
    /// language of a text whose parts are in different languages.
    pub fn languages(&self, text: &str) -> Languages {
        let mut read: Vec<Read> = Vec::new();
        for range in pieces(text) {
            let Some(words) = cleaned(&text[range.clone()]) else { continue };
            let Some(scores) = self.model.scores(&words) else { continue };
            let characters = words.chars().filter(|character| !character.is_whitespace()).count();
            read.push(Read { range, characters, log_probabilities: log_probabilities(&scores) });
        }
        let mut segments: Vec<Segment> = Vec::new();
        for (piece, class) in read.iter().zip(classes(&read)) {
            let detection = self.model.classes()[class];
            match segments.last_mut() {
                Some(last) if last.detection == detection => {
                    last.range.end = piece.range.end;
                    last.characters += piece.characters;
                }
                _ => segments.push(Segment { range: piece.range.clone(), detection, characters: piece.characters }),
            }
        }
        let shares = shares(&segments);
        Languages { segments, shares }
    }
}

/// A segment the model read.
struct Read {
    /// Byte range in the text.
    range: Range<usize>,
    /// Characters, white space left out, the model read.
    characters: usize,
    /// Natural logarithm of the probability of each class of [`crate::Model::classes`], in
    /// its order.
    log_probabilities: Vec<f32>,
}

/// Give the natural logarithm of the softmax of `scores`, in their order.
fn log_probabilities(scores: &[f32]) -> Vec<f32> {
    let highest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let logarithm = scores.iter().map(|score| (score - highest).exp()).sum::<f32>().ln();
    scores.iter().map(|score| score - highest - logarithm).collect()
}

/// Give the index of the class with the lowest of `costs`, the first of equal ones.
fn cheapest(costs: &[f32]) -> usize {
    (0..costs.len()).fold(0, |best, class| if costs[class] < costs[best] { class } else { best })
}

/// Give the class of each of `read`, in its order: the sequence of classes with the highest
/// sum of log-probabilities less [`SWITCH_PENALTY`] per change between neighbours.
///
/// # Preconditions
///
/// Every segment has the same number of classes, at least one.
fn classes(read: &[Read]) -> Vec<usize> {
    let Some(first) = read.first() else { return Vec::new() };
    let mut costs: Vec<f32> = first.log_probabilities.iter().map(|value| -value).collect();
    let mut previous: Vec<Vec<usize>> = Vec::with_capacity(read.len() - 1);
    for piece in &read[1..] {
        let best = cheapest(&costs);
        let switched = costs[best] + SWITCH_PENALTY;
        let from: Vec<usize> =
            (0..costs.len()).map(|class| if costs[class] <= switched { class } else { best }).collect();
        costs = costs.iter().zip(&piece.log_probabilities).map(|(cost, value)| cost.min(switched) - value).collect();
        previous.push(from);
    }
    let mut class = cheapest(&costs);
    let mut found = vec![class];
    for from in previous.iter().rev() {
        class = from[class];
        found.push(class);
    }
    found.reverse();
    found
}

/// Give the languages of `text` by segment by the embedded model: [`Detector::languages`].
pub fn languages(text: &str) -> Languages {
    Detector::embedded().languages(text)
}

/// Give the share of each detection of `segments`, largest first, equal shares in the order
/// of [`Detection`].
fn shares(segments: &[Segment]) -> Vec<Share> {
    let mut totals: Vec<(Detection, usize)> = Vec::new();
    for segment in segments {
        match totals.iter_mut().find(|(detection, _)| *detection == segment.detection) {
            Some((_, characters)) => *characters += segment.characters,
            None => totals.push((segment.detection, segment.characters)),
        }
    }
    totals.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
    let all: usize = totals.iter().map(|(_, characters)| characters).sum();
    totals
        .into_iter()
        .map(|(detection, characters)| Share { detection, characters, fraction: characters as f32 / all as f32 })
        .collect()
}

/// Give the byte ranges of the segments of `text` in its order, white space around them
/// left out, none empty: its lines, a line of at least [`LONG_LINE`] characters split into
/// sentences.
fn pieces(text: &str) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    for line in text.split('\n') {
        let characters = line.chars().filter(|character| !character.is_whitespace()).count();
        if characters >= LONG_LINE {
            ranges.extend(sentences(line).into_iter().map(|range| start + range.start..start + range.end));
        } else {
            ranges.extend(trimmed(text, start..start + line.len()));
        }
        start += line.len() + 1;
    }
    ranges
}

/// Give the byte ranges of the sentences of `line` in its order, white space around them
/// left out, none empty. A sentence ends at an end of [`SENTENCE_ENDS`], followed by any
/// of [`CLOSING`], before white space.
fn sentences(line: &str) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    let mut ended = false;
    for (index, character) in line.char_indices() {
        if character.is_whitespace() && ended {
            ranges.extend(trimmed(line, start..index));
            start = index;
        }
        ended = SENTENCE_ENDS.contains(&character) || (ended && CLOSING.contains(&character));
    }
    ranges.extend(trimmed(line, start..line.len()));
    ranges
}

/// Give `range` of `text` without the white space at its ends, `None` iff nothing is left.
fn trimmed(text: &str, range: Range<usize>) -> Option<Range<usize>> {
    let part = &text[range.clone()];
    let start = range.start + (part.len() - part.trim_start().len());
    let end = range.end - (part.len() - part.trim_end().len());
    (start < end).then_some(start..end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(text: &str) -> Vec<&str> {
        pieces(text).into_iter().map(|range| &text[range]).collect()
    }

    #[test]
    fn short_lines_are_segments_and_long_lines_are_split_into_sentences() {
        let long =
            "Dies ist der erste Satz der langen Zeile, mit genug Wörtern. Und hier \"steht\" der zweite Satz! Dritter?";
        let text = format!("  Kurze Zeile. Noch ein Satz.\r\n\n{long}\nz.B. kurz");
        assert_eq!(
            parts(&text),
            [
                "Kurze Zeile. Noch ein Satz.",
                "Dies ist der erste Satz der langen Zeile, mit genug Wörtern.",
                "Und hier \"steht\" der zweite Satz!",
                "Dritter?",
                "z.B. kurz",
            ]
        );
    }

    #[test]
    fn closing_quotes_stay_with_their_sentence() {
        let line = "Er sagte: «Wir kommen morgen um zehn Uhr zu Ihnen.» Danach fahren wir alle zusammen weiter.";
        let found: Vec<&str> = sentences(line).into_iter().map(|range| &line[range]).collect();
        assert_eq!(
            found,
            ["Er sagte: «Wir kommen morgen um zehn Uhr zu Ihnen.»", "Danach fahren wir alle zusammen weiter."]
        );
    }

    #[test]
    fn blank_text_has_no_segments() {
        assert!(pieces(" \n\t\n").is_empty());
        assert_eq!(languages(" \n\n "), Languages::default());
    }

    fn read(probabilities: [f32; 2]) -> Read {
        Read { range: 0..1, characters: 1, log_probabilities: probabilities.map(f32::ln).to_vec() }
    }

    #[test]
    fn an_uncertain_segment_takes_its_neighbours_class_and_a_certain_one_keeps_its_own() {
        let strong = read([0.99, 0.01]);
        assert_eq!(classes(&[read([0.99, 0.01]), read([0.3, 0.7]), read([0.99, 0.01])]), [0, 0, 0]);
        assert_eq!(classes(&[strong, read([0.001, 0.999]), read([0.99, 0.01])]), [0, 1, 0]);
        assert_eq!(classes(&[read([0.99, 0.01]), read([0.01, 0.99]), read([0.01, 0.99])]), [0, 1, 1]);
        assert_eq!(classes(&[read([0.3, 0.7])]), [1]);
        assert!(classes(&[]).is_empty());
    }

    #[test]
    fn log_probabilities_are_of_the_softmax() {
        let found = log_probabilities(&[1.0, 2.0, 3.0]);
        assert!((found.iter().map(|value| value.exp()).sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((found[2] - found[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn shares_are_largest_first_and_sum_to_one() {
        let segment = |detection, characters| Segment { range: 0..1, detection, characters };
        let german = Detection::Language(crate::Language::German);
        let found = shares(&[segment(Detection::Other, 10), segment(german, 30), segment(Detection::Other, 30)]);
        assert_eq!(
            found.iter().map(|share| (share.detection, share.characters)).collect::<Vec<_>>(),
            [(Detection::Other, 40), (german, 30)]
        );
        assert!((found.iter().map(|share| share.fraction).sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
