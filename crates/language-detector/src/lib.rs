//! Detect the language of short texts, such as email subjects and lines, in 13 European
//! languages and Norwegian Nynorsk, or tell that a text is in another language.
//!
//! The embedded model, `models/language.bin`, is a linear model over hashed character
//! n-grams and words; `training/` in the repository writes it. Its layout is in [`model`].
//!
//! ```
//! use language_detector::{detect, Detection, Language};
//!
//! assert_eq!(detect("Tak for dit hurtige svar, vi ses i morgen."), Some(Detection::Language(Language::Danish)));
//! assert_eq!(detect("Merci beaucoup"), Some(Detection::Language(Language::French)));
//! assert_eq!(detect("Hotel"), None);
//! ```
//!
//! [`detect`] gives an answer iff one class is probable enough ([`LEAST_PROBABILITY`]): some
//! short texts are the same in several languages. [`Detector::candidates`] gives the classes
//! such a text may be in.
//!
//! [`detect`] gives one class for the whole text. For a text that holds its message in
//! several languages, such as English and a local language, it is usually the language
//! with the most text. [`languages`] gives every language and its share of the text, and
//! [`Detector::parts`] the language of each line or sentence.

pub mod features;
pub mod model;
pub mod parts;
pub mod smoothing;

use std::sync::LazyLock;

pub use features::FeatureSpace;
pub use model::{FormatError, Model};
pub use parts::{Part, Share, Split, shares};
pub use smoothing::CHANGE_COST;

/// A language the model detects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Language {
    /// `da`.
    Danish,
    /// `de`.
    German,
    /// `el`.
    Greek,
    /// `en`.
    English,
    /// `es`.
    Spanish,
    /// `fi`.
    Finnish,
    /// `fr`.
    French,
    /// `it`.
    Italian,
    /// `nb`.
    NorwegianBokmal,
    /// `nl`.
    Dutch,
    /// `nn`.
    NorwegianNynorsk,
    /// `pl`.
    Polish,
    /// `pt`.
    Portuguese,
    /// `sv`.
    Swedish,
}

impl Language {
    /// Every language, in the order of their tags.
    pub const ALL: [Language; 14] = [
        Language::Danish,
        Language::German,
        Language::Greek,
        Language::English,
        Language::Spanish,
        Language::Finnish,
        Language::French,
        Language::Italian,
        Language::NorwegianBokmal,
        Language::Dutch,
        Language::NorwegianNynorsk,
        Language::Polish,
        Language::Portuguese,
        Language::Swedish,
    ];

    /// Give the ISO 639-1 code, lower case.
    pub fn tag(self) -> &'static str {
        match self {
            Language::Danish => "da",
            Language::German => "de",
            Language::Greek => "el",
            Language::English => "en",
            Language::Spanish => "es",
            Language::Finnish => "fi",
            Language::French => "fr",
            Language::Italian => "it",
            Language::NorwegianBokmal => "nb",
            Language::Dutch => "nl",
            Language::NorwegianNynorsk => "nn",
            Language::Polish => "pl",
            Language::Portuguese => "pt",
            Language::Swedish => "sv",
        }
    }

    /// Give the language of the ISO 639-1 code `tag`, lower case, `None` iff it is none of
    /// [`Language::ALL`].
    pub fn of_tag(tag: &str) -> Option<Language> {
        Language::ALL.into_iter().find(|language| language.tag() == tag)
    }
}

/// What [`detect`] finds in a text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Detection {
    /// One of [`Language::ALL`].
    Language(Language),
    /// Another language.
    Other,
}

impl Detection {
    /// Give the tag: the language's, or `other`.
    pub fn tag(self) -> &'static str {
        match self {
            Detection::Language(language) => language.tag(),
            Detection::Other => model::OTHER_TAG,
        }
    }

    /// Give the detection of `tag`, a language's or `other`; `None` iff it is neither.
    pub fn of_tag(tag: &str) -> Option<Detection> {
        if tag == model::OTHER_TAG { Some(Detection::Other) } else { Language::of_tag(tag).map(Detection::Language) }
    }

    /// Give the language, `None` iff another.
    pub fn language(self) -> Option<Language> {
        match self {
            Detection::Language(language) => Some(language),
            Detection::Other => None,
        }
    }
}

/// Least probability of a detection: a detection is more probable than not.
///
/// On held-out texts of 3 to 5, 6 to 8, 9 to 11 and 12 to 19 characters, 14, 11, 8 and 5 %
/// of the detections are wrong, and 28, 16, 8 and 4 % of the texts get none.
pub const LEAST_PROBABILITY: f32 = 0.5;

/// Probability that the classes of [`Detector::candidates`] reach together.
pub const CANDIDATES_PROBABILITY: f32 = 0.9;

/// How much less sure the model is of a short text than its scores say: those of a text of
/// `n` characters are divided by `1 + SHORTNESS / n`.
///
/// It makes the probabilities of development texts of fewer than 20 characters most likely.
const SHORTNESS: f32 = 2.8;

/// Give the words of `text` that are not URLs, host names starting with `www.`, email
/// addresses or codes, joined by single spaces: the text the model reads. `None` iff they
/// have no more letters than digits, such as an amount, a date or an account number.
///
/// A code is a word of ASCII characters with a letter and a digit, such as an identifier or
/// a line of base64.
pub fn cleaned(text: &str) -> Option<String> {
    let read = words(text).collect::<Vec<&str>>().join(" ");
    let letters = read.chars().filter(|character| character.is_alphabetic()).count();
    let digits = read.chars().filter(|character| character.is_numeric()).count();
    (letters > digits).then_some(read)
}

/// Give the words of `text` that [`cleaned`] keeps, in its order.
fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split_whitespace().filter(|word| !is_address_like(word) && !is_code(word))
}

/// True iff `word` is a URL, a host name starting with `www.` or an email address, whose
/// letters say nothing of the language.
fn is_address_like(word: &str) -> bool {
    word.contains("://") || word.contains('@') || word.get(..4).is_some_and(|start| start.eq_ignore_ascii_case("www."))
}

/// True iff `word` is ASCII and has a letter and a digit.
fn is_code(word: &str) -> bool {
    word.is_ascii()
        && word.bytes().any(|byte| byte.is_ascii_digit())
        && word.bytes().any(|byte| byte.is_ascii_alphabetic())
}

/// A detector: a model and the cleaning of [`cleaned`].
#[derive(Debug, Clone)]
pub struct Detector {
    model: Model,
}

/// The detector of the embedded model.
static EMBEDDED: LazyLock<Detector> = LazyLock::new(|| {
    let bytes = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/models/language.bin"));
    Detector::from_bytes(bytes).expect("models/language.bin is a model file")
});

impl Detector {
    /// Give the detector of the embedded model, reading it on the first call.
    pub fn embedded() -> &'static Detector {
        &EMBEDDED
    }

    /// Give the detector of the model file `bytes`.
    ///
    /// # Errors
    ///
    /// [`FormatError`] iff `bytes` is not a model file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Detector, FormatError> {
        Ok(Detector { model: Model::from_bytes(bytes)? })
    }

    /// Give the model.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Give the most probable class of `text`, `None` iff its probability is below
    /// [`LEAST_PROBABILITY`] or [`cleaned`] gives none.
    ///
    /// The probability is of the whole text. For a text in several languages, the class is
    /// usually the language with the most text, but may be another of them, or
    /// [`Detection::Other`] when no language has most of the text. [`Detector::languages`]
    /// gives every language, the one with the most text first.
    pub fn detect(&self, text: &str) -> Option<Detection> {
        Some(self.most_probable(text)?.0)
    }

    /// Give the detection of `text` and its probability, `None` iff [`Detector::detect`] is.
    fn most_probable(&self, text: &str) -> Option<(Detection, f32)> {
        let probabilities = self.probabilities(text)?;
        let best = highest(&probabilities);
        (probabilities[best] >= LEAST_PROBABILITY).then(|| (self.model.classes()[best], probabilities[best]))
    }

    /// Give the most probable classes of `text` with their probabilities, the fewest that
    /// together reach [`CANDIDATES_PROBABILITY`], most probable first. Empty iff [`cleaned`]
    /// gives none.
    pub fn candidates(&self, text: &str) -> Vec<(Detection, f32)> {
        let probabilities = self.probabilities(text).unwrap_or_default();
        let mut classes: Vec<(Detection, f32)> =
            self.model.classes().iter().copied().zip(probabilities.iter().copied()).collect();
        classes.sort_by(|one, other| other.1.total_cmp(&one.1));
        let mut reached = 0.0;
        classes
            .into_iter()
            .take_while(|(_, probability)| {
                let needed = reached < CANDIDATES_PROBABILITY;
                reached += probability;
                needed
            })
            .collect()
    }

    /// Give the probability of each class of [`Model::classes`] for `text`, in its order,
    /// summing to one: the softmax of the scores, less sure for short texts. `None` iff
    /// [`cleaned`] gives none.
    pub fn probabilities(&self, text: &str) -> Option<Vec<f32>> {
        let read = cleaned(text)?;
        let characters = read.chars().filter(|character| !character.is_whitespace()).count();
        let sureness = 1.0 / (1.0 + SHORTNESS / characters as f32);
        let scores = self.model.scores(&read)?;
        let highest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exponentials: Vec<f32> = scores.iter().map(|score| ((score - highest) * sureness).exp()).collect();
        let total: f32 = exponentials.iter().sum();
        Some(exponentials.iter().map(|value| value / total).collect())
    }
}

/// Give the index of the highest of `values`, the first of equal ones.
fn highest(values: &[f32]) -> usize {
    (0..values.len()).fold(0, |best, index| if values[index] > values[best] { index } else { best })
}

/// Give the language of `text` by the embedded model: [`Detector::detect`].
pub fn detect(text: &str) -> Option<Detection> {
    Detector::embedded().detect(text)
}

/// Give the languages of `text` by the embedded model: [`Detector::languages`].
pub fn languages(text: &str) -> Vec<Share> {
    Detector::embedded().languages(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_are_not_read() {
        assert_eq!(cleaned("https://example.com/a/very/long/path anna@example.com WWW.example.org"), None);
        assert_eq!(
            cleaned("Bonjour  https://example.com   à tous les amis").as_deref(),
            Some("Bonjour à tous les amis")
        );
    }

    #[test]
    fn codes_are_not_read_and_other_words_with_digits_are() {
        for line in [
            "VmllbGVuIERhbmsgZsO8ciBJaHJlIHNjaG5lbGxl",
            "=D0=91=D0=BE=D0=BB =D1=81=D0=BF=D0=B0",
            "9f86d081884c7d659a2f",
        ] {
            assert_eq!(cleaned(line), None, "{line}");
        }
        assert_eq!(cleaned("Zimmer A12 kostet 90 Franken").as_deref(), Some("Zimmer kostet 90 Franken"));
        assert_eq!(cleaned("2026年12月30日の会議の議題です").as_deref(), Some("2026年12月30日の会議の議題です"));
    }

    #[test]
    fn texts_with_no_more_letters_than_digits_are_not_read() {
        for text in ["", "?!", "CHF 1'250.00", "12.03.2026, 14:30", "Tel. +41 44 555 01 23", "IBAN CH93 0076 2011 6238"]
        {
            assert_eq!(cleaned(text), None, "{text}");
        }
        for text in ["a", "Merci", "30. Dezember 2026"] {
            assert_eq!(cleaned(text).as_deref(), Some(text));
        }
    }

    #[test]
    fn tags_round_trip_and_are_distinct() {
        for language in Language::ALL {
            assert_eq!(Language::of_tag(language.tag()), Some(language));
        }
        let mut tags: Vec<&str> = Language::ALL.iter().map(|language| language.tag()).collect();
        tags.dedup();
        assert_eq!(tags.len(), Language::ALL.len());
        assert!(tags.windows(2).all(|pair| pair[0] < pair[1]), "ALL is in the order of the tags");
        assert_eq!(Language::of_tag("ro"), None);
        assert_eq!(Detection::Other.tag(), "other");
        assert_eq!(Detection::Other.language(), None);
    }
}
