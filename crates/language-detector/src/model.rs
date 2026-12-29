//! The model file: a linear model over the features of a [`FeatureSpace`].
//!
//! Layout, little endian:
//!
//! | Bytes         | What                                                                 |
//! | ------------- | -------------------------------------------------------------------- |
//! | 4             | magic `LDM1`                                                         |
//! | 1             | bits of a feature index                                              |
//! | 1             | longest character n-gram                                             |
//! | 1             | flags: bit 0 set iff whole words are features                        |
//! | 1             | number of classes `C`                                                |
//! | `8 C`         | class tags, ASCII, padded with zero bytes                            |
//! | `4 (1 + C)`   | `f32` weight scale, then the `f32` intercept of each class           |
//! | `C << bits`   | `i8` weights, feature by feature, the classes in order               |
//!
//! A score is the sum of the weights of a text's features times the scale, divided by the
//! square root of the number of features, plus the intercept.

use std::fmt;

use crate::Detection;
use crate::features::FeatureSpace;

/// Magic bytes a model file starts with.
const MAGIC: &[u8; 4] = b"LDM1";

/// Bytes of a class tag.
const TAG_BYTES: usize = 8;

/// Tag of the class of languages other than [`Language::ALL`](crate::Language::ALL).
pub const OTHER_TAG: &str = "other";

/// Why bytes are not a model file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    /// The bytes do not start with the magic `LDM1`.
    Magic,
    /// The bytes end before the header does.
    Truncated,
    /// The feature space of the header is out of range.
    FeatureSpace {
        /// Bits of a feature index.
        bits: u8,
        /// Longest character n-gram.
        longest_ngram: u8,
    },
    /// The header has fewer than two classes.
    Classes(u8),
    /// A class tag is neither a language of [`Language::ALL`](crate::Language::ALL) nor `other`, or is repeated.
    Tag(String),
    /// The weights do not have one byte per class and feature.
    Weights {
        /// Bytes the header implies.
        expected: usize,
        /// Bytes after the header.
        found: usize,
    },
}

impl fmt::Display for FormatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::Magic => write!(formatter, "not a model file: the magic is not LDM1"),
            FormatError::Truncated => write!(formatter, "the model file ends inside its header"),
            FormatError::FeatureSpace { bits, longest_ngram } => {
                write!(formatter, "unsupported feature space: {bits} bits, n-grams up to {longest_ngram}")
            }
            FormatError::Classes(count) => write!(formatter, "{count} classes, at least two are needed"),
            FormatError::Tag(tag) => write!(formatter, "class tag {tag:?} is unknown or repeated"),
            FormatError::Weights { expected, found } => {
                write!(formatter, "{found} bytes of weights where {expected} are needed")
            }
        }
    }
}

impl std::error::Error for FormatError {}

/// A linear model over the features of a [`FeatureSpace`].
///
/// :invariant: `intercepts` and `classes` have one entry per class, `weights` one per
/// class and feature of `space`, and `classes` are distinct.
#[derive(Debug, Clone)]
pub struct Model {
    space: FeatureSpace,
    classes: Vec<Detection>,
    scale: f32,
    intercepts: Vec<f32>,
    /// Weights, indexed by `feature * classes.len() + class`.
    weights: Vec<i8>,
}

impl Model {
    /// Read a model file.
    ///
    /// # Errors
    ///
    /// [`FormatError`] iff `bytes` is not a model file of the layout of this module.
    pub fn from_bytes(bytes: &[u8]) -> Result<Model, FormatError> {
        let header = bytes.get(..8).ok_or(FormatError::Truncated)?;
        if &header[..4] != MAGIC {
            return Err(FormatError::Magic);
        }
        let (bits, longest_ngram, flags, count) = (header[4], header[5], header[6], header[7]);
        let space = FeatureSpace::new(bits, longest_ngram, flags & 1 == 1)
            .ok_or(FormatError::FeatureSpace { bits, longest_ngram })?;
        if count < 2 {
            return Err(FormatError::Classes(count));
        }
        let count = usize::from(count);
        let tags_end = 8 + TAG_BYTES * count;
        let floats_end = tags_end + 4 * (1 + count);
        let tags = bytes.get(8..tags_end).ok_or(FormatError::Truncated)?;
        let floats = bytes.get(tags_end..floats_end).ok_or(FormatError::Truncated)?;
        let classes = classes(tags)?;
        let float = |at: usize| f32::from_le_bytes(floats[4 * at..4 * at + 4].try_into().expect("four bytes"));
        let weights = &bytes[floats_end..];
        let expected = count * space.size();
        if weights.len() != expected {
            return Err(FormatError::Weights { expected, found: weights.len() });
        }
        Ok(Model {
            space,
            classes,
            scale: float(0),
            intercepts: (1..=count).map(float).collect(),
            weights: weights.iter().map(|&byte| byte as i8).collect(),
        })
    }

    /// Give the feature space.
    pub fn space(&self) -> FeatureSpace {
        self.space
    }

    /// Give the classes, in the order of [`Model::scores`].
    pub fn classes(&self) -> &[Detection] {
        &self.classes
    }

    /// Give the score of each class for `text`, in the order of [`Model::classes`], `None`
    /// iff the text has no features.
    pub fn scores(&self, text: &str) -> Option<Vec<f32>> {
        let classes = self.classes.len();
        let mut sums = vec![0i64; classes];
        let mut count = 0u32;
        self.space.features(text, |feature| {
            count += 1;
            for (sum, &weight) in sums.iter_mut().zip(&self.weights[feature * classes..(feature + 1) * classes]) {
                *sum += i64::from(weight);
            }
        });
        if count == 0 {
            return None;
        }
        let factor = self.scale / (count as f32).sqrt();
        Some(sums.iter().zip(&self.intercepts).map(|(&sum, &intercept)| sum as f32 * factor + intercept).collect())
    }
}

/// Give the classes of the tags of a model file.
///
/// # Errors
///
/// [`FormatError::Tag`] iff a tag is unknown or repeated.
fn classes(tags: &[u8]) -> Result<Vec<Detection>, FormatError> {
    let mut classes = Vec::new();
    for raw in tags.chunks(TAG_BYTES) {
        let tag = String::from_utf8_lossy(raw).trim_end_matches('\0').to_owned();
        let class = Detection::of_tag(&tag).ok_or_else(|| FormatError::Tag(tag.clone()))?;
        if classes.contains(&class) {
            return Err(FormatError::Tag(tag));
        }
        classes.push(class);
    }
    Ok(classes)
}

/// Give the bytes of a model file.
///
/// :precondition: `classes` are distinct, `intercepts` has one entry per class and
/// `weights` one per class and feature of `space`, feature by feature.
pub fn to_bytes(space: FeatureSpace, classes: &[Detection], scale: f32, intercepts: &[f32], weights: &[i8]) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend([space.bits(), space.longest_ngram(), u8::from(space.words()), classes.len() as u8]);
    for class in classes {
        let mut tag = [0u8; TAG_BYTES];
        let text = class.tag().as_bytes();
        tag[..text.len()].copy_from_slice(text);
        out.extend(tag);
    }
    out.extend(scale.to_le_bytes());
    for intercept in intercepts {
        out.extend(intercept.to_le_bytes());
    }
    out.extend(weights.iter().map(|&weight| weight as u8));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Language;

    fn tiny() -> (FeatureSpace, Vec<Detection>) {
        let space = FeatureSpace::new(2, 1, false).expect("a valid space");
        (space, vec![Detection::Language(Language::Danish), Detection::Other])
    }

    #[test]
    fn a_written_model_reads_back_and_scores_its_features() {
        let (space, classes) = tiny();
        let weights = [1, -1, 1, -1, 1, -1, 1, -1];
        let model = Model::from_bytes(&to_bytes(space, &classes, 0.5, &[0.25, -0.25], &weights)).expect("a model");
        assert_eq!(model.space(), space);
        assert_eq!(model.classes(), classes.as_slice());
        let scores = model.scores("ab").expect("two features");
        let expected = 2.0 * 0.5 / 2f32.sqrt();
        assert!((scores[0] - (expected + 0.25)).abs() < 1e-6, "{scores:?}");
        assert!((scores[1] - (-expected - 0.25)).abs() < 1e-6, "{scores:?}");
        assert_eq!(model.scores("123"), None);
    }

    #[test]
    fn malformed_files_are_errors() {
        let (space, classes) = tiny();
        let good = to_bytes(space, &classes, 1.0, &[0.0, 0.0], &[0; 8]);
        assert_eq!(Model::from_bytes(b"LDM").unwrap_err(), FormatError::Truncated);
        assert_eq!(Model::from_bytes(b"XXXX\x02\x01\x00\x02").unwrap_err(), FormatError::Magic);
        assert_eq!(
            Model::from_bytes(&good[..good.len() - 1]).unwrap_err(),
            FormatError::Weights { expected: 8, found: 7 }
        );
        let mut bits = good.clone();
        bits[4] = 30;
        assert_eq!(Model::from_bytes(&bits).unwrap_err(), FormatError::FeatureSpace { bits: 30, longest_ngram: 1 });
        let mut unknown = good.clone();
        unknown[8..10].copy_from_slice(b"xx");
        assert_eq!(Model::from_bytes(&unknown).unwrap_err(), FormatError::Tag("xx".to_owned()));
        let repeated = to_bytes(space, &[Detection::Other, Detection::Other], 1.0, &[0.0, 0.0], &[0; 8]);
        assert_eq!(Model::from_bytes(&repeated).unwrap_err(), FormatError::Tag("other".to_owned()));
    }
}
