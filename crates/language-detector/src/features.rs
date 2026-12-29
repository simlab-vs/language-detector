//! The features of a text: hashed character n-grams of its words and the words themselves.

/// Longest character n-gram a [`FeatureSpace`] may have.
pub const LONGEST_SUPPORTED_NGRAM: u8 = 8;

/// Most bits a [`FeatureSpace`] index may have.
pub const MOST_FEATURE_BITS: u8 = 24;

/// Which features a text has and how they are hashed to indices.
///
/// A word is a run of alphabetic characters in lower case. Its features are each of its
/// n-grams of one to `longest_ngram` characters once it is put between two spaces (the
/// spaces alone left out) and, iff `words`, the word itself.
///
/// :invariant: `1 <= bits <= MOST_FEATURE_BITS` and
/// `1 <= longest_ngram <= LONGEST_SUPPORTED_NGRAM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FeatureSpace {
    bits: u8,
    longest_ngram: u8,
    words: bool,
}

impl FeatureSpace {
    /// Give the space of `1 << bits` indices, `None` iff `bits` or `longest_ngram` is out
    /// of range.
    pub fn new(bits: u8, longest_ngram: u8, words: bool) -> Option<FeatureSpace> {
        let valid = (1..=MOST_FEATURE_BITS).contains(&bits) && (1..=LONGEST_SUPPORTED_NGRAM).contains(&longest_ngram);
        valid.then_some(FeatureSpace { bits, longest_ngram, words })
    }

    /// Give the number of bits of an index.
    pub fn bits(self) -> u8 {
        self.bits
    }

    /// Give the longest character n-gram that is a feature.
    pub fn longest_ngram(self) -> u8 {
        self.longest_ngram
    }

    /// True iff each whole word is a feature.
    pub fn words(self) -> bool {
        self.words
    }

    /// Give the number of indices: every index is below it.
    pub fn size(self) -> usize {
        1 << self.bits
    }

    /// Call `each` with the index of every feature of `text`, in the order of the text.
    pub fn features(self, text: &str, mut each: impl FnMut(usize)) {
        let mut ngrams = Ngrams { space: self, recent: [0; LONGEST_SUPPORTED_NGRAM as usize], length: 0 };
        let mut word = None;
        for character in text.chars().chain([' ']) {
            if character.is_alphabetic() {
                let hash = word.get_or_insert_with(|| {
                    ngrams.start(&mut each);
                    WORD_SEED
                });
                for lower in character.to_lowercase() {
                    *hash = mix(*hash, u32::from(lower));
                    ngrams.push(u32::from(lower), &mut each);
                }
            } else if let Some(hash) = word.take() {
                ngrams.push(u32::from(' '), &mut each);
                if self.words {
                    each(self.index(hash));
                }
            }
        }
    }

    /// Give the index of `hash`: its top [`FeatureSpace::bits`] bits after a final mix.
    fn index(self, hash: u32) -> usize {
        let mut mixed = hash;
        mixed ^= mixed >> 16;
        mixed = mixed.wrapping_mul(0x85eb_ca6b);
        mixed ^= mixed >> 13;
        mixed = mixed.wrapping_mul(0xc2b2_ae35);
        mixed ^= mixed >> 16;
        (mixed >> (32 - u32::from(self.bits))) as usize
    }
}

/// Seed of the hash of a whole word.
const WORD_SEED: u32 = 0x9e37_79b9;

/// Seed of the hash of an n-gram, before its length is mixed in.
const NGRAM_SEED: u32 = 0x811c_9dc5;

/// Give the FNV-1a step of `hash` with `value`.
fn mix(hash: u32, value: u32) -> u32 {
    (hash ^ value).wrapping_mul(0x0100_0193)
}

/// The last characters of the current word, the most recent first.
struct Ngrams {
    space: FeatureSpace,
    recent: [u32; LONGEST_SUPPORTED_NGRAM as usize],
    /// Characters pushed since the word started, the leading space included, at most
    /// the longest n-gram.
    length: usize,
}

impl Ngrams {
    /// Start a word: push its leading space.
    fn start(&mut self, each: &mut impl FnMut(usize)) {
        self.length = 0;
        self.push(u32::from(' '), each);
    }

    /// Push `character` and give the n-grams ending with it.
    fn push(&mut self, character: u32, each: &mut impl FnMut(usize)) {
        self.recent.copy_within(..LONGEST_SUPPORTED_NGRAM as usize - 1, 1);
        self.recent[0] = character;
        self.length = (self.length + 1).min(usize::from(self.space.longest_ngram));
        for length in 1..=self.length {
            if length == 1 && character == u32::from(' ') {
                continue;
            }
            let seed = NGRAM_SEED ^ length as u32;
            let hash = self.recent[..length].iter().rev().fold(seed, |hash, &code| mix(hash, code));
            each(self.space.index(hash));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collected(space: FeatureSpace, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        space.features(text, |feature| out.push(feature));
        out
    }

    #[test]
    fn features_are_the_ngrams_of_each_word_and_the_word() {
        let space = FeatureSpace::new(16, 4, true).expect("a valid space");
        // " ab ": a, b, " a", ab, "b ", " ab", "ab ", " ab " and the word; " c ": c, " c", "c ", " c " and the word.
        let features = collected(space, "Ab, c!");
        assert_eq!(features.len(), 9 + 5);
        assert!(features.iter().all(|&feature| feature < space.size()));
        let without_words = FeatureSpace::new(16, 4, false).expect("a valid space");
        assert_eq!(collected(without_words, "Ab, c!").len(), 8 + 4);
    }

    #[test]
    fn features_ignore_case_and_everything_but_letters() {
        let space = FeatureSpace::new(16, 4, true).expect("a valid space");
        assert_eq!(collected(space, "ÆBLE"), collected(space, "æble"));
        assert_eq!(collected(space, "3 æble, 42!"), collected(space, "æble"));
        assert!(collected(space, "1234 -- 5678").is_empty());
    }

    #[test]
    fn longer_ngrams_and_more_bits_add_features_and_indices() {
        let short = FeatureSpace::new(16, 4, true).expect("a valid space");
        let long = FeatureSpace::new(20, 5, true).expect("a valid space");
        let word = "language";
        assert!(collected(long, word).len() > collected(short, word).len());
        assert!(collected(long, "detection language words").iter().any(|&feature| feature >= short.size()));
    }

    #[test]
    fn spaces_out_of_range_are_none() {
        assert_eq!(FeatureSpace::new(0, 4, true), None);
        assert_eq!(FeatureSpace::new(MOST_FEATURE_BITS + 1, 4, true), None);
        assert_eq!(FeatureSpace::new(16, 0, true), None);
        assert_eq!(FeatureSpace::new(16, LONGEST_SUPPORTED_NGRAM + 1, true), None);
        assert!(FeatureSpace::new(MOST_FEATURE_BITS, LONGEST_SUPPORTED_NGRAM, false).is_some());
    }
}
