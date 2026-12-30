//! Choosing the languages of neighbouring parts together, so that a part whose language is
//! uncertain takes its neighbours'.

use crate::{Detector, Part, highest};

/// Cost of a change of language that [`Detector::languages`] uses, in natural logarithm of
/// probability.
///
/// On development texts, costs from 5 to 7 give nearly the same share error, and lower and
/// higher ones a larger one.
pub const CHANGE_COST: f32 = 6.0;

impl Detector {
    /// Give `parts` with the most probable sequence of detections when each change between
    /// neighbours costs `cost`, in natural logarithm of probability.
    ///
    /// Parts without a detection keep none, and the parts around them are neighbours. With a
    /// cost of zero each part keeps its own detection.
    ///
    /// # Preconditions
    ///
    /// `parts` are by this detector, in the order of their text, and `cost` is not negative.
    pub fn smoothed(&self, mut parts: Vec<Part>, cost: f32) -> Vec<Part> {
        let probabilities: Vec<&[f32]> = parts
            .iter()
            .filter(|part| part.detection.is_some())
            .filter_map(|part| part.probabilities.as_deref())
            .collect();
        let sequence = most_probable_sequence(&probabilities, cost);
        for (part, class) in parts.iter_mut().filter(|part| part.detection.is_some()).zip(sequence) {
            part.detection = Some(self.model.classes()[class]);
            part.probability = part.probabilities.as_ref().map(|probabilities| probabilities[class]);
        }
        parts
    }
}

/// Give the class of each part, in their order: the sequence with the highest sum of
/// logarithms of its `probabilities`, less `cost` per change between neighbours.
///
/// # Preconditions
///
/// The probabilities of each part sum to one, and every part has the same number of classes.
fn most_probable_sequence(probabilities: &[&[f32]], cost: f32) -> Vec<usize> {
    let mut totals = vec![0.0; probabilities.first().map_or(0, |part| part.len())];
    let mut origins: Vec<Vec<usize>> = Vec::with_capacity(probabilities.len());
    for part in probabilities {
        let best = highest(&totals);
        let changed = totals[best] - cost;
        origins.push((0..part.len()).map(|class| if totals[class] >= changed { class } else { best }).collect());
        totals = totals.iter().zip(*part).map(|(total, probability)| total.max(changed) + probability.ln()).collect();
    }
    let mut class = highest(&totals);
    let mut sequence = Vec::with_capacity(origins.len());
    for origin in origins.iter().rev() {
        sequence.push(class);
        class = origin[class];
    }
    sequence.reverse();
    sequence
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Give the sum of logarithms of the probabilities of `sequence` less `cost` per change.
    fn value(probabilities: &[&[f32]], sequence: &[usize], cost: f32) -> f32 {
        let changes = sequence.windows(2).filter(|pair| pair[0] != pair[1]).count();
        let sum: f32 = probabilities.iter().zip(sequence).map(|(part, &class)| part[class].ln()).sum();
        sum - cost * changes as f32
    }

    #[test]
    fn no_sequence_is_more_probable() {
        let rows = [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4], [0.05, 0.05, 0.9]];
        for number in 0..rows.len().pow(4) {
            let parts: Vec<&[f32]> =
                (0..4).map(|place| &rows[number / rows.len().pow(place) % rows.len()][..]).collect();
            for cost in [0.0, 0.5, 1.5, 4.0] {
                let found = value(&parts, &most_probable_sequence(&parts, cost), cost);
                let best = (0..81usize)
                    .map(|code| value(&parts, &[code / 27, code / 9 % 3, code / 3 % 3, code % 3], cost))
                    .fold(f32::NEG_INFINITY, f32::max);
                assert!((found - best).abs() < 1e-4, "{parts:?} at {cost}: {found} is not {best}");
            }
        }
    }

    #[test]
    fn no_parts_have_no_classes() {
        assert!(most_probable_sequence(&[], CHANGE_COST).is_empty());
    }
}
