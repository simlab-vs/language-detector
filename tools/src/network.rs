//! A character network run by ONNX Runtime: on a CUDA GPU when one is usable, else on
//! the CPU.
//!
//! The model file is the ONNX file `training/` writes for a character network. Its input
//! `characters` is a batch of rows of hashed characters, `int64`, bucket 0 the padding;
//! its output `scores` has a score per class. Its metadata `classes` holds the class tags
//! in the order of the scores, joined by commas.
//!
//! The CUDA provider needs the CUDA 13 runtime, cuBLAS, cuRAND and cuDNN 9 on the
//! library path.

use std::fmt;
use std::path::Path;
use std::sync::Mutex;

use ort::session::Session;
use ort::value::Tensor;

use language_detector::{Detection, cleaned};

/// Hashed character buckets of the network; bucket 0 is the padding.
const BUCKETS: u32 = 8192;

/// Characters of a text the network reads, from its start.
const LONGEST: usize = 256;

/// Where a [`Network`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// A CUDA GPU.
    Cuda,
    /// The CPU, one thread per call.
    Cpu,
}

/// Why a network cannot be read or run.
#[derive(Debug)]
pub enum NetworkError {
    /// ONNX Runtime failed.
    Runtime(ort::Error),
    /// The metadata `classes` is missing, or a tag is unknown or repeated.
    Classes(String),
}

impl fmt::Display for NetworkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NetworkError::Runtime(error) => write!(formatter, "ONNX Runtime: {error}"),
            NetworkError::Classes(classes) => {
                write!(formatter, "the network's classes {classes:?} are not distinct tags")
            }
        }
    }
}

impl std::error::Error for NetworkError {}

impl From<ort::Error> for NetworkError {
    fn from(error: ort::Error) -> NetworkError {
        NetworkError::Runtime(error)
    }
}

impl From<ort::Error<ort::session::builder::SessionBuilder>> for NetworkError {
    fn from(error: ort::Error<ort::session::builder::SessionBuilder>) -> NetworkError {
        NetworkError::Runtime(error.into())
    }
}

/// A language detector running a character network; calls run one at a time.
///
/// :invariant: `classes` has a distinct class per score of the network, in its order.
pub struct Network {
    session: Mutex<Session>,
    classes: Vec<Detection>,
    device: Device,
}

impl fmt::Debug for Network {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Network").field("classes", &self.classes).field("device", &self.device).finish()
    }
}

impl Network {
    /// Read the network file at `path`, on a CUDA GPU iff `device` is [`Device::Cuda`]
    /// and one is usable, else on the CPU.
    ///
    /// # Errors
    ///
    /// [`NetworkError`] iff the file is not a network of the layout of this module.
    pub fn from_file(path: &Path, device: Device) -> Result<Network, NetworkError> {
        let (session, device) = match device {
            Device::Cuda => match cuda_session(path) {
                Ok(session) => (session, Device::Cuda),
                Err(_) => (cpu_session(path)?, Device::Cpu),
            },
            Device::Cpu => (cpu_session(path)?, Device::Cpu),
        };
        let tags = session.metadata()?.custom("classes").unwrap_or_default();
        let classes: Vec<Detection> = tags.split(',').filter_map(Detection::of_tag).collect();
        let distinct = classes.iter().enumerate().all(|(index, class)| !classes[..index].contains(class));
        if classes.len() < 2 || classes.len() != tags.split(',').count() || !distinct {
            return Err(NetworkError::Classes(tags));
        }
        Ok(Network { session: Mutex::new(session), classes, device })
    }

    /// Give where the network runs.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Give the class with the highest score for each text, `None` for a text of which
    /// [`cleaned`] gives none; one run of the network for the batch.
    ///
    /// # Errors
    ///
    /// [`NetworkError::Runtime`] iff ONNX Runtime fails to run the network.
    pub fn detect(&self, texts: &[&str]) -> Result<Vec<Option<Detection>>, NetworkError> {
        let rows: Vec<Option<Vec<i64>>> = texts.iter().map(|text| cleaned(text).map(|text| hashed(&text))).collect();
        let width = rows.iter().flatten().map(Vec::len).max().unwrap_or(0);
        let present = rows.iter().flatten().count();
        if present == 0 {
            return Ok(vec![None; texts.len()]);
        }
        let mut characters = vec![0_i64; present * width];
        for (row, codes) in rows.iter().flatten().enumerate() {
            characters[row * width..row * width + codes.len()].copy_from_slice(codes);
        }
        let mut session = self.session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let outputs = session.run(ort::inputs!["characters" => Tensor::from_array(([present, width], characters))?])?;
        let (_, scores) = outputs["scores"].try_extract_tensor::<f32>()?;
        let mut best = scores.chunks(self.classes.len()).map(|row| self.classes[highest(row)]);
        Ok(rows.iter().map(|row| row.as_ref().and_then(|_| best.next())).collect())
    }
}

/// Give a session of the network at `path` on the CUDA provider.
fn cuda_session(path: &Path) -> Result<Session, NetworkError> {
    let provider = ort::ep::CUDA::default().build().error_on_failure();
    Ok(Session::builder()?.with_execution_providers([provider])?.commit_from_file(path)?)
}

/// Give a session of the network at `path` on the CPU, one thread per run.
fn cpu_session(path: &Path) -> Result<Session, NetworkError> {
    Ok(Session::builder()?.with_intra_threads(1)?.commit_from_file(path)?)
}

/// Give the hashed characters of `text` in lower case, up to [`LONGEST`].
fn hashed(text: &str) -> Vec<i64> {
    text.to_lowercase()
        .chars()
        .take(LONGEST)
        .map(|character| i64::from(1 + u32::from(character) % (BUCKETS - 1)))
        .collect()
}

/// Give the index of the highest of `scores`, the first of equal ones.
fn highest(scores: &[f32]) -> usize {
    (0..scores.len()).fold(0, |best, class| if scores[class] > scores[best] { class } else { best })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashed_characters_are_lower_case_buckets_after_the_padding() {
        assert_eq!(hashed("Ab"), hashed("aB"));
        assert_eq!(hashed("a"), vec![1 + 97]);
        assert!(hashed(&"é".repeat(400)).len() == LONGEST);
        assert!(hashed("日本語").iter().all(|&bucket| (1..i64::from(BUCKETS)).contains(&bucket)));
    }
}
