//! The detectors the tools compare, each giving a tag of `language_detector::Language`,
//! `other` or `none`.

use std::fs;
use std::path::Path;

use language_detector::{Detection, Language};

use crate::network::{Device, Network};
use rayon::prelude::*;

/// A detector under evaluation.
pub struct Detector {
    name: String,
    kind: Kind,
}

/// The detectors, by the name [`chosen`] knows them by.
enum Kind {
    /// `own`: the embedded model.
    Own,
    /// `model:NAME`: a model file.
    Model(language_detector::Detector),
    /// `network-cuda:NAME` or `network-cpu:NAME`: an ONNX file of a character network.
    Network(Network),
    /// `whichlang`.
    Whichlang,
    /// `whatlang`: all its languages.
    Whatlang,
    /// `langid`: all its languages.
    Langid(Box<langid_rs::Model>),
    /// `lingua-14` (the 13 languages and Nynorsk) or `lingua-22` (and eight others).
    Lingua(Box<lingua::LanguageDetector>),
}

impl Detector {
    /// Give the name the detector is chosen by.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Give the tag of the language of each of `texts`, as [`Detector::detect`]; a network
    /// runs on batches of 512 texts, any other detector on all threads.
    pub fn detect_all(&self, texts: &[String]) -> Vec<&'static str> {
        let Kind::Network(network) = &self.kind else {
            return texts.par_iter().map(|text| self.detect(text)).collect();
        };
        texts
            .chunks(512)
            .flat_map(|chunk| {
                let batch: Vec<&str> = chunk.iter().map(String::as_str).collect();
                match network.detect(&batch) {
                    Ok(found) => found.into_iter().map(tag).collect(),
                    Err(_) => vec!["failed"; batch.len()],
                }
            })
            .collect()
    }

    /// Give the tag of the language of `text`: a tag of [`Language::ALL`], `other` or
    /// `none`, or `failed` iff a network fails to run. A detector other than ours reads the text [`language_detector::cleaned`]
    /// gives, else `text` itself.
    pub fn detect(&self, text: &str) -> &'static str {
        let cleaned = language_detector::cleaned(text);
        let read = cleaned.as_deref().unwrap_or(text);
        match &self.kind {
            Kind::Own => tag(language_detector::detect(text)),
            Kind::Model(detector) => tag(detector.detect(text)),
            Kind::Network(network) => network.detect(&[text]).map_or("failed", |found| tag(found[0])),
            Kind::Whichlang => label(whichlang::detect_language(read).three_letter_code()),
            Kind::Whatlang => whatlang::detect(read).map_or("none", |info| label(info.lang().code())),
            Kind::Langid(model) => model.classify(read).map_or("none", |(code, _)| label(code)),
            Kind::Lingua(detector) => detector
                .detect_language_of(read)
                .map_or("none", |language| label(&language.iso_code_639_3().to_string())),
        }
    }
}

/// Give the tag of a detection, `none` for no answer.
fn tag(detection: Option<Detection>) -> &'static str {
    detection.map_or("none", Detection::tag)
}

/// Give the tag of the ISO 639-3 or 639-1 code `code`: a tag of [`Language::ALL`], else
/// `other`.
pub fn label(code: &str) -> &'static str {
    let tag = match code {
        "dan" => "da",
        "deu" => "de",
        "ell" => "el",
        "eng" => "en",
        "spa" => "es",
        "fin" => "fi",
        "fra" => "fr",
        "ita" => "it",
        "nob" | "no" => "nb",
        "nld" => "nl",
        "nno" => "nn",
        "pol" => "pl",
        "por" => "pt",
        "swe" => "sv",
        other => other,
    };
    Language::of_tag(tag).map_or("other", Language::tag)
}

/// Give the detectors of the comma-separated `names`, reading the model file of each
/// `model:NAME` from the path of `models` whose file stem is `NAME`.
///
/// # Errors
///
/// A message iff a name is unknown or a model file cannot be read.
pub fn chosen(names: &str, models: &[&str]) -> Result<Vec<Detector>, String> {
    names.split(',').map(|name| Ok(Detector { name: name.to_owned(), kind: kind(name, models)? })).collect()
}

/// Give the detector `name`.
fn kind(name: &str, models: &[&str]) -> Result<Kind, String> {
    use lingua::Language as L;
    let fourteen = [
        L::Danish,
        L::German,
        L::Greek,
        L::English,
        L::Spanish,
        L::Finnish,
        L::French,
        L::Italian,
        L::Bokmal,
        L::Dutch,
        L::Nynorsk,
        L::Polish,
        L::Portuguese,
        L::Swedish,
    ];
    let lingua = |languages: &[L]| {
        let mut builder = lingua::LanguageDetectorBuilder::from_languages(languages);
        Kind::Lingua(Box::new(builder.with_preloaded_language_models().build()))
    };
    Ok(match name {
        "own" => Kind::Own,
        "whichlang" => Kind::Whichlang,
        "whatlang" => Kind::Whatlang,
        "langid" => Kind::Langid(Box::new(langid_rs::Model::load(false).map_err(|error| format!("{error:?}"))?)),
        "lingua-14" => lingua(&fourteen),
        "lingua-22" => {
            let mut wide = fourteen.to_vec();
            wide.extend([
                L::Catalan,
                L::Romanian,
                L::Czech,
                L::Croatian,
                L::Hungarian,
                L::Turkish,
                L::Indonesian,
                L::Russian,
            ]);
            lingua(&wide)
        }
        _ => match name.split_once(':') {
            Some(("model", stem)) => {
                let path = model_file(stem, "bin", models)?;
                let bytes = fs::read(path).map_err(|error| format!("{path}: {error}"))?;
                Kind::Model(
                    language_detector::Detector::from_bytes(&bytes).map_err(|error| format!("{path}: {error}"))?,
                )
            }
            Some((kind @ ("network-cuda" | "network-cpu"), stem)) => {
                let path = model_file(stem, "onnx", models)?;
                let device = if kind == "network-cuda" { Device::Cuda } else { Device::Cpu };
                let network =
                    Network::from_file(Path::new(path), device).map_err(|error| format!("{path}: {error}"))?;
                if network.device() != device {
                    return Err(format!("{path}: no CUDA device is usable"));
                }
                Kind::Network(network)
            }
            _ => return Err(format!("unknown detector {name}")),
        },
    })
}

/// Give the path of `models` with the file stem `stem` and the extension `extension`.
///
/// # Errors
///
/// A message iff there is none.
fn model_file<'a>(stem: &str, extension: &str, models: &[&'a str]) -> Result<&'a str, String> {
    models
        .iter()
        .copied()
        .find(|path| {
            let path = Path::new(path);
            path.file_stem().is_some_and(|found| found == stem)
                && path.extension().is_some_and(|found| found == extension)
        })
        .ok_or_else(|| format!("no {extension} file with the stem {stem}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_map_codes_of_both_standards() {
        assert_eq!(label("nob"), "nb");
        assert_eq!(label("no"), "nb");
        assert_eq!(label("nno"), "nn");
        assert_eq!(label("ell"), "el");
        assert_eq!(label("el"), "el");
        assert_eq!(label("ron"), "other");
        assert_eq!(label("ro"), "other");
    }
}
