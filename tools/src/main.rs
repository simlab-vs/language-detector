//! Feature dumps for training, and predictions of detectors on test sets.
//!
//! Every input is a table of tab-separated lines `class<TAB>text`, the class being a tag
//! of `language_detector::Language` or `other`.
//!
//! ```text
//! language-detector-tools features BITS LONGEST_NGRAM WORDS INPUT.tsv OUTPUT_DIRECTORY
//! language-detector-tools predict DETECTORS INPUT.tsv OUTPUT.tsv [MODEL...]
//! language-detector-tools scores INPUT.tsv OUTPUT.f32 [MODEL]
//! language-detector-tools speed DETECTORS INPUT.tsv [MODEL...]
//! language-detector-tools parts SPLIT INPUT.jsonl OUTPUT.jsonl [MODEL]
//! ```
//!
//! `features` writes the features of [`language_detector::cleaned`] of each text in CSR
//! form, a row per line even when it has none: `indptr.i64`, `indices.i32` and
//! `counts.f32`, little endian. `WORDS` is `words` or `no-words`.
//!
//! `predict` writes a table with a column per detector of the comma-separated list
//! `DETECTORS` and a row per line: the tag each gives, `none` for no answer. `speed`
//! prints the microseconds each detector takes on one thread, per KB of text and per text,
//! one text per call. A detector is one of [`Kind`]'s names, `model:NAME` for the model
//! file `MODEL` `NAME.bin`, or `network-cuda:NAME` or `network-cpu:NAME` for the network
//! file `NAME.onnx` on a CUDA GPU or the CPU.
//!
//! `scores` writes the scores of [`language_detector::Model::scores`] for the cleaned text of
//! each line, a row of a little-endian `f32` per class; every value is NaN iff the text has no
//! scores. It uses the model file `MODEL` if given, the embedded model otherwise.
//!
//! `parts` reads JSON lines with a string `text` and writes a JSON line per input line:
//! `detect`, the tag of [`language_detector::Detector::detect`] or null, and `parts`, a list
//! of start byte, end byte, tag or null, probability or null, and characters per part, as
//! [`language_detector::Part`] has them. `SPLIT` is `lines` or `sentences`. It uses
//! the model file `MODEL` if given, the embedded model otherwise.

mod detectors;
mod network;

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use language_detector::{FeatureSpace, Split};
use rayon::prelude::*;

use crate::detectors::Detector;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let result = match arguments.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["features", bits, ngram, words, input, output] => features(bits, ngram, words, input, output),
        ["predict", names, input, output, models @ ..] => predict(names, input, output, models),
        ["scores", input, output] => scores(input, output, None),
        ["scores", input, output, model] => scores(input, output, Some(model)),
        ["speed", names, input, models @ ..] => speed(names, input, models),
        ["parts", split, input, output] => parts(split, input, output, None),
        ["parts", split, input, output, model] => parts(split, input, output, Some(model)),
        _ => Err("usage: see the documentation of tools/src/main.rs".to_owned()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

/// Give the texts of the table at `path`, in its order.
///
/// # Errors
///
/// A message iff the file cannot be read or a line has no tab.
fn texts(path: &str) -> Result<Vec<String>, String> {
    let content = fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    content
        .lines()
        .enumerate()
        .map(|(number, line)| {
            line.split_once('\t')
                .map(|(_, text)| text.to_owned())
                .ok_or_else(|| format!("{path}:{}: no tab", number + 1))
        })
        .collect()
}

/// Write the CSR features of the texts of `input` to the directory `output`.
///
/// # Errors
///
/// A message iff an argument is invalid or a file cannot be read or written.
fn features(bits: &str, ngram: &str, words: &str, input: &str, output: &str) -> Result<(), String> {
    let number = |value: &str| value.parse::<u8>().map_err(|error| format!("{value}: {error}"));
    let words = match words {
        "words" => true,
        "no-words" => false,
        other => return Err(format!("{other}: expected words or no-words")),
    };
    let space = FeatureSpace::new(number(bits)?, number(ngram)?, words).ok_or("feature space out of range")?;
    let rows: Vec<Vec<(i32, f32)>> = texts(input)?.par_iter().map(|text| row(space, text)).collect();
    let mut indptr: Vec<i64> = vec![0];
    let mut indices: Vec<i32> = Vec::new();
    let mut counts: Vec<f32> = Vec::new();
    for row in rows {
        for (index, count) in row {
            indices.push(index);
            counts.push(count);
        }
        indptr.push(indices.len() as i64);
    }
    let directory = Path::new(output);
    fs::create_dir_all(directory).map_err(|error| format!("{output}: {error}"))?;
    let write = |name: &str, bytes: Vec<u8>| {
        fs::write(directory.join(name), bytes).map_err(|error| format!("{output}/{name}: {error}"))
    };
    write("indptr.i64", indptr.iter().flat_map(|value| value.to_le_bytes()).collect())?;
    write("indices.i32", indices.iter().flat_map(|value| value.to_le_bytes()).collect())?;
    write("counts.f32", counts.iter().flat_map(|value| value.to_le_bytes()).collect())?;
    eprintln!("{} rows, {} entries", indptr.len() - 1, indices.len());
    Ok(())
}

/// Give the distinct feature indices of the cleaned `text` with their counts, in
/// increasing order of index.
fn row(space: FeatureSpace, text: &str) -> Vec<(i32, f32)> {
    let mut features = Vec::new();
    if let Some(cleaned) = language_detector::cleaned(text) {
        space.features(&cleaned, |feature| features.push(feature as i32));
    }
    features.sort_unstable();
    let mut out: Vec<(i32, f32)> = Vec::new();
    for feature in features {
        match out.last_mut() {
            Some((last, count)) if *last == feature => *count += 1.0,
            _ => out.push((feature, 1.0)),
        }
    }
    out
}

/// Write the predictions of the detectors `names` on the texts of `input` to `output`.
///
/// # Errors
///
/// A message iff a detector is unknown or a file cannot be read or written.
fn predict(names: &str, input: &str, output: &str, models: &[&str]) -> Result<(), String> {
    let texts = texts(input)?;
    let detectors = detectors::chosen(names, models)?;
    let mut columns = Vec::new();
    for detector in &detectors {
        let start = Instant::now();
        columns.push(detector.detect_all(&texts));
        eprintln!("{}: {:.1} s", detector.name(), start.elapsed().as_secs_f64());
    }
    let file = fs::File::create(output).map_err(|error| format!("{output}: {error}"))?;
    let mut writer = BufWriter::new(file);
    let header: Vec<&str> = detectors.iter().map(Detector::name).collect();
    let mut lines = vec![header.join("\t")];
    lines.extend((0..texts.len()).map(|row| columns.iter().map(|column| column[row]).collect::<Vec<_>>().join("\t")));
    for line in lines {
        writeln!(writer, "{line}").map_err(|error| format!("{output}: {error}"))?;
    }
    writer.flush().map_err(|error| format!("{output}: {error}"))
}

/// Write the scores of each text of `input` to `output`, by the model file `model` or the
/// embedded model.
///
/// # Errors
///
/// A message iff a file cannot be read or written or the model file is invalid.
fn scores(input: &str, output: &str, model: Option<&str>) -> Result<(), String> {
    let owned = model.map(detector_of).transpose()?;
    let model = owned.as_ref().unwrap_or_else(|| language_detector::Detector::embedded()).model();
    let rows: Vec<Vec<f32>> = texts(input)?
        .par_iter()
        .map(|text| language_detector::cleaned(text).and_then(|read| model.scores(&read)))
        .map(|scores| scores.unwrap_or_else(|| vec![f32::NAN; model.classes().len()]))
        .collect();
    let bytes: Vec<u8> = rows.iter().flatten().flat_map(|score| score.to_le_bytes()).collect();
    fs::write(output, bytes).map_err(|error| format!("{output}: {error}"))
}

/// Give the detector of the model file at `path`.
///
/// # Errors
///
/// A message iff the file cannot be read or is not a model file.
fn detector_of(path: &str) -> Result<language_detector::Detector, String> {
    let bytes = fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    language_detector::Detector::from_bytes(&bytes).map_err(|error| format!("{path}: {error}"))
}

/// Print the microseconds per KB of text each detector of `names` takes on one thread on
/// the texts of `input`.
///
/// # Errors
///
/// A message iff a detector is unknown or the file cannot be read.
fn speed(names: &str, input: &str, models: &[&str]) -> Result<(), String> {
    let texts = texts(input)?;
    let kilobytes = texts.iter().map(String::len).sum::<usize>() as f64 / 1000.0;
    for detector in detectors::chosen(names, models)? {
        for text in texts.iter().take(20) {
            detector.detect(text);
        }
        let mut micros = Vec::with_capacity(texts.len());
        for text in &texts {
            let start = Instant::now();
            std::hint::black_box(detector.detect(text));
            micros.push(start.elapsed().as_secs_f64() * 1e6);
        }
        let total: f64 = micros.iter().sum();
        micros.sort_by(f64::total_cmp);
        let quantile = |share: f64| micros[((micros.len() - 1) as f64 * share) as usize];
        println!(
            "{}\t{:.0} µs per KB\tper text: median {:.1} µs, p99 {:.1} µs",
            detector.name(),
            total / kilobytes,
            quantile(0.5),
            quantile(0.99)
        );
    }
    Ok(())
}

/// Write the whole-text detection and the parts by `split` of each text of the JSON
/// lines `input` to `output`, by the model file `model` or the embedded model.
///
/// # Errors
///
/// A message iff `split` is invalid, a file cannot be read or written, the model file is
/// invalid, or a line is not a JSON object with a string `text`.
fn parts(split: &str, input: &str, output: &str, model: Option<&str>) -> Result<(), String> {
    let split = match split {
        "lines" => Split::Lines,
        "sentences" => Split::Sentences,
        other => return Err(format!("{other}: expected lines or sentences")),
    };
    let owned = model.map(detector_of).transpose()?;
    let detector = owned.as_ref().unwrap_or_else(|| language_detector::Detector::embedded());
    let content = fs::read_to_string(input).map_err(|error| format!("{input}: {error}"))?;
    let texts: Vec<String> = content
        .lines()
        .enumerate()
        .map(|(number, line)| {
            serde_json::from_str::<serde_json::Value>(line)
                .ok()
                .and_then(|value| value.get("text").and_then(serde_json::Value::as_str).map(str::to_owned))
                .ok_or_else(|| format!("{input}:{}: not an object with a string text", number + 1))
        })
        .collect::<Result<_, _>>()?;
    let lines: Vec<String> = texts.par_iter().map(|text| parts_line(detector, text, split).to_string()).collect();
    let file = fs::File::create(output).map_err(|error| format!("{output}: {error}"))?;
    let mut writer = BufWriter::new(file);
    for line in lines {
        writeln!(writer, "{line}").map_err(|error| format!("{output}: {error}"))?;
    }
    writer.flush().map_err(|error| format!("{output}: {error}"))
}

/// Give the JSON object `parts` writes for `text`.
fn parts_line(detector: &language_detector::Detector, text: &str, split: Split) -> serde_json::Value {
    let parts: Vec<serde_json::Value> = detector
        .parts(text, split)
        .iter()
        .map(|part| {
            let tag = part.detection.map(language_detector::Detection::tag);
            serde_json::json!([part.range.start, part.range.end, tag, part.probability, part.characters])
        })
        .collect();
    serde_json::json!({
        "detect": detector.detect(text).map(language_detector::Detection::tag),
        "parts": parts,
    })
}
