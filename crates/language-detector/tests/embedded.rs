//! The embedded model on sentences of every language.

use language_detector::{
    CANDIDATES_PROBABILITY, CHANGE_COST, Detection, Detector, LEAST_PROBABILITY, Language, Part, Split, detect,
    languages, shares,
};

#[test]
fn every_language_is_detected_in_short_sentences() {
    let sentences = [
        ("Tak for dit hurtige svar, vi ses i morgen.", Language::Danish),
        ("Vielen Dank für Ihre schnelle Antwort.", Language::German),
        ("Ευχαριστώ πολύ για τη γρήγορη απάντησή σας.", Language::Greek),
        ("Thank you very much for your quick reply.", Language::English),
        ("Muchas gracias por su rápida respuesta.", Language::Spanish),
        ("Kiitos paljon nopeasta vastauksestasi.", Language::Finnish),
        ("Merci beaucoup pour votre réponse rapide.", Language::French),
        ("Grazie mille per la sua risposta rapida.", Language::Italian),
        ("Takk for det raske svaret ditt, vi sees i morgen.", Language::NorwegianBokmal),
        ("Hartelijk dank voor uw snelle antwoord.", Language::Dutch),
        ("Dziękuję bardzo za szybką odpowiedź.", Language::Polish),
        ("Muito obrigado pela sua resposta rápida.", Language::Portuguese),
        ("Tack så mycket för ditt snabba svar.", Language::Swedish),
    ];
    for (sentence, language) in sentences {
        assert_eq!(detect(sentence), Some(Detection::Language(language)), "{sentence}");
    }
}

#[test]
fn other_languages_are_other() {
    for sentence in [
        "Большое спасибо за ваш быстрый ответ.",
        "Mulțumesc foarte mult pentru răspunsul rapid.",
        "Mockrát děkuji za vaši rychlou odpověď.",
    ] {
        assert_eq!(detect(sentence), Some(Detection::Other), "{sentence}");
    }
}

#[test]
fn short_texts_of_one_language_are_detected() {
    let texts = [
        ("Guten Morgen", Language::German),
        ("Ευχαριστώ", Language::Greek),
        ("Kiitos", Language::Finnish),
        ("Merci beaucoup", Language::French),
        ("Grazie mille", Language::Italian),
        ("Tack så mycket", Language::Swedish),
    ];
    for (text, language) in texts {
        assert_eq!(detect(text), Some(Detection::Language(language)), "{text}");
    }
}

#[test]
fn texts_of_several_languages_have_no_detection_but_candidates() {
    let detector = Detector::embedded();
    for text in ["Hotel", "Hej", "OK"] {
        assert_eq!(detect(text), None, "{text}");
        let candidates = detector.candidates(text);
        assert!(candidates[0].1 < LEAST_PROBABILITY, "{text}: {candidates:?}");
        assert!(candidates.windows(2).all(|pair| pair[0].1 >= pair[1].1), "{text}: {candidates:?}");
        let together: f32 = candidates.iter().map(|(_, probability)| probability).sum();
        let last = candidates.last().expect("a candidate").1;
        assert!(
            together >= CANDIDATES_PROBABILITY && together - last < CANDIDATES_PROBABILITY,
            "{text}: {candidates:?}"
        );
    }
    assert_eq!(detector.candidates("Guten Morgen")[0].0, Detection::Language(Language::German));
    assert_eq!(detector.candidates("CHF 1'250.00"), []);
}

#[test]
fn addresses_and_texts_of_mostly_digits_give_none() {
    assert_eq!(detect("IBAN CH93 0076 2011 6238 5295 7"), None);
    assert_eq!(detect("https://example.com/a/very/long/path anna@example.com www.example.org"), None);
    assert_eq!(detect("1234 5678 9012 3456 +41 22 000 00 00"), None);
}

#[test]
fn probabilities_sum_to_one_and_peak_at_the_detection() {
    let detector = Detector::embedded();
    let text = "Vielen Dank für Ihre schnelle Antwort.";
    let probabilities = detector.probabilities(text).expect("a long enough text");
    assert_eq!(probabilities.len(), detector.model().classes().len());
    assert!((probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    let best =
        (0..probabilities.len()).max_by(|&a, &b| probabilities[a].total_cmp(&probabilities[b])).expect("classes");
    assert_eq!(Some(detector.model().classes()[best]), detector.detect(text));
}

#[test]
fn every_language_and_other_is_a_class_of_the_embedded_model() {
    let classes = Detector::embedded().model().classes();
    for language in Language::ALL {
        assert!(classes.contains(&Detection::Language(language)), "{language:?}");
    }
    assert!(classes.contains(&Detection::Other));
}

fn detections(parts: &[Part]) -> Vec<Option<Detection>> {
    parts.iter().map(|part| part.detection).collect()
}

#[test]
fn each_line_has_its_language_or_none() {
    let text = "Sehr geehrte Damen und Herren, die Sitzung findet am Montag im grossen Saal statt.\n\n\
                Mesdames et Messieurs, la séance aura lieu lundi dans la grande salle.\n\
                Ok\n\
                Gentili signore e signori, la seduta si terrà lunedì nella sala grande.";
    let parts = Detector::embedded().parts(text, Split::Lines);
    let [german, french, italian] = [Language::German, Language::French, Language::Italian].map(Detection::Language);
    assert_eq!(detections(&parts), [Some(german), Some(french), None, Some(italian)]);
    assert_eq!((parts[2].probability, parts[2].characters, &text[parts[2].range.clone()]), (None, 2, "Ok"));
    assert_eq!(shares(&parts)[0].detection, german);
}

#[test]
fn each_sentence_of_a_line_has_its_language() {
    let text = "Thank you for your order, it will be shipped tomorrow morning. \
                Vielen Dank für Ihre Bestellung, sie wird morgen früh verschickt.";
    let parts = Detector::embedded().parts(text, Split::Sentences);
    assert_eq!(detections(&parts), [Language::English, Language::German].map(|one| Some(Detection::Language(one))));
}

#[test]
fn a_part_has_the_detection_and_the_highest_probability_of_its_text() {
    let detector = Detector::embedded();
    let text = "Hallo https://example.com. Vielen Dank für Ihre schnelle Antwort!";
    let part = detector.part(text, 27..text.len());
    assert_eq!(part.detection, detector.detect(&text[27..]));
    let probabilities = detector.probabilities(&text[27..]).expect("a long enough text");
    assert_eq!(part.probability, probabilities.into_iter().reduce(f32::max));
    assert_eq!(detector.part(text, 0..26).characters, "Hallo".len());
}

#[test]
fn an_uncertain_part_takes_its_neighbours_language_and_certain_ones_keep_theirs() {
    let detector = Detector::embedded();
    let text = "Vielen Dank für Ihre schnelle Antwort.\n\
                Restaurant Bellevue\n\
                Ok\n\
                Wir melden uns morgen wieder bei Ihnen.\n\
                Merci beaucoup pour votre réponse rapide, à demain.";
    let alone = detector.parts(text, Split::Lines);
    let [german, french] = [Language::German, Language::French].map(|language| Some(Detection::Language(language)));
    assert_ne!(alone[1].detection, german);
    let smoothed = detector.smoothed(text, alone.clone(), CHANGE_COST);
    assert_eq!(detections(&smoothed), [german, german, None, german, french]);
    assert!(smoothed[1].probability < alone[1].probability);
    assert_eq!(detector.smoothed(text, alone.clone(), 0.0), alone);
}

#[test]
fn languages_are_largest_first() {
    let text = "Die Sitzung findet am Montag im grossen Saal statt. La séance aura lieu lundi.\n\
                Bitte bringen Sie die Unterlagen mit.";
    let found = languages(text);
    let [german, french] = [Language::German, Language::French].map(Detection::Language);
    assert_eq!(found.iter().map(|share| share.detection).collect::<Vec<_>>(), [german, french]);
    assert!((found.iter().map(|share| share.fraction).sum::<f32>() - 1.0).abs() < 1e-6);
    assert_eq!(languages("Hallo Anna\nOk"), []);
}
