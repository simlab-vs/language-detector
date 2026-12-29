//! The embedded model on sentences of every language.

use language_detector::{Detection, Detector, Language, detect, languages};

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
fn short_texts_addresses_and_texts_without_letters_give_none() {
    assert_eq!(detect("Hallo Anna"), None);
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

#[test]
fn languages_of_blocks_on_their_own_lines_are_each_found() {
    let text = "Sehr geehrte Damen und Herren, die Sitzung findet am Montag im grossen Saal statt.\n\n\
                Mesdames et Messieurs, la séance aura lieu lundi dans la grande salle.\n\n\
                Gentili signore e signori, la seduta si terrà lunedì nella sala grande.";
    let found = languages(text);
    let detections: Vec<Detection> = found.segments.iter().map(|segment| segment.detection).collect();
    assert_eq!(
        detections,
        [Language::German, Language::French, Language::Italian].map(Detection::Language),
        "{found:?}"
    );
    for segment in &found.segments {
        assert_eq!(text[segment.range.clone()].trim(), &text[segment.range.clone()]);
    }
    assert!((found.shares.iter().map(|share| share.fraction).sum::<f32>() - 1.0).abs() < 1e-5);
    assert_eq!(found.dominant(), Some(Detection::Language(Language::German)));
}

#[test]
fn languages_of_sentences_in_one_paragraph_are_each_found() {
    let text = "Thank you for your order, it will be shipped tomorrow morning. \
                Vielen Dank für Ihre Bestellung, sie wird morgen früh verschickt.";
    let found = languages(text);
    let mut detections: Vec<Detection> = found.shares.iter().map(|share| share.detection).collect();
    detections.sort();
    assert_eq!(detections, [Language::German, Language::English].map(Detection::Language), "{found:?}");
}

#[test]
fn neighbouring_segments_of_one_language_are_merged_and_short_ones_left_out() {
    let text = "Vielen Dank für Ihre schnelle Antwort.\nOk\nWir melden uns morgen wieder bei Ihnen.";
    let found = languages(text);
    assert_eq!(found.segments.len(), 1, "{found:?}");
    let segment = &found.segments[0];
    assert_eq!(segment.range, 0..text.len());
    assert_eq!(
        segment.characters,
        "VielenDankfürIhreschnelleAntwort.WirmeldenunsmorgenwiederbeiIhnen.".chars().count()
    );
    assert_eq!(found.shares.len(), 1);
    assert_eq!(found.shares[0].fraction, 1.0);
    assert_eq!(languages("Hallo Anna\nOk").shares, []);
}
