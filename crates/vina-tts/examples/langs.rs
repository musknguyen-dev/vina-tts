//! Speak sentences in other languages, listen to them with tinyasr, and count
//! the letters that come back wrong.
//!
//! `langs SENTENCES.tsv VOICES STEPS [FOLDER]`: lines of `language<tab>text`,
//! voices with commas. Prints what was heard; files go to the folder.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use vina_tts::{audio, langs, listen, Options};

fn distance(a: &[char], b: &[char]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut before = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let new = (before + (x != y) as usize).min(row[j] + 1).min(row[j + 1] + 1);
            before = std::mem::replace(&mut row[j + 1], new);
        }
    }
    row[b.len()]
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let lines = std::fs::read_to_string(&a[0]).unwrap();
    let steps: usize = a[2].parse().unwrap();
    let home = vina_tts::home();
    let mut jobs = Vec::new();
    for (i, line) in lines.lines().enumerate() {
        let (language, text) = line.split_once('\t').expect("language<tab>text");
        jobs.extend(a[1].split(',').map(|v| (i, language, text, v)));
    }
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::new());
    let ears = Mutex::new(BTreeMap::new());
    let start = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..5 {
            s.spawn(|| {
                let speaker = langs::Speaker::open(&home, 1).unwrap();
                while let Some(&(i, language, text, voice)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let o = Options { voice: voice.into(), seed: i as u64, ..Default::default() };
                    let speech = speaker.speak(text, language, steps, &o).unwrap();
                    if let Some(folder) = a.get(3) {
                        let to = format!("{folder}/{language}_{i}_{voice}.wav");
                        audio::write_wav(to.as_ref(), &speech.samples, speech.rate).unwrap();
                    }
                    // One ear for each language at a time keeps its network loaded.
                    let ear = ears.lock().unwrap().remove(language).unwrap_or_else(|| listen::Ear::new(&home));
                    let heard = ear.hear(&speech.samples, speech.rate, Some(language)).unwrap();
                    ears.lock().unwrap().insert(language, ear);
                    let letters =
                        |s: &str| -> Vec<char> { s.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect() };
                    let right = letters(text);
                    let wrong = distance(&right, &letters(&heard.text));
                    done.lock().unwrap().push((i, language, voice, text, heard.text, wrong, right.len()));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|d| (d.0, d.2));
    let mut sums: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for (_, language, voice, text, heard, wrong, all) in &done {
        if *wrong > 0 {
            println!("{language}\t{voice}\t{text}\t{heard}");
        }
        for key in [language, voice, "all"] {
            let s = sums.entry(key).or_default();
            *s = (s.0 + wrong, s.1 + all);
        }
    }
    for (key, (wrong, all)) in sums {
        print!("{key} {:.2}%  ", 100.0 * wrong as f32 / all.max(1) as f32);
    }
    println!("\n{} readings in {:.0} s", done.len(), start.elapsed().as_secs_f32());
}
