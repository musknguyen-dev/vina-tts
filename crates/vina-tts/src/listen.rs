//! Speech in, text out, on this computer, with tinyasr.
//!
//! Every pack of languages is a download of its own, made when somebody asks
//! for one of its languages. Nothing of this is needed to speak.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tinyasr::{lid, Files, Models, Transcription};
use vina_engine::dsp::resample;

use crate::{err, Error, Frontend, Result, Segment};

const RATE: usize = tinyasr::SAMPLE_RATE as usize;
/// Threads for one recording. Recordings heard at the same time get one each.
const THREADS: usize = 4;

/// Languages that share one network.
pub struct Pack {
    /// Their codes, joined by `-`.
    pub name: &'static str,
    /// Bytes to download.
    pub size: u64,
    /// The name git gives to the file.
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    git: &'static str,
}

const fn pack(name: &'static str, size: u64, git: &'static str) -> Pack {
    Pack { name, size, git }
}

/// The first pack with a language is the one that is downloaded for it.
pub const PACKS: [Pack; 37] = [
    pack("vi", 36_794_081, "eeb9ddeb0ea627bf6e808eb1381d3c5a2d6fd790"),
    pack("en-es-it-pt", 32_201_841, "fa7fd4dd5521159511303a93b307cef17dfbd7b7"),
    pack("zh", 37_248_441, "ba43ae0609a817720c61a403bf7f7dd3039740b4"),
    pack("ja", 38_764_152, "72c82e4d2acc91d8a00adabec8f50d2e7c1266e4"),
    pack("ko", 37_771_646, "f9bdfb76ffc02fc10a2ae16b1b759f62f5679b08"),
    pack("fr-de", 32_274_593, "12ade73014b8d33d2b7b12fa23b8e8fd5e9180e0"),
    pack("en-ru-uk", 33_400_935, "b3c9fc7d8f0270eaeae847dfb85d43e81450308f"),
    pack("th-lo", 36_804_890, "63c26a1290c918b402e7cb198f3a9e934bc73ff5"),
    pack("id-ms", 31_307_751, "e62b09365ba24bfeb475a8704dd6c37104669bf6"),
    pack("am", 36_730_123, "16a7dd25be899759c681947841406842d7687f32"),
    pack("ar", 31_288_207, "e5b5af55e1ffcb6a8810ac80c3f84070c519e02d"),
    pack("be", 36_771_925, "4511fad2161cfce94c09f848f9a7ce9930f0c2af"),
    pack("bg-sr-hr-bs-sl-mk", 36_792_926, "b9ac452fb4267758da0232cb4420d6fa2fa7e804"),
    pack("bn", 35_834_382, "ee34ebaeaf5d2688142e9a1fb9daab21744f19a0"),
    pack("el", 35_845_004, "5818dac493899ecc51719473660717419e3ff072"),
    pack("en-km", 30_127_841, "d27d2c9df9ecf6fdb60a7a4f5a08e22a402c2264"),
    pack("fa", 35_815_700, "548616f1c77cf1bc24e23b851b1d4f83310f2871"),
    pack("gu-bn-pa-si-or-as", 38_290_793, "55dd275c1bdfaf5ed1d01f5681bac8d145a0c1f2"),
    pack("he", 37_799_563, "31950e1a4d12af7f8964f91aefaf7d0b8449eb45"),
    pack("hi-mr-ur", 31_845_599, "27176a4e7ca0cb5f1b4fe709a5c60c257c372aeb"),
    pack("hu-fi-et", 37_774_766, "06470ed242f8447ce4fbd9ff5474ab6a1bc18161"),
    pack("ka-hy", 36_813_389, "912d07579523bce90740b97f6c34507873ecd3dd"),
    pack("kk-ky", 37_766_871, "2c7ee4f5d434a94861f4b47bc2fa406a59605ee1"),
    pack("ku", 36_787_172, "de6b8d4792a4e1aaaba0ccf8cc228ff0fa72f65a"),
    pack("lt-lv", 36_807_639, "86b59bf69fd4cba0d93dbf651f8c6f20320f57d8"),
    pack("mn", 36_715_471, "a41a44c3da359041fa0ba9e0a9220cd4bd11a799"),
    pack("my", 35_838_550, "43675ed1906ef782fd3e6638925d9512b7a50d9a"),
    pack("nl-sv-no-da-is-af", 38_278_216, "3899856af968762647f00c6d296a93497e87b93b"),
    pack("pl-cs-sk", 31_813_790, "793fdfaa21522e330f0e2d62b8bd8154be4d40df"),
    pack("ro-sq", 36_809_390, "46092b338d97dc2892daa5025f33ea5ce5cccf6c"),
    pack("ta-te-kn-ml", 38_749_394, "023013fca051f4992c716fc187a42eb3ffd15deb"),
    pack("tg", 36_742_404, "4890e8659d226ac50c34392eb592f522c1387aa7"),
    pack("tk", 36_778_359, "4747052681da3087fc354083ac8924fad98e2e24"),
    pack("tr-az", 31_313_514, "1aaa2c366bd33dc6d269f126d5704a2b4aecc2c7"),
    pack("tt-ba", 37_754_690, "a1416247f9cfb009222f5ae4fe6ee2463b132fdb"),
    pack("uz", 34_192_850, "c401f86636f691edb358866ac1deafed68cc812f"),
    pack("yue", 39_728_127, "072482a3ba57013df0d1028769ff7af8dfa1e42d"),
];
const VAD: Pack = pack("silero_vad.onnx", 1_936_861, "a7c248644718ed29544de783889463a292995045");
const LID: Pack = pack("tinylid.bin", 3_878_012, "80dfd7679551ab9c2e8e4319e77810aeadea3dd8");
#[cfg(feature = "cli")]
const FROM: &str = "https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models";

impl Pack {
    pub fn languages(&self) -> impl Iterator<Item = &'static str> {
        self.name.split('-')
    }

    fn path(&self, home: &Path) -> PathBuf {
        folder(home).join(format!("{}.tzf", self.name))
    }

    /// Whether it has been downloaded.
    pub fn is_here(&self, home: &Path) -> bool {
        self.path(home).is_file()
    }
}

fn folder(home: &Path) -> PathBuf {
    home.join("listen")
}

fn has(p: &Pack, language: &str) -> bool {
    p.languages().any(|l| l.eq_ignore_ascii_case(language))
}

/// The pack to use for a language: one that is here, if there is one.
fn find(home: &Path, language: &str) -> Result<&'static Pack> {
    let language = language.trim().split(['-', '_']).next().unwrap_or_default();
    let mut fitting = PACKS.iter().filter(|p| has(p, language));
    let first = fitting.clone().next();
    match fitting.find(|p| p.is_here(home)).or(first) {
        Some(p) => Ok(p),
        None => err(format!("there is no language \"{language}\"; `vina-tts languages` lists them")),
    }
}

/// Whether speech in this language can be heard without a download.
pub fn is_ready(home: &Path, language: &str) -> bool {
    find(home, language).is_ok_and(|p| p.is_here(home)) && folder(home).join(VAD.name).is_file()
}

/// What `pull` would download for this language, in bytes.
pub fn size(home: &Path, language: &str) -> Result<u64> {
    let p = find(home, language)?;
    Ok(needed(home, p).map(|p| p.size).sum())
}

/// The files that are missing. Which language is spoken is only a question
/// where there are several.
fn needed(home: &Path, p: &'static Pack) -> impl Iterator<Item = &'static Pack> {
    let several = p.languages().count() > 1 || PACKS.iter().any(|o| o.name != p.name && o.is_here(home));
    let home = home.to_path_buf();
    let extra = [Some(&VAD), several.then_some(&LID)].into_iter().flatten();
    let extra = extra.filter({
        let home = home.clone();
        move |p| !folder(&home).join(p.name).is_file()
    });
    extra.chain(Some(p).filter(|p| !p.is_here(&home)))
}

/// Download what it takes to hear a language.
#[cfg(feature = "cli")]
pub fn pull(home: &Path, language: &str, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<()> {
    use crate::model::{fetch, Known};
    let raw = folder(home).join("download");
    std::fs::create_dir_all(&raw)?;
    let mirror = std::env::var("VINA_LISTEN_URL").unwrap_or_else(|_| FROM.into());
    let wanted = find(home, language)?;
    let files: Vec<_> = needed(home, wanted).collect();
    for p in files {
        let (network, to) =
            if p.name == wanted.name { (".tzf", p.path(home)) } else { ("", folder(home).join(p.name)) };
        let name = format!("{}{network}.gz", p.name);
        let packed = raw.join(&name);
        fetch(
            &format!("{}/{name}", mirror.trim_end_matches('/')),
            &packed,
            p.size,
            Known::Git(p.git),
            &name,
            progress,
        )?;
        // A half-written file must not look like a whole one.
        let part = raw.join(p.name);
        std::fs::write(&part, unzip(&std::fs::read(&packed)?)?)?;
        std::fs::rename(&part, to)?;
        std::fs::remove_file(&packed)?;
    }
    let _ = std::fs::remove_dir(&raw);
    Ok(())
}

/// Delete the pack of a language, with the others in it.
pub fn remove(home: &Path, language: &str) -> Result<()> {
    let p = find(home, language)?;
    if !p.is_here(home) {
        return err(format!("the language \"{language}\" is not on this computer"));
    }
    Ok(std::fs::remove_file(p.path(home))?)
}

/// The contents of a gzip file.
#[cfg(feature = "cli")]
fn unzip(data: &[u8]) -> Result<Vec<u8>> {
    let inner = || {
        let flags = *data.get(3).filter(|_| data.starts_with(&[0x1f, 0x8b, 8]))?;
        let mut at = 10;
        if flags & 4 != 0 {
            at += 2 + u16::from_le_bytes([*data.get(at)?, *data.get(at + 1)?]) as usize;
        }
        // A file name and a comment, each up to a zero.
        for _ in 0..(flags >> 3 & 1) + (flags >> 4 & 1) {
            at += data.get(at..)?.iter().position(|b| *b == 0)? + 1;
        }
        at += (flags & 2) as usize;
        miniz_oxide::inflate::decompress_to_vec(data.get(at..data.len().checked_sub(8)?)?).ok()
    };
    inner().ok_or_else(|| Error("the downloaded file cannot be unpacked".into()))
}

/// What was said.
#[derive(Clone, Debug, Default)]
pub struct Heard {
    pub language: String,
    pub text: String,
    /// Words or, in some scripts, characters, and when they were said.
    pub words: Vec<Segment>,
    /// The words that are written without a space in front of them.
    joined: Vec<bool>,
}

impl Heard {
    /// Pieces of a length that suits subtitles.
    pub fn lines(&self) -> Vec<Segment> {
        const MOST: usize = 80;
        let mut out: Vec<Segment> = Vec::new();
        let mut open = false;
        for (w, joined) in self.words.iter().zip(&self.joined) {
            match out
                .last_mut()
                .filter(|l| open && w.start - l.end < 0.8 && l.text.chars().count() + w.text.chars().count() < MOST)
            {
                Some(l) => {
                    if !joined {
                        l.text.push(' ');
                    }
                    l.text.push_str(&w.text);
                    l.end = w.end;
                }
                None => out.push(w.clone()),
            }
            open = !w.text.ends_with(['.', '!', '?', '…', '。', '！', '？', '।', '؟']);
        }
        out
    }
}

/// Hears speech. Networks are loaded when they are first needed.
pub struct Ear {
    home: PathBuf,
    open: Mutex<BTreeMap<&'static str, Arc<Models>>>,
    which: Mutex<Option<Arc<lid::Model>>>,
}

fn broken(what: &'static str) -> Error {
    Error(format!("a file for listening is damaged ({what}); remove the language and add it again"))
}

impl Ear {
    pub fn new(home: &Path) -> Self {
        Self { home: home.to_path_buf(), open: Mutex::default(), which: Mutex::default() }
    }

    fn vad(&self) -> Result<Vec<u8>> {
        Ok(std::fs::read(folder(&self.home).join(VAD.name))?)
    }

    fn models(&self, language: &str) -> Result<Arc<Models>> {
        let p = find(&self.home, language)?;
        if !is_ready(&self.home, language) {
            return err(format!(
                "to hear this language, download it once: vina-tts languages add {language} ({} MB)",
                size(&self.home, language)?.div_ceil(1_000_000)
            ));
        }
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = open.get(p.name) {
            return Ok(m.clone());
        }
        let asr = std::fs::read(p.path(&self.home))?;
        let mut m = Models::load(Files { asr: &asr, vad: &self.vad()? }).map_err(broken)?;
        m.set_threads(THREADS.min(std::thread::available_parallelism().map_or(1, |n| n.get())));
        Ok(open.entry(p.name).or_insert(Arc::new(m)).clone())
    }

    /// Which of the languages that are here is spoken.
    fn recognise(&self, samples: &[f32]) -> Result<String> {
        let here: Vec<&str> = PACKS.iter().filter(|p| p.is_here(&self.home)).flat_map(|p| p.name.split('-')).collect();
        match here[..] {
            [] => return err("no language for listening is here yet: vina-tts languages add vi"),
            [only] => return Ok(only.into()),
            _ => {}
        }
        let mut which = self.which.lock().unwrap_or_else(|e| e.into_inner());
        if which.is_none() {
            let data = std::fs::read(folder(&self.home).join(LID.name))
                .map_err(|_| Error("say which language is spoken".into()))?;
            let mut m = lid::Model::from_bytes(&data).map_err(broken)?;
            m.set_vad(&self.vad()?).map_err(broken)?;
            *which = Some(Arc::new(m));
        }
        let model = which.clone().unwrap();
        drop(which);
        Ok(model.detect(samples, &here).map_or_else(|| here[0].into(), |(l, _)| l))
    }

    /// Write down what is said in a mono recording. Without a language, it is
    /// found out among those on this computer.
    pub fn hear(&self, samples: &[f32], rate: usize, language: Option<&str>) -> Result<Heard> {
        let samples = if rate == RATE { samples.to_vec() } else { resample(samples, rate, RATE) };
        let language = match language.map(str::trim).filter(|l| !l.is_empty()) {
            Some(l) => l.to_string(),
            None => self.recognise(&samples)?,
        };
        let models = self.models(&language)?;
        let mut job = Transcription::new(&models, &language, tinyasr::DEFAULT_BEAM).map_err(Error)?;
        // Speech that starts or stops abruptly loses its first or last word.
        const EDGE: f32 = 0.3;
        let edge = [0.0; (EDGE * RATE as f32) as usize];
        job.push(&edge);
        job.push(&samples);
        job.push(&edge);
        job.finish();
        let end = samples.len() as f64 / RATE as f64;
        let at = |s: f32| ((s - EDGE) as f64).clamp(0.0, end);
        let mut heard = Heard { language, ..Default::default() };
        for w in job.flatten() {
            if !w.join && !heard.text.is_empty() {
                heard.text.push(' ');
            }
            heard.text.push_str(&w.text);
            heard.joined.push(w.join);
            heard.words.push(Segment { text: w.text, start: at(w.start), end: at(w.end) });
        }
        Ok(heard)
    }
}

/// The sounds of the words, without what many speakers do not distinguish.
fn sounds(phonemes: &str) -> Vec<String> {
    let word = |w: &str| w.chars().filter(|c| c.is_alphanumeric()).map(|c| if c == 'ɹ' { 'z' } else { c }).collect();
    phonemes.split_whitespace().map(word).filter(|w: &String| !w.is_empty()).collect()
}

/// How many words of what should have been said were heard differently. Both
/// go through the same frontend, so "5/1" and "năm tháng một" are the same.
pub fn misheard(frontend: &Frontend, phonemes: &str, heard: &str) -> usize {
    let (a, b) = (sounds(phonemes), sounds(&frontend.phonemize(heard)));
    changes(&a, &b)
}

/// The least number of parts to change, add or leave out to get `b` from `a`.
pub(crate) fn changes<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut corner = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let best = (corner + (x != y) as usize).min(row[j] + 1).min(row[j + 1] + 1);
            corner = std::mem::replace(&mut row[j + 1], best);
        }
    }
    row[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_language_is_in_a_pack_once_or_has_a_first_choice() {
        let home = Path::new("nowhere");
        assert_eq!(find(home, "vi").unwrap().name, "vi");
        assert_eq!(find(home, "en-US").unwrap().name, "en-es-it-pt");
        assert_eq!(find(home, "KM").unwrap().name, "en-km");
        assert!(find(home, "xx").is_err() && find(home, "").is_err());
        assert!(!is_ready(home, "vi"));
        assert_eq!(size(home, "vi").unwrap(), 36_794_081 + VAD.size);
        assert_eq!(size(home, "en").unwrap(), 32_201_841 + VAD.size + LID.size);
    }

    #[test]
    fn numbers_and_like_sounds_are_not_mistakes() {
        let f = Frontend::new();
        let said = f.phonemize("Ngày năm tháng một, sương rơi trên mặt hồ.");
        assert_eq!(misheard(&f, &said, "ngày 5/1 xương dơi chên mặt hồ"), 0);
        assert_eq!(misheard(&f, &said, "ngày 5/1 sương rơi trên mặt"), 1);
        assert_eq!(misheard(&f, &said, ""), 9);
    }

    #[test]
    #[cfg(feature = "cli")]
    fn gzip_files_are_unpacked() {
        let mut data = vec![0x1f, 0x8b, 8, 8, 0, 0, 0, 0, 0, 3];
        data.extend(b"name\0");
        data.extend(miniz_oxide::deflate::compress_to_vec(b"xin", 6));
        data.extend([0; 8]);
        assert_eq!(unzip(&data).unwrap(), b"xin");
        assert!(unzip(b"nothing").is_err() && unzip(&data[..12]).is_err());
    }

    #[test]
    fn words_become_lines() {
        let word = |text: &str, start: f64| Segment { text: text.into(), start, end: start + 0.3 };
        let heard = Heard {
            words: vec![word("Xin", 0.0), word("chào.", 0.3), word("Tạm", 0.6), word("biệt", 0.9), word("nhé", 3.0)],
            joined: vec![false; 5],
            ..Default::default()
        };
        let lines: Vec<_> = heard.lines().into_iter().map(|l| l.text).collect();
        assert_eq!(lines, ["Xin chào.", "Tạm biệt", "nhé"]);
    }
}
