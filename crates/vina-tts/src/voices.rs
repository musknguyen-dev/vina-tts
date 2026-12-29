//! The voice library: 25 built-in voices plus your own.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};
use unicode_normalization::UnicodeNormalization;
use vina_engine::codec::{CODEBOOKS, CODEBOOK_SIZE};
use vina_engine::speech::{Frame, Voice, SPEAKER_DIM};
use vina_engine::tone::{Tone, BANDS, MOST};

use crate::{err, Error, Result};

static BUILT_IN: &[u8] = include_bytes!("../data/voices.json.z");
pub const DEFAULT: &str = "Hải Đăng";

#[derive(Clone, Debug)]
pub struct VoiceInfo {
    pub name: String,
    /// `male` or `female`; empty when unknown.
    pub gender: String,
    /// `north`, `central` or `south`; empty when unknown.
    pub region: String,
    /// `natural`, `story` or `news`; empty when unknown.
    pub style: String,
    pub aliases: Vec<String>,
    /// Made by the user rather than built in.
    pub custom: bool,
    /// Correction of the sound, for voices made from recordings.
    pub tone: Option<Tone>,
    pub voice: Arc<Voice>,
}

/// `Trúc Ly` -> `truc-ly`: how names are compared and turned into file names.
pub fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.to_lowercase().replace('đ', "d").nfd() {
        if c.is_alphanumeric() {
            out.push(c);
        } else if !unicode_normalization::char::is_combining_mark(c) && !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

impl VoiceInfo {
    pub fn new(name: &str, voice: Voice) -> Result<Self> {
        let name = name.trim();
        if slug(name).is_empty() || name.chars().count() > 60 || name.chars().any(char::is_control) {
            return err("a voice name needs 1 to 60 characters with at least one letter or digit");
        }
        let empty = String::new;
        Ok(Self {
            name: name.into(),
            gender: empty(),
            region: empty(),
            style: empty(),
            aliases: vec![],
            custom: true,
            tone: None,
            voice: Arc::new(voice),
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "format": "vina-voice-1",
            "name": self.name,
            "gender": self.gender,
            "region": self.region,
            "style": self.style,
            "tone": self.tone,
            "speaker": self.voice.speaker,
            "codes": self.voice.reference,
        })
    }

    pub fn from_json(v: &Value) -> Result<Self> {
        let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
        let speaker: Option<Vec<f32>> =
            v["speaker"].as_array().and_then(|a| a.iter().map(|x| x.as_f64().map(|x| x as f32)).collect());
        let frame = |f: &Value| -> Option<Frame> {
            let f = f.as_array().filter(|f| f.len() == CODEBOOKS)?;
            let mut out = [0; CODEBOOKS];
            for (o, c) in out.iter_mut().zip(f) {
                *o = c.as_u64().filter(|c| (*c as usize) < CODEBOOK_SIZE)? as u16;
            }
            Some(out)
        };
        let codes: Option<Vec<Frame>> = v["codes"].as_array().and_then(|a| a.iter().map(frame).collect());
        let (Some(speaker), Some(reference)) = (speaker, codes) else { return err("not a voice file") };
        // The network sees at most 1024 positions, text and speech included.
        if speaker.len() != SPEAKER_DIM || speaker.iter().any(|v| !v.is_finite()) || reference.len() > 150 {
            return err("not a usable voice file");
        }
        let tone: Option<Vec<f32>> =
            v["tone"].as_array().map(|a| a.iter().map(|g| g.as_f64().map_or(f32::NAN, |g| g as f32)).collect());
        let tone = match tone.map(Tone::try_from) {
            None => None,
            Some(Ok(t)) if t.iter().all(|g| g.abs() <= MOST) => Some(t),
            Some(_) => return err("not a usable voice file"),
        };
        let aliases = v["aliases"].as_array().into_iter().flatten().filter_map(|a| a.as_str().map(String::from));
        Ok(Self {
            gender: s("gender"),
            region: s("region"),
            style: s("style"),
            aliases: aliases.collect(),
            tone,
            ..Self::new(&s("name"), Voice { speaker, reference, lean: Vec::new() })?
        })
    }

    /// Like [`Self::to_json`] without the numbers, for listings.
    pub fn summary(&self) -> Value {
        json!({
            "id": slug(&self.name), "name": self.name, "gender": self.gender,
            "region": self.region, "style": self.style, "custom": self.custom,
        })
    }
}

/// Mix the character of several voices. The rhythm comes from the voice with
/// the largest weight.
pub fn blend(name: &str, parts: &[(VoiceInfo, f32)]) -> Result<VoiceInfo> {
    let total: f32 = parts.iter().map(|p| p.1).sum();
    if parts.len() < 2 || parts.iter().any(|p| !(p.1.is_finite() && p.1 > 0.0)) {
        return err("blending needs at least two voices with positive weights");
    }
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    let mut speaker = vec![0f32; SPEAKER_DIM];
    let mut size = 0.0;
    for (v, w) in parts {
        let n = norm(&v.voice.speaker);
        size += n * w / total;
        speaker.iter_mut().zip(&v.voice.speaker).for_each(|(s, x)| *s += x / n * w / total);
    }
    // Averaging shortens the vector; restore the usual length.
    let k = size / norm(&speaker);
    speaker.iter_mut().for_each(|s| *s *= k);
    let lead = &parts.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
    let same = |f: fn(&VoiceInfo) -> &String| {
        if parts.iter().all(|p| f(&p.0) == f(lead)) {
            f(lead).clone()
        } else {
            String::new()
        }
    };
    Ok(VoiceInfo {
        gender: same(|v| &v.gender),
        region: same(|v| &v.region),
        style: lead.style.clone(),
        tone: parts.iter().any(|p| p.0.tone.is_some()).then(|| {
            std::array::from_fn(|b| parts.iter().map(|p| p.0.tone.unwrap_or([0.0; BANDS])[b] * p.1 / total).sum())
        }),
        ..VoiceInfo::new(name, Voice { speaker, reference: lead.voice.reference.clone(), lean: Vec::new() })?
    })
}

#[derive(Clone)]
pub struct Library {
    voices: Vec<VoiceInfo>,
    dir: PathBuf,
}

impl Library {
    /// The built-in voices and those saved under `home`.
    pub fn open(home: &Path) -> Self {
        static PRESETS: std::sync::OnceLock<Vec<VoiceInfo>> = std::sync::OnceLock::new();
        let presets = PRESETS.get_or_init(|| {
            let json = miniz_oxide::inflate::decompress_to_vec_zlib(BUILT_IN).expect("embedded voices");
            let list: Value = serde_json::from_slice(&json).expect("embedded voices");
            let one = |v| VoiceInfo { custom: false, ..VoiceInfo::from_json(v).expect("embedded voices") };
            list.as_array().expect("embedded voices").iter().map(one).collect()
        });
        let dir = home.join("voices");
        let mut own: Vec<VoiceInfo> = std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|f| f.path().extension().is_some_and(|e| e == "json"))
            .filter_map(|f| load(&f.path()).ok())
            .collect();
        own.sort_by_key(|v| slug(&v.name));
        own.extend(presets.iter().cloned());
        Self { voices: own, dir }
    }

    /// Your own voices first, then the built-in ones, editors' picks leading.
    pub fn voices(&self) -> &[VoiceInfo] {
        &self.voices
    }

    /// By name, ignoring case, tone marks and punctuation.
    pub fn find(&self, name: &str) -> Option<&VoiceInfo> {
        let want = slug(name);
        let by = |f: &dyn Fn(&VoiceInfo) -> bool| self.voices.iter().find(|v| f(v));
        by(&|v| v.name == name)
            .or_else(|| by(&|v| slug(&v.name) == want))
            .or_else(|| by(&|v| v.aliases.iter().any(|a| slug(a) == want)))
    }

    /// A voice by name, or a `.json` voice file.
    pub fn get(&self, name: &str) -> Result<VoiceInfo> {
        if let Some(v) = self.find(name) {
            return Ok(v.clone());
        }
        err(format!("there is no voice called \"{name}\"; `vina-tts voices` lists them"))
    }

    pub fn save(&mut self, v: VoiceInfo) -> Result<PathBuf> {
        if self.voices.iter().any(|o| !o.custom && slug(&o.name) == slug(&v.name)) {
            return err(format!("\"{}\" is the name of a built-in voice", v.name));
        }
        std::fs::create_dir_all(&self.dir)?;
        let path = self.dir.join(format!("{}.json", slug(&v.name)));
        let tmp = path.with_extension("part");
        std::fs::write(&tmp, v.to_json().to_string())?;
        std::fs::rename(&tmp, &path)?;
        self.voices.retain(|o| slug(&o.name) != slug(&v.name));
        self.voices.insert(0, v);
        Ok(path)
    }

    /// Delete one of your own voices.
    pub fn remove(&mut self, name: &str) -> Result<()> {
        let Some(v) = self.find(name).filter(|v| v.custom) else {
            return err(format!("\"{name}\" is not one of your own voices"));
        };
        let id = slug(&v.name);
        // The file may have been renamed by hand, so look inside.
        for f in std::fs::read_dir(&self.dir)?.flatten() {
            if load(&f.path()).is_ok_and(|v| slug(&v.name) == id) {
                std::fs::remove_file(f.path())?;
            }
        }
        self.voices.retain(|o| !(o.custom && slug(&o.name) == id));
        Ok(())
    }
}

/// Read a voice file.
pub fn load(path: &Path) -> Result<VoiceInfo> {
    let data = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let v = serde_json::from_slice(&data).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    VoiceInfo::from_json(&v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_voices_can_be_found_loosely() {
        let lib = Library::open(Path::new("does-not-exist"));
        assert_eq!(lib.voices().len(), 25);
        for name in ["Hải Đăng", "hai dang", "HAI_DANG", "hai-dang", "Minh Quân"] {
            assert_eq!(lib.get(name).unwrap().name, DEFAULT, "{name}");
        }
        assert_eq!(lib.get("adam").unwrap().name, "Adam");
        assert_eq!(lib.get("adam bua").unwrap().name, "Adam bựa");
        assert!(lib.get("nobody").is_err());
        let ids: std::collections::HashSet<_> = lib.voices().iter().map(|v| slug(&v.name)).collect();
        assert_eq!(ids.len(), 25);
    }

    #[test]
    fn own_voices_are_saved_blended_and_removed() {
        let home = std::env::temp_dir().join(format!("vina-voices-{}", std::process::id()));
        let mut lib = Library::open(&home);
        let parts = [(lib.get("adam").unwrap(), 1.0), (lib.get("thai son").unwrap(), 3.0)];
        let mut v = blend("Giọng Của Tôi", &parts).unwrap();
        assert_eq!(v.tone, None);
        v.tone = Some([-1.5, 0.0, 0.0, 7.5, 0.0, 2.0]);
        assert_eq!(blend("x", &[(v.clone(), 1.0), (parts[0].0.clone(), 1.0)]).unwrap().tone.unwrap()[3], 3.75);
        assert_eq!(v.voice.reference, parts[1].0.voice.reference);
        assert_eq!((v.gender.as_str(), v.region.as_str()), ("male", "south"));
        let path = lib.save(v.clone()).unwrap();
        assert!(path.ends_with("giong-cua-toi.json"));
        let again = Library::open(&home).get("giong cua toi").unwrap();
        assert!(again.custom && *again.voice == *v.voice && again.tone == v.tone);
        assert!(lib.save(VoiceInfo { name: "Adam".into(), ..v.clone() }).is_err());
        assert!(lib.remove("adam").is_err());
        lib.remove("Giọng của tôi").unwrap();
        assert!(Library::open(&home).get("giong cua toi").is_err());
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn bad_voice_files_are_rejected() {
        let mut v = Library::open(Path::new("none")).voices()[0].to_json();
        assert!(VoiceInfo::from_json(&v).is_ok());
        for bad in [json!([1.0]), json!([0, 0, 0, 0, 0, 99])] {
            v["tone"] = bad;
            assert!(VoiceInfo::from_json(&v).is_err());
        }
        v["tone"] = json!(null);
        assert!(VoiceInfo::from_json(&v).is_ok());
        v["codes"][0][0] = json!(1024);
        assert!(VoiceInfo::from_json(&v).is_err());
        assert!(VoiceInfo::from_json(&json!({"name": "x"})).is_err());
        assert!(slug("../../etc").chars().all(|c| c.is_alphanumeric() || c == '-'));
    }
}
