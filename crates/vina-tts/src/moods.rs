//! Moods: `[vui]`, `[buồn]`, `[giận]`, `[ngạc nhiên]`, `[dịu dàng]`.
//!
//! The network speaks a mood by itself, the finished sound is not touched
//! except for its level. A mood is one direction of 768 numbers that is added
//! to what the network knows of the speaker. The directions were learnt from
//! takes of the model itself: those that sounded most like the mood, as told
//! by pitch, melody, loudness, brightness and pace, against those that did
//! least, among takes that were clear and still in the right voice.

use std::borrow::Cow;

use unicode_normalization::UnicodeNormalization;
use vina_engine::speech::HIDDEN;

/// One direction per mood, little-endian `f32`, in the order of [`MOODS`].
static DIRECTIONS: &[u8] = include_bytes!("../data/moods.bin");

#[derive(Debug, PartialEq)]
pub struct Mood {
    pub name: &'static str,
    /// Other names, the first one English.
    aliases: &'static [&'static str],
    /// Softer than usual, in dB. Never louder, there is no room for that.
    level: f32,
}

pub static MOODS: [Mood; 5] = [
    Mood { name: "vui", aliases: &["happy", "vui vẻ"], level: 0.0 },
    Mood { name: "buồn", aliases: &["sad", "buồn bã"], level: -2.0 },
    Mood { name: "giận", aliases: &["angry", "tức giận", "giận dữ"], level: 0.0 },
    Mood { name: "ngạc nhiên", aliases: &["surprised", "bất ngờ"], level: 0.0 },
    Mood { name: "dịu dàng", aliases: &["gentle", "nhẹ nhàng"], level: -2.5 },
];
/// Ends a mood.
const PLAIN: [&str; 3] = ["bình thường", "neutral", "thường"];

impl Mood {
    pub fn find(name: &str) -> Option<&'static Mood> {
        let name = tidy(name);
        MOODS.iter().find(|m| m.name == name || m.aliases.contains(&name.as_str()))
    }

    pub(crate) fn direction(&self) -> Vec<f32> {
        let i = MOODS.iter().position(|m| m == self).unwrap_or(0);
        let numbers = DIRECTIONS.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        numbers.skip(i * HIDDEN).take(HIDDEN).collect()
    }

    pub(crate) fn gain(&self) -> f32 {
        10f32.powf(self.level / 20.0)
    }
}

fn tidy(name: &str) -> String {
    name.nfc().collect::<String>().to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A line cut at its marks: every piece with the mood asked for in front of
/// it, `Some(None)` to end one. Other words in brackets are left alone.
pub(crate) fn at_marks(line: &str) -> Vec<(Option<Option<&'static Mood>>, &str)> {
    let (mut out, mut mark, mut start, mut from) = (Vec::new(), None, 0, 0);
    while let Some(open) = line[from..].find('[').map(|i| from + i) {
        let Some(close) = line[open..].find(']').map(|i| open + i) else { break };
        let name = &line[open + 1..close];
        let mood = Mood::find(name);
        if mood.is_some() || PLAIN.contains(&tidy(name).as_str()) {
            out.push((mark, &line[start..open]));
            (mark, start, from) = (Some(mood), close + 1, close + 1);
        } else {
            from = open + 1;
        }
    }
    out.push((mark, &line[start..]));
    out
}

/// The text without its marks.
pub fn without_marks(text: &str) -> Cow<'_, str> {
    let pieces = at_marks(text);
    match &pieces[..] {
        [_] => text.into(),
        _ => pieces.iter().map(|p| p.1).collect::<String>().into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_directions() {
        assert_eq!(DIRECTIONS.len(), MOODS.len() * HIDDEN * 4);
        for m in &MOODS {
            assert_eq!(Mood::find(m.name), Some(m));
            let size = m.direction().iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((1.0..8.0).contains(&size), "{} {size}", m.name);
        }
        assert_eq!(Mood::find(" Ngạc  NHIÊN "), Mood::find("surprised"));
        assert_eq!(Mood::find(&"buồn".nfd().collect::<String>()).unwrap().name, "buồn");
        assert!(Mood::find("đói").is_none());
    }

    #[test]
    fn marks_cut_a_line() {
        let read = |s| at_marks(s).iter().map(|p| (p.0.map(|m| m.map(|m| m.name)), p.1.trim())).collect::<Vec<_>>();
        assert_eq!(read("Xem mục [1] và [nghỉ 1s] nhé [ơ"), [(None, "Xem mục [1] và [nghỉ 1s] nhé [ơ")]);
        assert_eq!(
            read("Chào. [vui] Đỗ rồi! [bình thường] Ừ."),
            [(None, "Chào."), (Some(Some("vui")), "Đỗ rồi!"), (Some(None), "Ừ.")]
        );
        assert_eq!(read("[[sad] Ôi"), [(None, "["), (Some(Some("buồn")), "Ôi")]);
        assert_eq!(without_marks("[vui]Chào [1]."), "Chào [1].");
    }
}
