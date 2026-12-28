//! Subtitles: writing them for speech, and speaking them on time.

use vina_engine::dsp::{change_speed, edge_silence};

use crate::{err, Options, Result, Segment, Speech, Tts};

/// Longest subtitle, in characters; longer segments are split.
const MAX_CHARS: usize = 84;
/// Fastest a line may be read to fit its slot.
const MAX_HURRY: f32 = 1.6;

fn stamp(s: f64, comma: char) -> String {
    let ms = (s.max(0.0) * 1000.0).round() as u64;
    format!("{:02}:{:02}:{:02}{comma}{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

/// Break long segments at punctuation or spaces, sharing out the time by
/// length.
pub fn cues(segments: &[Segment]) -> Vec<Segment> {
    let mut out = Vec::new();
    for s in segments {
        let words: Vec<&str> = s.text.split_whitespace().collect();
        let total: usize = words.iter().map(|w| w.chars().count() + 1).sum();
        if total == 0 {
            continue;
        }
        let pieces = total.div_ceil(MAX_CHARS);
        let goal = total / pieces;
        let mut lines: Vec<(String, usize)> = vec![(String::new(), 0)];
        for (i, w) in words.iter().enumerate() {
            let line = lines.last_mut().unwrap();
            if !line.0.is_empty() {
                line.0.push(' ');
            }
            line.0.push_str(w);
            line.1 += w.chars().count() + 1;
            let stop = w.ends_with([',', ';', ':', '.', '!', '?', '…']);
            let left: usize = words[i + 1..].iter().map(|w| w.chars().count() + 1).sum();
            if pieces > 1 && left > 12 && (line.1 >= goal || (stop && line.1 * 3 >= goal * 2)) {
                lines.push(Default::default());
            }
        }
        let mut done = 0;
        for (text, len) in lines {
            let at = |n: usize| s.start + (s.end - s.start) * n as f64 / total as f64;
            out.push(Segment { text, start: at(done), end: at(done + len) });
            done += len;
        }
    }
    out
}

pub fn write_srt(segments: &[Segment]) -> String {
    let one = |(i, c): (usize, &Segment)| {
        format!("{}\n{} --> {}\n{}\n\n", i + 1, stamp(c.start, ','), stamp(c.end, ','), c.text)
    };
    cues(segments).iter().enumerate().map(one).collect()
}

pub fn write_vtt(segments: &[Segment]) -> String {
    let one = |c: &Segment| format!("{} --> {}\n{}\n\n", stamp(c.start, '.'), stamp(c.end, '.'), c.text);
    std::iter::once("WEBVTT\n\n".to_string()).chain(cues(segments).iter().map(one)).collect()
}

fn time(s: &str) -> Option<f64> {
    let s = s.split_whitespace().next()?.replace(',', ".");
    s.split(':').try_fold(0.0, |t, p| p.parse::<f64>().ok().filter(|p| (0.0..1e6).contains(p)).map(|p| t * 60.0 + p))
}

/// Read SRT or WebVTT.
pub fn parse(text: &str) -> Result<Vec<Segment>> {
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let mut out: Vec<Segment> = Vec::new();
    for block in text.split("\n\n") {
        let mut lines = block.lines().skip_while(|l| !l.contains("-->"));
        let Some((a, b)) = lines.next().and_then(|l| l.split_once("-->")) else { continue };
        let (Some(start), Some(end)) = (time(a), time(b)) else {
            return err(format!("bad subtitle time: {}", block.lines().next().unwrap_or_default()));
        };
        let mut words = String::new();
        let mut tag = false;
        for c in lines.collect::<Vec<_>>().join(" ").chars() {
            match c {
                '<' => tag = true,
                '>' if tag => tag = false,
                c if !tag => words.push(c),
                _ => {}
            }
        }
        if !words.trim().is_empty() {
            out.push(Segment { text: words.trim().to_string(), start, end: end.max(start) });
        }
    }
    if out.is_empty() {
        return err("no subtitles found");
    }
    out.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(out)
}

/// Read each subtitle at its time. A line too long for its slot is read
/// faster, and pushes the following ones back only if that is not enough.
pub fn speak(tts: &Tts, subtitles: &[Segment], o: &Options, mut progress: impl FnMut(usize)) -> Result<Speech> {
    // The lines of a group are computed together, each as its own request.
    let mut lines: Vec<Speech> = Vec::with_capacity(subtitles.len());
    let o1 = Options { loudness: None, ..o.clone() };
    for group in subtitles.chunks(8) {
        let made: Vec<Result<Speech>> = std::thread::scope(|s| {
            let run: Vec<_> = group.iter().map(|c| s.spawn(|| tts.speak(&c.text, &o1))).collect();
            run.into_iter().map(|h| h.join().unwrap_or_else(|_| err("a subtitle could not be read"))).collect()
        });
        for m in made {
            lines.push(m?);
        }
        progress(lines.len());
    }
    let rate = lines[0].rate;
    let mut out = Speech { rate, ..Default::default() };
    for (i, (cue, line)) in subtitles.iter().zip(lines).enumerate() {
        let (lead, tail) = edge_silence(&line.samples, rate, -45.0);
        let mut x = line.samples[lead..line.samples.len() - tail.min(line.samples.len() - lead)].to_vec();
        let start = ((cue.start * rate as f64) as usize).max(out.samples.len());
        let slot = subtitles.get(i + 1).map_or(f64::MAX, |n| n.start - start as f64 / rate as f64 - 0.05);
        let hurry = (x.len() as f64 / rate as f64 / slot.max(0.1)) as f32;
        if hurry > 1.0 {
            x = change_speed(&x, rate, hurry.min(MAX_HURRY));
        }
        out.samples.resize(start, 0.0);
        out.samples.extend(x);
        let at = |n: usize| n as f64 / rate as f64;
        out.segments.push(Segment { text: cue.text.clone(), start: at(start), end: at(out.samples.len()) });
    }
    if let Some(l) = o.loudness {
        vina_engine::dsp::set_loudness(&mut out.samples, rate, l);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let s = vec![
            Segment { text: "Xin chào.".into(), start: 0.05, end: 1.2 },
            Segment { text: "Câu thứ hai".into(), start: 3661.5, end: 3662.0 },
        ];
        let text = write_srt(&s);
        assert!(text.contains("1\n00:00:00,050 --> 00:00:01,200\nXin chào.\n\n2\n01:01:01,500"));
        assert_eq!(parse(&text).unwrap(), s);
        assert_eq!(parse(&write_vtt(&s)).unwrap(), s);
        assert_eq!(parse("1\r\n00:00:01,000 --> 00:00:02,000\r\n<i>A</i>\r\nB\r\n").unwrap()[0].text, "A B");
        assert!(parse("hello").is_err());
        assert!(parse("1\nxx --> yy\nA").is_err());
    }

    #[test]
    fn long_segments_are_split_in_order() {
        let text = "Một hai ba bốn năm, sáu bảy tám chín mười. ".repeat(6);
        let c = cues(&[Segment { text: text.clone(), start: 1.0, end: 13.0 }]);
        assert!(c.len() >= 3 && c.iter().all(|c| c.text.chars().count() <= MAX_CHARS + 12), "{c:?}");
        assert_eq!(c.iter().map(|c| c.text.as_str()).collect::<Vec<_>>().join(" "), text.trim());
        assert!(c.windows(2).all(|w| (w[0].end - w[1].start).abs() < 1e-9));
        assert!((c.last().unwrap().end - 13.0).abs() < 1e-9);
    }
}
