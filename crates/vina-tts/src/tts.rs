//! Text in, speech out.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Sender, TryRecvError};
use std::sync::{Arc, Mutex, RwLock};

use vina_engine::codec::SAMPLE_RATE;
use vina_engine::dsp::{edge_silence, set_loudness, Stretcher};
use vina_engine::enroll::{cosine, Denoise, Enrolled, Report};
use vina_engine::sample::Sampling;
use vina_engine::speech::Voice;
use vina_engine::tone::{balance, correction, Finish};
use vina_g2p::script::split_sentences;
use vina_g2p::{Boundary, Chunk, Frontend, FrontendOptions};

use crate::engine::{gone, ChunkJob, Command, Engine, Event, Job};
use crate::moods::{at_marks, Mood, MOODS};
use crate::voices::{Library, VoiceInfo, DEFAULT};
use crate::words::Words;
use crate::{err, model, Result};

/// Quieter than this counts as silence, in dB below full scale.
const SILENCE: f32 = -45.0;
/// Bytes of text after which a new line starts a new portion.
const PORTION: usize = 1500;

#[derive(Clone, Debug)]
pub struct Options {
    /// Name of a voice in the library.
    pub voice: String,
    /// Name of a mood for all that has no mark of its own, see [`crate::moods`].
    pub mood: Option<String>,
    /// 0.5 to 2.5; the pitch does not change.
    pub speed: f32,
    /// The same seed always gives the same speech.
    pub seed: u64,
    pub sampling: Sampling,
    /// Bring the result to this loudness in LUFS. Not applied when streaming.
    pub loudness: Option<f32>,
    /// Scales the pauses between sentences and paragraphs.
    pub pause: f32,
    /// Listen to every sentence and read those again that are not understood.
    /// Needs Vietnamese for listening, see [`crate::listen`]. Not applied when
    /// streaming.
    pub check: bool,
    pub frontend: FrontendOptions,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            voice: DEFAULT.into(),
            mood: None,
            speed: 1.0,
            seed: 0,
            sampling: Sampling::default(),
            loudness: None,
            pause: 1.0,
            check: false,
            frontend: FrontendOptions::default(),
        }
    }
}

impl Options {
    fn mood(&self) -> Result<Option<&'static Mood>> {
        let Some(name) = self.mood.as_deref().filter(|m| !m.trim().is_empty()) else { return Ok(None) };
        let known = || MOODS.iter().map(|m| m.name).collect::<Vec<_>>().join(", ");
        Mood::find(name)
            .map(Some)
            .ok_or_else(|| crate::Error(format!("unknown mood \"{name}\"; there are {}", known())))
    }

    pub(crate) fn check(&self) -> Result<()> {
        let s = &self.sampling;
        if !Stretcher::SPEEDS.contains(&self.speed) {
            return err("speed must be between 0.5 and 2.5");
        }
        if !(0.0..=2.0).contains(&s.temperature)
            || !(0.0..=1.0).contains(&s.top_p)
            || !(0.5..=3.0).contains(&s.repetition_penalty)
        {
            return err("temperature must be 0 to 2, top_p 0 to 1 and repetition_penalty 0.5 to 3");
        }
        if !(0.0..=10.0).contains(&self.pause) || self.loudness.is_some_and(|l| !(-60.0..=-5.0).contains(&l)) {
            return err("pause must be 0 to 10 and loudness -60 to -5 LUFS");
        }
        Ok(())
    }
}

const TEST_SENTENCES: [&str; 2] =
    ["Hôm nay trời đẹp, chúng ta cùng ra ngoài đi dạo nhé.", "Cảm ơn bạn đã lắng nghe câu chuyện này."];

/// Read by the finished voice as well, to learn how it sounds: a few sentences
/// alone say more about their vowels than about the voice.
const TONE_SENTENCES: [&str; 4] = [
    "Sáng sớm, mẹ tôi ra chợ mua cá, rau xanh và mấy quả cam chín vàng.",
    "Chị ấy kể rằng con đường về quê bây giờ rộng và sạch hơn trước rất nhiều.",
    "Buổi chiều, lũ trẻ thả diều trên bãi cỏ, tiếng cười vang khắp xóm nhỏ.",
    "Anh hãy suy nghĩ thật kỹ, rồi gọi lại cho tôi vào thứ hai tuần tới.",
];

/// One spoken piece of text and where it is in the audio.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub text: String,
    /// Seconds.
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Speech {
    pub samples: Vec<f32>,
    pub rate: usize,
    pub segments: Vec<Segment>,
}

impl Speech {
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.rate.max(1) as f64
    }
}

/// What is said, by whom, and how loud.
type Line = (Chunk, VoiceInfo, f32);

/// A script split into chunks, ready to be spoken.
///
/// Only the beginning is, in fact. The rest follows while the beginning is
/// being spoken, so that a long script starts as quickly as a short one.
pub struct Prepared {
    chunks: Vec<Line>,
    rest: VecDeque<Portion>,
    frontend: FrontendOptions,
}

/// Tells the engine that a job gets no more chunks.
struct Close<'a>(&'a Tts, u64);

impl Drop for Close<'_> {
    fn drop(&mut self) {
        let _ = self.0.send(Command::More { id: self.1, chunks: Vec::new(), open: false });
    }
}

/// Some lines of a script for one voice.
struct Portion {
    voice: VoiceInfo,
    mood: Option<&'static Mood>,
    text: String,
    /// The paragraph goes on in the next portion.
    cut: bool,
}

impl Portion {
    fn new(voice: VoiceInfo, mood: Option<&'static Mood>) -> Self {
        Self { voice, mood, text: String::new(), cut: false }
    }

    /// The voice in this mood.
    fn speaker(&self) -> VoiceInfo {
        let mut v = self.voice.clone();
        if let Some(m) = self.mood {
            v.voice = Arc::new(Voice { lean: m.direction(), ..(*v.voice).clone() });
        }
        v
    }

    /// Nothing to say so far, though perhaps a pause.
    fn is_blank(&self) -> bool {
        let t = self.text.trim();
        t.is_empty() || (t.starts_with('[') && t.find(']') == Some(t.len() - 1))
    }
}

/// A line cut between sentences, if it is too long for one portion.
fn pieces(line: &str, short: usize) -> Vec<String> {
    if line.len() <= 2 * PORTION {
        return vec![line.to_string()];
    }
    let mut out = vec![String::new()];
    for sentence in split_sentences(line) {
        let last = out.last_mut().unwrap();
        if last.len() + sentence.len() > PORTION && last.len() > short {
            out.push(sentence);
        } else {
            if !last.is_empty() {
                last.push(' ');
            }
            last.push_str(&sentence);
        }
    }
    if out.len() > 1 && out.last().unwrap().len() <= short {
        let end = out.pop().unwrap();
        let last = out.last_mut().unwrap();
        last.push(' ');
        last.push_str(&end);
    }
    out
}

/// The synthesiser. Cheap to share between threads; requests made at the same
/// time are computed together.
pub struct Tts {
    commands: Mutex<Sender<Command>>,
    frontend: Arc<Frontend>,
    #[cfg(feature = "listen")]
    ear: Arc<crate::listen::Ear>,
    library: RwLock<Library>,
    words: RwLock<Words>,
    threads: usize,
    jobs: AtomicU64,
    home: std::path::PathBuf,
}

impl Tts {
    /// Load the model from `home` (see [`crate::home`]).
    pub fn open(home: &Path) -> Result<Self> {
        Self::with_threads(home, 0)
    }

    /// `threads == 0` picks a number that suits this computer.
    pub fn with_threads(home: &Path, threads: usize) -> Result<Self> {
        let net = model::open_speech(home)?;
        let engine = Engine::new(threads, net, home.to_path_buf());
        let threads = engine.pool.threads();
        let (tx, rx) = channel();
        std::thread::Builder::new().name("vina-engine".into()).spawn(move || engine.run(rx))?;
        Ok(Self {
            commands: Mutex::new(tx),
            frontend: Arc::new(Frontend::new()),
            #[cfg(feature = "listen")]
            ear: Arc::new(crate::listen::Ear::new(home)),
            library: RwLock::new(Library::open(home)),
            words: RwLock::new(Words::open(home)),
            threads,
            jobs: AtomicU64::new(0),
            home: home.to_path_buf(),
        })
    }

    /// Remember a text that was spoken badly, to practise it; see
    /// [`crate::practice`].
    pub fn report_mistake(&self, voice: &str, text: &str) -> Result<usize> {
        crate::practice::report(&self.home, &self.frontend, voice, text)
    }

    /// Write down what is said in a mono recording. Without a language, it is
    /// found out among those on this computer; see [`crate::listen`].
    #[cfg(feature = "listen")]
    pub fn hear(&self, samples: &[f32], rate: usize, language: Option<&str>) -> Result<crate::listen::Heard> {
        self.ear.hear(samples, rate, language)
    }

    #[cfg(feature = "listen")]
    fn can_check(&self) -> Result<()> {
        if crate::listen::is_ready(&self.home, "vi") {
            return Ok(());
        }
        err("checking needs Vietnamese for listening, a download of 39 MB: vina-tts languages add vi")
    }

    #[cfg(not(feature = "listen"))]
    fn can_check(&self) -> Result<()> {
        err("this program was built without listening")
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn library(&self) -> Library {
        self.library.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn update_library<T>(&self, f: impl FnOnce(&mut Library) -> Result<T>) -> Result<T> {
        f(&mut self.library.write().unwrap_or_else(|e| e.into_inner()))
    }

    /// How the user wants certain words to be read.
    pub fn words(&self) -> Words {
        self.words.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn update_words<T>(&self, f: impl FnOnce(&mut Words) -> Result<T>) -> Result<T> {
        f(&mut self.words.write().unwrap_or_else(|e| e.into_inner()))
    }

    fn send(&self, c: Command) -> Result<()> {
        self.commands.lock().unwrap_or_else(|e| e.into_inner()).send(c).map_err(|_| gone())
    }

    /// Learn a voice from a mono recording: 3 to 8 seconds, or longer to let
    /// the program pick the best part. It then reads two test sentences with
    /// every version of the voice and keeps the one that sounds most alike.
    pub fn clone_voice(
        &self,
        name: &str,
        samples: Vec<f32>,
        rate: usize,
        denoise: Denoise,
    ) -> Result<(VoiceInfo, Report)> {
        let (out, result) = channel();
        self.send(Command::Enroll { samples, rate, denoise, out })?;
        let Enrolled { voices, target, mut report } = result.recv().map_err(|_| gone())??;

        let voices: Vec<Arc<Voice>> = voices.into_iter().map(Arc::new).collect();
        let takes = self.read_aloud(&voices, &TEST_SENTENCES)?;
        let mut best = (f32::MIN, 0);
        for (i, take) in takes.iter().enumerate() {
            let (out, result) = channel();
            self.send(Command::Identify { samples: take.clone(), out })?;
            let likeness = cosine(&target, &result.recv().map_err(|_| gone())??);
            // The first version reads best; others have to be clearly closer.
            if i == 0 || likeness > best.0 + if best.1 == 0 { report.denoised as u8 as f32 * 0.1 } else { 0.0 } {
                best = (likeness, i);
            }
        }
        report.likeness = best.0;
        report.denoised &= best.1 == 0;
        let voice = VoiceInfo::new(name, (*voices[best.1]).clone())?;
        Ok((self.tune(voice)?, report))
    }

    /// Listen to a voice and correct its sound where it is unusually boomy,
    /// dull or shrill.
    pub fn tune(&self, voice: VoiceInfo) -> Result<VoiceInfo> {
        let mut heard = self.read_aloud(std::slice::from_ref(&voice.voice), &TONE_SENTENCES)?;
        let tone = heard.pop().and_then(|x| balance(&x, SAMPLE_RATE)).map(|b| correction(&b));
        Ok(VoiceInfo { tone, ..voice })
    }

    /// All `sentences` with each of the `voices`, before any correction.
    fn read_aloud(&self, voices: &[Arc<Voice>], sentences: &[&str]) -> Result<Vec<Vec<f32>>> {
        let mut texts = Vec::new();
        for t in sentences {
            let chunks = self.frontend.chunks(t, &FrontendOptions::default()).map_err(crate::Error)?;
            texts.extend(chunks.into_iter().map(|c| c.phonemes));
        }
        let chunks: Vec<ChunkJob> = voices
            .iter()
            .flat_map(|v| texts.iter().map(|t| ChunkJob { phonemes: t.clone(), voice: v.clone() }))
            .collect();
        let mut takes = vec![Vec::new(); chunks.len()];
        let (out, events) = channel();
        self.send(Command::Speak(Job {
            id: self.jobs.fetch_add(1, Ordering::Relaxed),
            open: false,
            chunks,
            sampling: Sampling::default(),
            seed: 1,
            stream: false,
            speed: 1.0,
            out,
        }))?;
        for _ in 0..takes.len() {
            let Event::Audio { index, samples, .. } = events.recv().map_err(|_| gone())?;
            takes[index] = samples;
        }
        Ok(takes.chunks(texts.len()).map(<[_]>::concat).collect())
    }

    /// Check a script and find out who reads what. A line that starts with
    /// `@Name:` switches to that voice until the next one does. A mark such as
    /// `[vui]` sets the mood up to the next one or the end of the line.
    pub fn prepare(&self, script: &str, o: &Options) -> Result<Prepared> {
        o.check()?;
        if o.check {
            self.can_check()?;
        }
        let usual = o.mood()?;
        let library = self.library();
        let main = library.get(&o.voice)?;
        let mut parts = VecDeque::from([Portion::new(main, usual)]);
        let script = self.words().replace(script);
        // Shorter lines are read together with their neighbours.
        let short = 2 * o.frontend.min_chars.max(20);
        let mut after_short = true;
        for line in script.lines() {
            let mut rest = line;
            if let Some((name, text)) = line.trim_start().strip_prefix('@').and_then(|l| l.split_once(':')) {
                if let Some(v) = library.find(name.trim()) {
                    parts.push_back(Portion::new(v.clone(), usual));
                    rest = text;
                }
            }
            let marked = at_marks(rest);
            let (many, mut begun) = (marked.len() > 1, false);
            for (mark, text) in marked {
                if many && text.trim().is_empty() {
                    continue;
                }
                let mood = mark.unwrap_or(usual);
                let part = parts.back_mut().unwrap();
                if part.mood != mood {
                    // A pause in front of a mark is kept for what comes now.
                    let pause = if part.is_blank() { std::mem::take(&mut part.text) } else { String::new() };
                    part.cut = begun;
                    let next = Portion { text: pause, ..Portion::new(part.voice.clone(), mood) };
                    parts.push_back(next);
                }
                for (i, piece) in pieces(text, short).into_iter().enumerate() {
                    let part = parts.back_mut().unwrap();
                    if i > 0 || (part.text.len() + piece.len() > PORTION && !after_short && piece.len() > short) {
                        part.cut = i > 0;
                        let next = Portion::new(part.voice.clone(), mood);
                        parts.push_back(next);
                    }
                    let part = parts.back_mut().unwrap();
                    part.text.push_str(&piece);
                    part.text.push('\n');
                }
                begun = true;
            }
            if !rest.trim().is_empty() {
                after_short = rest.len() <= short;
            }
        }
        let mut script = Prepared { chunks: Vec::new(), rest: parts, frontend: o.frontend.clone() };
        self.more(&mut script)?;
        // Mistakes in a formula should be reported before anything is said.
        while o.frontend.math && !script.rest.is_empty() {
            self.more(&mut script)?;
        }
        if script.chunks.is_empty() {
            return err("there is nothing to read in this text");
        }
        Ok(script)
    }

    /// Turn portions of a script into chunks until there is at least one more,
    /// or nothing left.
    fn more(&self, script: &mut Prepared) -> Result<()> {
        let before = script.chunks.len();
        while script.chunks.len() == before {
            let Some(part) = script.rest.pop_front() else { break };
            let mut chunks = self.frontend.chunks(&part.text, &script.frontend).map_err(crate::Error)?;
            if let Some(last) = chunks.last_mut().filter(|_| part.cut) {
                last.after =
                    if last.text.ends_with(['.', '!', '?', '…']) { Boundary::Sentence } else { Boundary::Minor };
            }
            if chunks.is_empty() {
                continue;
            }
            let (voice, gain) = (part.speaker(), part.mood.map_or(1.0, Mood::gain));
            script.chunks.extend(chunks.into_iter().map(|c| (c, voice.clone(), gain)));
        }
        Ok(())
    }

    /// Text exactly as it will be spoken, for checking pronunciation.
    pub fn preview(&self, script: &str, o: &Options) -> Result<Vec<Chunk>> {
        let mut script = self.prepare(script, o)?;
        while !script.rest.is_empty() {
            self.more(&mut script)?;
        }
        Ok(script.chunks.into_iter().map(|p| p.0).collect())
    }

    pub fn speak(&self, script: &str, o: &Options) -> Result<Speech> {
        let mut samples = Vec::new();
        let segments = self.run(self.prepare(script, o)?, o, false, &mut |x| {
            samples.extend_from_slice(x);
            true
        })?;
        if let Some(l) = o.loudness {
            set_loudness(&mut samples, SAMPLE_RATE, l);
        }
        Ok(Speech { samples, rate: SAMPLE_RATE, segments })
    }

    /// Hand over 48 kHz audio as soon as it exists. Returning `false` stops.
    pub fn stream(&self, script: &str, o: &Options, sink: impl FnMut(&[f32]) -> bool) -> Result<Vec<Segment>> {
        self.stream_prepared(self.prepare(script, o)?, o, sink)
    }

    pub fn stream_prepared(
        &self,
        script: Prepared,
        o: &Options,
        mut sink: impl FnMut(&[f32]) -> bool,
    ) -> Result<Vec<Segment>> {
        self.run(script, o, true, &mut sink)
    }

    fn run(
        &self,
        mut script: Prepared,
        o: &Options,
        stream: bool,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<Vec<Segment>> {
        let (out, events) = channel();
        let jobs = |new: &[Line]| -> Vec<ChunkJob> {
            let job = |(c, v, _): &Line| ChunkJob { phonemes: c.phonemes.clone(), voice: v.voice.clone() };
            new.iter().map(job).collect()
        };
        let id = self.jobs.fetch_add(1, Ordering::Relaxed);
        let check = o.check && !stream;
        // What has to be read again is added at the end, so that has to be known.
        while check && !script.rest.is_empty() {
            self.more(&mut script)?;
        }
        self.send(Command::Speak(Job {
            id,
            chunks: jobs(&script.chunks),
            open: check || !script.rest.is_empty(),
            sampling: o.sampling,
            seed: o.seed,
            stream,
            speed: o.speed,
            out,
        }))?;
        // However this ends, the engine should not wait for more.
        let _close = Close(self, id);
        #[cfg(feature = "listen")]
        let events = if check {
            let commands = self.commands.lock().unwrap_or_else(|e| e.into_inner()).clone();
            crate::proof::check(id, jobs(&script.chunks), events, commands, self.ear.clone(), self.frontend.clone())?
        } else {
            events
        };
        let more = |script: &mut Prepared| {
            let before = script.chunks.len();
            self.more(script)?;
            self.send(Command::More { id, chunks: jobs(&script.chunks[before..]), open: !script.rest.is_empty() })
        };

        let mut joiner = Joiner::new(o);
        let mut early: BTreeMap<usize, (Vec<f32>, bool)> = BTreeMap::new();
        let mut current = 0;
        let filter = |v: &VoiceInfo| v.tone.map(|t| Finish::new(&t, SAMPLE_RATE));
        let mut tone = filter(&script.chunks[0].1);
        while current < script.chunks.len() {
            // Sound comes first, the rest of the script in between.
            let Event::Audio { index, samples, last } = match events.try_recv() {
                Ok(e) => e,
                Err(TryRecvError::Empty) if !script.rest.is_empty() => {
                    more(&mut script)?;
                    continue;
                }
                Err(_) => events.recv().map_err(|_| gone())?,
            };
            let slot = early.entry(index).or_default();
            slot.0.extend(samples);
            slot.1 = last;
            while let Some((samples, last)) = early.remove(&current) {
                let samples = match &mut tone {
                    Some(tone) => tone.push(&samples, last),
                    None => samples,
                };
                let gain = script.chunks[current].2;
                let samples: Vec<f32> = samples.into_iter().map(|x| x * gain).collect();
                joiner.rest(script.chunks[current].0.rest.0);
                let mut audio = joiner.push(&samples);
                if last {
                    if current + 1 == script.chunks.len() && !script.rest.is_empty() {
                        more(&mut script)?;
                    }
                    let end = current + 1 == script.chunks.len();
                    audio.extend(joiner.end_chunk(&script.chunks[current].0, end));
                    joiner.rest(script.chunks[current].0.rest.1);
                    current += 1;
                    tone = script.chunks.get(current).and_then(|p| filter(&p.1));
                }
                if !audio.is_empty() && !sink(&audio) {
                    return Ok(joiner.segments);
                }
                if !last {
                    break;
                }
            }
        }
        let rest = joiner.stretch.finish();
        if !rest.is_empty() {
            sink(&rest);
        }
        Ok(joiner.segments)
    }
}

/// Puts chunks together with natural pauses, and keeps time.
///
/// The network leaves a varying amount of silence around a chunk. What counts
/// is the silence that is heard, so existing silence is part of the pause.
struct Joiner {
    stretch: Stretcher,
    speed: f64,
    pause: f32,
    /// Silence at the end so far, held back until it is known what follows.
    held: Vec<f32>,
    /// Less than one analysis window of input.
    partial: Vec<f32>,
    /// Silence wanted before the next sound; `None` within a chunk.
    gap: Option<usize>,
    /// Samples passed on, before the change of speed.
    sent: usize,
    start: usize,
    segments: Vec<Segment>,
}

const WINDOW: usize = SAMPLE_RATE / 100;

impl Joiner {
    fn new(o: &Options) -> Self {
        Self {
            stretch: Stretcher::new(SAMPLE_RATE, o.speed),
            speed: o.speed as f64,
            pause: o.pause,
            held: Vec::new(),
            partial: Vec::new(),
            gap: Some(SAMPLE_RATE / 20),
            sent: 0,
            start: 0,
            segments: Vec::new(),
        }
    }

    fn emit(&mut self, out: &mut Vec<f32>, x: &[f32]) {
        self.sent += x.len();
        out.extend(self.stretch.push(x));
    }

    fn push(&mut self, x: &[f32]) -> Vec<f32> {
        let mut input = std::mem::take(&mut self.partial);
        input.extend_from_slice(x);
        let whole = input.len() / WINDOW * WINDOW;
        self.partial = input.split_off(whole);
        let (_, tail) = edge_silence(&input, SAMPLE_RATE, SILENCE);
        let sound = input.len() - tail;
        let mut out = Vec::new();
        if sound > 0 {
            let mut lead = std::mem::take(&mut self.held);
            lead.extend_from_slice(&input[..sound]);
            if let Some(gap) = self.gap.take() {
                let (silent, _) = edge_silence(&lead, SAMPLE_RATE, SILENCE);
                // At the very start silence is only removed, never added.
                let most = if self.segments.is_empty() { gap } else { gap + SAMPLE_RATE / 5 };
                if silent > most {
                    lead.drain(..silent - most);
                    fade(&mut lead, false);
                } else if silent < gap && !self.segments.is_empty() {
                    lead.splice(..0, std::iter::repeat_n(0.0, gap - silent));
                }
                self.start = self.sent + silent.clamp(if self.segments.is_empty() { 0 } else { gap }, most);
            }
            self.emit(&mut out, &lead);
        }
        self.held.extend_from_slice(&input[sound..]);
        out
    }

    /// The pause that comes now lasts at least this long.
    fn rest(&mut self, seconds: f32) {
        if let Some(gap) = &mut self.gap {
            *gap = (*gap).max((seconds * SAMPLE_RATE as f32) as usize);
        }
    }

    fn end_chunk(&mut self, chunk: &Chunk, end: bool) -> Vec<f32> {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.partial);
        self.held.extend(rest);
        let at = |n: usize| n as f64 / SAMPLE_RATE as f64 / self.speed;
        let (start, stop) = if self.gap.is_some() { (self.sent, self.sent) } else { (self.start, self.sent) };
        self.segments.push(Segment { text: chunk.source.clone(), start: at(start), end: at(stop) });
        // A little of the natural decay, then the pause.
        let mut held = std::mem::take(&mut self.held);
        held.truncate(SAMPLE_RATE * if end { 25 } else { 15 } / 100);
        fade(&mut held, true);
        if end {
            self.emit(&mut out, &held);
        } else {
            let seconds = match chunk.after {
                Boundary::Paragraph => 0.70,
                Boundary::Sentence => 0.50,
                Boundary::Minor => 0.30,
            };
            // The faster the speech, the more a pause shrinks with it.
            self.gap = Some((seconds * self.pause * SAMPLE_RATE as f32) as usize);
            self.held = held;
        }
        out
    }
}

/// 5 ms ramp, so that a cut never clicks.
fn fade(x: &mut [f32], out: bool) {
    let n = (SAMPLE_RATE / 200).min(x.len());
    for i in 0..n {
        let k = i as f32 / n as f32;
        let j = if out { x.len() - 1 - i } else { i };
        x[j] *= k * k * (3.0 - 2.0 * k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(after: Boundary) -> Chunk {
        Chunk { source: "x".into(), text: "x".into(), phonemes: "x".into(), rest: (0.0, 0.0), after }
    }
    fn sound(lead: usize, n: usize, tail: usize) -> Vec<f32> {
        let mut x = vec![0.0; lead];
        x.extend((0..n).map(|i| (i as f32 * 0.1).sin() * 0.5));
        x.extend(vec![0.0; tail]);
        x
    }

    #[test]
    fn pauses_count_the_silence_that_is_there() {
        for (tail, lead) in [(0, 0), (4800, 4800), (2400, 9600), (48_000, 48_000)] {
            for piece in [977, 1_000_000] {
                let mut j = Joiner::new(&Options::default());
                let mut out = Vec::new();
                for (i, (x, after)) in
                    [(sound(9600, 24_000, tail), Boundary::Sentence), (sound(lead, 24_000, 0), Boundary::Sentence)]
                        .iter()
                        .enumerate()
                {
                    x.chunks(piece).for_each(|p| out.extend(j.push(p)));
                    out.extend(j.end_chunk(&chunk(*after), i == 1));
                }
                let second = (j.segments[1].start * 48_000.0) as usize;
                let first = (j.segments[0].end * 48_000.0) as usize;
                let gap = second - first;
                assert!((23_500..=34_100).contains(&gap), "{tail} {lead} {piece}: {gap}");
                assert!(j.segments[0].start <= 0.051);
                assert!(out[first + 1000..second - 1000].iter().all(|v| v.abs() < 1e-3));
                assert!(out[second + 480..second + 2000].iter().any(|v| v.abs() > 0.3));
            }
        }
    }

    #[test]
    fn long_lines_are_cut_between_sentences() {
        let line = "Hôm nay trời đẹp, chúng ta cùng đi chơi nhé. ".repeat(200) + "Vâng.";
        let cut = pieces(&line, 40);
        assert!(cut.len() > 4);
        assert!(cut.iter().all(|p| p.ends_with('.') && p.len() > 40 && p.len() < PORTION + 200));
        assert_eq!(cut.join(" "), line);
        assert_eq!(pieces("Một câu ngắn.", 40), ["Một câu ngắn."]);
        // Nothing to cut at: left as it is.
        assert_eq!(pieces(&"a".repeat(9000), 40).concat().trim(), "a".repeat(9000));
    }

    #[test]
    fn silent_chunks_are_harmless() {
        let mut j = Joiner::new(&Options::default());
        j.push(&[0.0; 5000]);
        j.end_chunk(&chunk(Boundary::Minor), false);
        j.push(&[]);
        j.end_chunk(&chunk(Boundary::Minor), true);
        assert_eq!(j.segments.len(), 2);
    }

    #[test]
    fn options_are_checked() {
        assert!(Options::default().check().is_ok());
        assert!(Options { speed: 9.0, ..Default::default() }.check().is_err());
        assert!(Options { speed: f32::NAN, ..Default::default() }.check().is_err());
    }
}
