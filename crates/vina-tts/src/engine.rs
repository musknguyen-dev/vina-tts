//! The thread that owns the networks.
//!
//! Every request in progress is a list of chunks. Up to [`MAX_BATCH`] chunks,
//! from one request or from many, advance together one audio frame at a time:
//! a step for six chunks reads the weights from memory once instead of six
//! times, and memory is what limits the speed of these networks.

use std::cell::OnceCell;
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use vina_engine::codec::{DecoderState, SAMPLE_RATE};
use vina_engine::enroll::{Denoise, Enrolled, Enroller};
use vina_engine::pool::Pool;
use vina_engine::sample::Sampling;
use vina_engine::speech::{Utterance, Voice};
use vina_g2p::script::{spoken_len, syllables};

use crate::model::{open_enroller, SpeechNet};
use crate::{Error, Result};

/// Chunks advancing together. More would cost memory without adding speed.
const MAX_BATCH: usize = 8;
/// The network was trained on up to 24 s per chunk (12.5 frames a second).
const MAX_FRAMES: usize = 300;
const RETRIES: u64 = 2;
/// Frames in the first piece of a chunk that is sent before it is finished.
const FIRST_PIECE: usize = 5;
/// Audio in hand, in seconds, below which a listener comes before everything
/// else, and above which there is plenty of time for other work.
const TIGHT: f32 = 0.4;
const COMFORTABLE: f32 = 1.5;
/// Prompt rows read along with a frame when a listener is in between, and
/// when all are comfortable. A row costs about 1/40 of a frame.
const FEW_ROWS: usize = 24;
const MANY_ROWS: usize = 96;

pub struct ChunkJob {
    pub phonemes: String,
    pub voice: Arc<Voice>,
}

pub enum Event {
    /// Samples of chunk `index`, in order. Chunks may interleave.
    Audio { index: usize, samples: Vec<f32>, last: bool },
}

pub struct Job {
    /// Different for every job.
    pub id: u64,
    pub chunks: Vec<ChunkJob>,
    /// [`Command::More`] will bring further chunks.
    pub open: bool,
    pub sampling: Sampling,
    pub seed: u64,
    /// Send audio while a chunk is still being generated.
    pub stream: bool,
    /// How fast the listener gets through the audio.
    pub speed: f32,
    pub out: Sender<Event>,
}

pub enum Command {
    Speak(Job),
    /// Further chunks of a job, and whether even more will follow.
    More {
        id: u64,
        chunks: Vec<ChunkJob>,
        open: bool,
    },
    Enroll {
        samples: Vec<f32>,
        rate: usize,
        denoise: Denoise,
        out: Sender<Result<Enrolled>>,
    },
    /// The speaker embedding of 48 kHz speech.
    Identify {
        samples: Vec<f32>,
        out: Sender<Result<Vec<f32>>>,
    },
}

struct Running {
    id: u64,
    open: bool,
    /// Chunks received so far.
    count: usize,
    chunks: VecDeque<(usize, ChunkJob)>,
    sampling: Sampling,
    seed: u64,
    stream: bool,
    /// Nothing has been sent yet: give this request the machine's attention.
    waiting: bool,
    lead: Lead,
    out: Sender<Event>,
}

/// How much audio a listener has in hand, supposing they started to play the
/// moment the first piece arrived.
struct Lead {
    since: Option<Instant>,
    speed: f32,
    /// The chunk being played as far as can be told: all before it are sent.
    current: usize,
    /// Samples of the chunks before `current`.
    before: usize,
    /// Samples sent of `current` and later chunks, and whether that was all.
    sent: BTreeMap<usize, (usize, bool)>,
}

impl Lead {
    fn new(speed: f32) -> Self {
        Self { since: None, speed, current: 0, before: 0, sent: BTreeMap::new() }
    }

    fn add(&mut self, index: usize, samples: usize, last: bool) {
        if index == 0 {
            self.since.get_or_insert_with(Instant::now);
        }
        let e = self.sent.entry(index).or_default();
        *e = (e.0 + samples, last);
        while let Some((samples, true)) = self.sent.get(&self.current) {
            self.before += samples;
            self.sent.remove(&self.current);
            self.current += 1;
        }
    }

    fn is_tight(&self) -> bool {
        self.seconds().is_some_and(|s| s < TIGHT)
    }

    /// Seconds in hand; `None` before the first sound.
    fn seconds(&self) -> Option<f32> {
        let have = self.before + self.sent.get(&self.current).map_or(0, |s| s.0);
        Some(have as f32 / SAMPLE_RATE as f32 / self.speed - self.since?.elapsed().as_secs_f32())
    }
}

struct Active {
    job: usize,
    index: usize,
    chunk: ChunkJob,
    ids: Vec<u32>,
    utterance: Utterance,
    attempt: u64,
    /// Audio of the best attempt so far, with how far off it was.
    best: Option<(usize, Vec<f32>)>,
    /// Set once audio has been sent early.
    decoder: Option<DecoderState>,
    decoded: usize,
}

/// Length limit for a chunk. The network now and then fails to stop and
/// babbles on; text of a known length bounds how long speech can be.
pub(crate) fn frame_limit(phonemes: &str) -> usize {
    let len = spoken_len(phonemes);
    let cap = 24 + 2 * len;
    let n = syllables(phonemes);
    let cap = if (1..=4).contains(&n) && len <= 24 * n { cap.min(13 + 5 * (n - 1)) } else { cap };
    cap.min(MAX_FRAMES)
}

/// Separate bursts of sound: a rough syllable count for very short speech.
fn bursts(x: &[f32]) -> usize {
    let win = SAMPLE_RATE / 100;
    let rms: Vec<f32> = x.chunks(win).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt()).collect();
    let floor = rms.iter().copied().fold(0.0, f32::max) * 10f32.powf(-18.0 / 20.0);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, _) in rms.iter().enumerate().filter(|(_, r)| **r > floor) {
        match runs.last_mut() {
            Some(r) if i - r.1 <= 6 => r.1 = i,
            _ => runs.push((i, i)),
        }
    }
    runs.iter().filter(|(a, b)| b - a + 1 >= 3).count()
}

pub struct Engine {
    pub pool: Pool,
    pub net: SpeechNet,
    pub home: PathBuf,
    enroller: OnceCell<Enroller>,
}

impl Engine {
    pub fn new(pool: Pool, net: SpeechNet, home: PathBuf) -> Self {
        Self { pool, net, home, enroller: OnceCell::new() }
    }

    pub fn run(self, inbox: Receiver<Command>) {
        let mut jobs: Vec<Option<Running>> = Vec::new();
        let mut active: Vec<Active> = Vec::new();
        let mut steps = 0u64;
        loop {
            let idle = active.is_empty() && jobs.iter().flatten().all(|j| j.chunks.is_empty());
            let mut next = if idle {
                match inbox.recv() {
                    Ok(c) => Some(c),
                    Err(_) => return,
                }
            } else {
                inbox.try_recv().ok()
            };
            while let Some(command) = next {
                match command {
                    Command::Speak(j) => {
                        let run = Running {
                            id: j.id,
                            open: j.open,
                            count: j.chunks.len(),
                            chunks: j.chunks.into_iter().enumerate().collect(),
                            sampling: j.sampling,
                            seed: j.seed,
                            stream: j.stream,
                            waiting: true,
                            lead: Lead::new(j.speed),
                            out: j.out,
                        };
                        match jobs.iter().position(Option::is_none) {
                            Some(i) => jobs[i] = Some(run),
                            None => jobs.push(Some(run)),
                        }
                    }
                    Command::More { id, chunks, open } => {
                        // The job is gone when its listener is.
                        if let Some(j) = jobs.iter_mut().flatten().find(|j| j.id == id) {
                            let first = j.count;
                            j.count += chunks.len();
                            j.chunks.extend(chunks.into_iter().enumerate().map(|(i, c)| (first + i, c)));
                            j.open = open;
                        }
                    }
                    Command::Enroll { samples, rate, denoise, out } => {
                        let result = self
                            .load_enroller()
                            .and_then(|e| e.enroll(&self.pool, &self.net.codec, &samples, rate, denoise));
                        let _ = out.send(result);
                    }
                    Command::Identify { samples, out } => {
                        let result = self.load_enroller().and_then(|e| e.speaker(&self.pool, &samples, SAMPLE_RATE));
                        let _ = out.send(result);
                    }
                }
                next = inbox.try_recv().ok();
            }
            self.admit(&mut jobs, &mut active);
            if !active.is_empty() {
                // When somebody is about to run dry, only what they hear next
                // counts. Every fourth step is for all, so that nobody starves.
                steps += 1;
                let urgent = |a: &Active| {
                    let job = jobs[a.job].as_ref();
                    job.is_some_and(|j| j.stream && j.lead.current == a.index && j.lead.is_tight())
                };
                let alone = steps % 4 != 0 && active.iter().any(urgent);
                let rows = if alone { usize::MAX } else { prompt_rows(&jobs) };
                let mut batch: Vec<&mut Utterance> =
                    active.iter_mut().filter(|a| !alone || urgent(a)).map(|a| &mut a.utterance).collect();
                self.net.model.step(&self.pool, &mut batch, rows);
            }
            // Turning codes into sound takes a while too: besides the chunks
            // that are being played, one at a time is enough.
            let mut spare = true;
            let mut i = 0;
            while i < active.len() {
                let job = jobs[active[i].job].as_mut().expect("an active chunk has a job");
                match self.deliver(&mut active[i], job, &mut spare) {
                    Progress::More => i += 1,
                    Progress::Done => {
                        // Keeps the order: earlier chunks are prepared first.
                        active.remove(i);
                    }
                    Progress::Gone => {
                        // Nobody is listening any more.
                        let id = active[i].job;
                        jobs[id] = None;
                        active.retain(|a| a.job != id);
                        i = 0;
                    }
                }
            }
            for (id, j) in jobs.iter_mut().enumerate() {
                if j.as_ref().is_some_and(|j| j.chunks.is_empty() && !j.open) && active.iter().all(|a| a.job != id) {
                    *j = None;
                }
            }
        }
    }

    fn load_enroller(&self) -> Result<&Enroller> {
        if let Some(e) = self.enroller.get() {
            return Ok(e);
        }
        let e = open_enroller(&self.home)?;
        Ok(self.enroller.get_or_init(|| e))
    }

    /// Start waiting chunks, one per request in turn.
    fn admit(&self, jobs: &mut [Option<Running>], active: &mut Vec<Active>) {
        // While somebody waits to hear a first sound, start only first chunks.
        let hurry = jobs.iter().flatten().any(|j| j.stream && j.waiting);
        let mut progress = true;
        while progress && active.len() < MAX_BATCH {
            progress = false;
            for (id, job) in jobs.iter_mut().enumerate() {
                let Some(job) = job else { continue };
                let own = active.iter().filter(|a| a.job == id).count();
                if active.len() >= MAX_BATCH || (hurry && (own > 0 || !job.waiting)) {
                    continue;
                }
                let Some((index, chunk)) = job.chunks.pop_front() else { continue };
                let ids = self.net.tokens.encode(&chunk.phonemes);
                let utterance = self.start(job, index, &chunk, &ids, 0);
                active.push(Active {
                    job: id,
                    index,
                    chunk,
                    ids,
                    utterance,
                    attempt: 0,
                    best: None,
                    decoder: None,
                    decoded: 0,
                });
                progress = true;
            }
        }
    }

    fn start(&self, job: &Running, index: usize, chunk: &ChunkJob, ids: &[u32], attempt: u64) -> Utterance {
        // Independent of what else is running, so a seed always gives the
        // same speech.
        let seed = job.seed ^ (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (attempt << 56);
        self.net.model.start(ids, &chunk.voice, job.sampling, frame_limit(&chunk.phonemes), seed)
    }

    fn deliver(&self, a: &mut Active, job: &mut Running, spare: &mut bool) -> Progress {
        let n = a.utterance.frames.len();
        let finished = a.utterance.finished();
        let whole = syllables(&a.chunk.phonemes) <= 3;
        let playing = job.lead.current == a.index;
        let mut send = |samples: Vec<f32>, last: bool| {
            job.waiting = false;
            job.lead.add(a.index, samples.len(), last);
            job.out.send(Event::Audio { index: a.index, samples, last }).is_ok()
        };
        // Short chunks may have to be redone, so they are never sent early.
        // Others are not redone, even if there was no need to send them early:
        // what is spoken must not depend on how busy the computer is.
        let redo = !job.stream || whole || n < FIRST_PIECE;
        // The first piece is small to start quickly, later ones are larger.
        let piece = if playing { (FIRST_PIECE + a.decoded / 2).min(12) } else { 12 };
        let early = job.stream && !whole && n - a.decoded >= piece && (playing || std::mem::take(spare));
        if !finished {
            if early {
                let state = a.decoder.get_or_insert_with(|| self.net.codec.start());
                let samples = self.net.codec.decode(&self.pool, state, &a.utterance.frames[a.decoded..]);
                a.decoded = n;
                if !send(samples, false) {
                    return Progress::Gone;
                }
            }
            return Progress::More;
        }
        if let Some(state) = &mut a.decoder {
            let samples = self.net.codec.decode(&self.pool, state, &a.utterance.frames[a.decoded..]);
            return if send(samples, true) { Progress::Done } else { Progress::Gone };
        }
        let samples = self.net.codec.decode(&self.pool, &mut self.net.codec.start(), &a.utterance.frames);
        let fault = if redo { fault(&a.chunk.phonemes, a.utterance.stopped, &samples) } else { 0 };
        if fault > 0 && a.attempt < RETRIES {
            if a.best.as_ref().is_none_or(|b| fault < b.0) {
                a.best = Some((fault, samples));
            }
            a.attempt += 1;
            a.utterance = self.start(job, a.index, &a.chunk, &a.ids, a.attempt);
            return Progress::More;
        }
        let samples = match a.best.take() {
            Some(b) if b.0 <= fault => b.1,
            _ => samples,
        };
        if send(samples, true) {
            Progress::Done
        } else {
            Progress::Gone
        }
    }
}

/// How much of the prompts of new chunks to read in the next step.
fn prompt_rows(jobs: &[Option<Running>]) -> usize {
    let mut rows = usize::MAX;
    for job in jobs.iter().flatten().filter(|j| j.stream) {
        match job.lead.seconds() {
            // Somebody has heard nothing yet.
            None => return usize::MAX,
            Some(s) if s < COMFORTABLE => rows = rows.min(FEW_ROWS),
            Some(_) => rows = rows.min(MANY_ROWS),
        }
    }
    rows
}

enum Progress {
    More,
    Done,
    Gone,
}

/// How implausible a finished chunk is; 0 is fine.
fn fault(phonemes: &str, stopped: bool, samples: &[f32]) -> usize {
    let n = syllables(phonemes);
    if n == 0 {
        return !stopped as usize;
    }
    let extra = if n <= 3 { bursts(samples).saturating_sub(n) } else { 0 };
    extra + 2 * !stopped as usize
}

pub fn gone() -> Error {
    Error("the speech engine has stopped".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listeners_are_kept_ahead() {
        let mut lead = Lead::new(2.0);
        assert!(lead.seconds().is_none());
        // Later chunks do not help while the first is missing.
        lead.add(1, SAMPLE_RATE * 9, true);
        assert!(lead.seconds().is_none());
        lead.add(0, SAMPLE_RATE, false);
        assert!((0.4..=0.5).contains(&lead.seconds().unwrap()), "twice the speed, half the time");
        assert_eq!(lead.current, 0);
        lead.add(0, SAMPLE_RATE, true);
        assert_eq!(lead.current, 2);
        assert!((5.4..=5.5).contains(&lead.seconds().unwrap()));
        assert!(lead.sent.is_empty());
    }

    #[test]
    fn limits_follow_the_text() {
        assert!(frame_limit("sin1") <= 13);
        assert_eq!(frame_limit(&"a1 ".repeat(400)), MAX_FRAMES);
        assert!(frame_limit("sin1 tSaːw2 kaːk5 baːn6 dˈɛn5 vəːj5") > 24);
    }

    #[test]
    fn bursts_are_counted() {
        let mut x = vec![0f32; 48_000];
        for start in [4800, 24_000] {
            x[start..start + 7200].iter_mut().enumerate().for_each(|(i, v)| *v = (i as f32 * 0.05).sin() * 0.5);
        }
        assert_eq!(bursts(&x), 2);
        assert_eq!(bursts(&[0.0; 4800]), 0);
    }
}
