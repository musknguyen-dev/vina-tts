//! Listens to what the engine has spoken and has it read again if it was not
//! understood. Now and then the network slips on a word; another reading of the
//! same sentence is usually right.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use vina_engine::codec::SAMPLE_RATE;
use vina_g2p::Frontend;

use crate::engine::{ChunkJob, Command, Event};
use crate::listen::{misheard, Ear};
use crate::Result;

/// Readings of one chunk, all in all.
const READINGS: usize = 3;
/// Recordings heard at the same time, while the engine goes on speaking.
const LISTENERS: usize = 3;

struct Reading {
    wrong: usize,
    heard: String,
    samples: Vec<f32>,
}

#[derive(Default)]
struct Book {
    /// The chunk that is read in each reading the engine was asked for.
    chunk: Vec<usize>,
    readings: Vec<Vec<Reading>>,
    left: usize,
}

struct Proof {
    id: u64,
    chunks: Vec<ChunkJob>,
    spoken: Mutex<Receiver<Event>>,
    commands: Mutex<Sender<Command>>,
    ear: Arc<Ear>,
    frontend: Arc<Frontend>,
    book: Mutex<Book>,
}

/// Goes between the engine and whoever waits for `spoken`. The job `id` has to
/// be open; it is closed when every chunk has been read well enough.
pub fn check(
    id: u64,
    chunks: Vec<ChunkJob>,
    spoken: Receiver<Event>,
    commands: Sender<Command>,
    ear: Arc<Ear>,
    frontend: Arc<Frontend>,
) -> Result<Receiver<Event>> {
    let n = chunks.len();
    let book = Book { chunk: (0..n).collect(), readings: (0..n).map(|_| Vec::new()).collect(), left: n };
    let (spoken, commands, book) = (Mutex::new(spoken), Mutex::new(commands), Mutex::new(book));
    let proof = Arc::new(Proof { id, chunks, spoken, commands, ear, frontend, book });
    let (good, result) = channel();
    for i in 0..LISTENERS.min(n) {
        let (proof, good) = (proof.clone(), good.clone());
        std::thread::Builder::new().name(format!("vina-proof-{i}")).spawn(move || proof.listen(&good))?;
    }
    Ok(result)
}

impl Proof {
    fn more(&self, chunks: Vec<ChunkJob>, open: bool) {
        let to = self.commands.lock().unwrap_or_else(|e| e.into_inner());
        let _ = to.send(Command::More { id: self.id, chunks, open });
    }

    fn listen(&self, good: &Sender<Event>) {
        loop {
            // Ends when the engine is done with the job.
            let next = self.spoken.lock().unwrap_or_else(|e| e.into_inner()).recv();
            let Ok(Event::Audio { index, samples, .. }) = next else { return };
            let i = self.book.lock().unwrap_or_else(|e| e.into_inner()).chunk[index];
            // If it cannot be heard, it is taken as it is.
            let heard = self.ear.hear(&samples, SAMPLE_RATE, Some("vi")).map(|h| h.text);
            let wrong = heard.as_ref().map_or(0, |h| misheard(&self.frontend, &self.chunks[i].phonemes, h));
            let reading = Reading { wrong, heard: heard.unwrap_or_default(), samples };

            let mut book = self.book.lock().unwrap_or_else(|e| e.into_inner());
            let all = &mut book.readings[i];
            // Heard in the same way twice: it is the word that is unusual, not
            // the reading that is bad.
            let same = all.iter().any(|r| r.heard == reading.heard);
            all.push(reading);
            if wrong > 0 && !same && all.len() < READINGS {
                book.chunk.push(i);
                self.more(vec![self.chunks[i].clone()], true);
                continue;
            }
            let best = std::mem::take(all).into_iter().min_by_key(|r| r.wrong).expect("there is one");
            book.left -= 1;
            let sent = good.send(Event::Audio { index: i, samples: best.samples, last: true });
            if book.left == 0 || sent.is_err() {
                self.more(Vec::new(), false);
            }
        }
    }
}
