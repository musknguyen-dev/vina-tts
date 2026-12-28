//! Read a JSON-free, NUL-separated list of texts on stdin and print, for each,
//! the normalised text, its phonemes and its chunks. Used to compare with the
//! Python reference implementation.
use std::io::{Read, Write};
use vina_g2p::{Frontend, FrontendOptions};

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let f = Frontend::new();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for t in s.split('\0') {
        let chunks = f.chunks(t, &FrontendOptions::default()).unwrap();
        let list: Vec<String> =
            chunks.iter().map(|c| format!("{}\x02{}\x02{:?}\x02{}", c.text, c.phonemes, c.after, c.source)).collect();
        write!(out, "{}\x01{}\x01{}\0", f.normalize(t), f.phonemize(t), list.join("\x03")).unwrap();
    }
}
