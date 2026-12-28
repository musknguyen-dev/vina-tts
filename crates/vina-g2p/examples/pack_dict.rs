//! Rebuild `data/vi_en.vdic` from the upstream sea-g2p dictionary.
//!
//! ```text
//! cargo run --release -p vina-g2p --example pack_dict -- sea_g2p.bin crates/vina-g2p/data/vi_en.vdic
//! ```
use vina_g2p::core::dict::pack;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let b = std::fs::read(&args[1]).expect("read sea_g2p.bin");
    let u = |p: usize| u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
    assert_eq!(&b[..4], b"SEAP");
    let base = if u(4) >= 2 { 48 } else { 32 };
    let string = |id: usize| {
        let s = base + u(u(20) + id * 4);
        let e = s + b[s..].iter().position(|&c| c == 0).unwrap();
        String::from_utf8(b[s..e].to_vec()).unwrap()
    };
    let (mp, cp) = (u(24), u(28));
    let mut merged: Vec<_> = (0..u(12)).map(|i| (string(u(mp + i * 8)), [string(u(mp + i * 8 + 4))])).collect();
    let mut common: Vec<_> = (0..u(16))
        .map(|i| (string(u(cp + i * 12)), [string(u(cp + i * 12 + 4)), string(u(cp + i * 12 + 8))]))
        .collect();
    merged.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    common.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let out = pack(&merged, &common);
    println!("{} merged + {} common entries -> {} bytes", merged.len(), common.len(), out.len());
    std::fs::write(&args[2], out).expect("write dictionary");
}
