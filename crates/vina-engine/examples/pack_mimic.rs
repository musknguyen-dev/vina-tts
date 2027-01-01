//! `pack_mimic FOLDER OUT.vina`: see `tools/mimic/prepare.py`.
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(&a[0]);
    let pieces = std::fs::read_to_string(dir.join("pieces.txt")).unwrap();
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
    let frame = [0, 1, 2].map(|i| serde_json::from_value(meta["frame"][i].clone()).unwrap());
    let about = meta["about"].clone();
    vina_engine::mimic::Mimic::pack(&dir.join("model.safetensors"), &pieces, frame, about, Path::new(&a[1])).unwrap();
    println!("{} bytes", std::fs::metadata(&a[1]).unwrap().len());
}
