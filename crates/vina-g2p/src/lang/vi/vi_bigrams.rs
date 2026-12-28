// File SINH TỰ ĐỘNG bởi scripts/gen_top_syllables (nguồn: Viet74K).
// Bigram skeleton của từ ghép 2 âm tiết ("tin hoc", "khi tuong") — splitter
// cộng điểm khi cách cắt tạo đúng từ ghép, phân định "tin|hoc" vs "ti|nhoc".
use once_cell::sync::Lazy;
use std::collections::HashSet;

// One entry per line. A text file, because an array literal of this size takes
// the compiler minutes to optimise.
pub static VI_BIGRAMS: Lazy<HashSet<&'static str>> = Lazy::new(|| include_str!("vi_bigrams.txt").lines().collect());
