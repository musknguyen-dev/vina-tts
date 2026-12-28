// File SINH TỰ ĐỘNG bởi scripts/gen_top_syllables (nguồn: tần suất vi_50k).
// Skeleton (bỏ dấu) của các âm tiết Việt phổ biến nhất — splitter dùng để
// phân định cách cắt: "tin|hoc" (cả hai phổ biến) thắng "ti|nhoc".
use once_cell::sync::Lazy;
use std::collections::HashSet;

// One entry per line. A text file, because an array literal of this size takes
// the compiler minutes to optimise.
pub static VI_TOP_SYLLABLES: Lazy<HashSet<&'static str>> =
    Lazy::new(|| include_str!("vi_top_syllables.txt").lines().collect());
