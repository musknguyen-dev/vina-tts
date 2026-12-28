// File SINH TỰ ĐỘNG bởi scripts/gen_en_top_words (nguồn: google-10000-english).
// Top từ tiếng Anh phổ biến — segment_oov ưu tiên biên cắt tạo từ thật
// ("fine|tune" thắng "fin|etune", "family|app" thắng "famil|yapp").
use once_cell::sync::Lazy;
use std::collections::HashSet;

// One entry per line. A text file, because an array literal of this size takes
// the compiler minutes to optimise.
pub static EN_TOP_WORDS: Lazy<HashSet<&'static str>> = Lazy::new(|| include_str!("top_words.txt").lines().collect());
