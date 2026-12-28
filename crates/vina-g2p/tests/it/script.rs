use vina_g2p::script::{split_sentences, syllables};
use vina_g2p::{Boundary, Frontend, FrontendOptions};

fn chunks(text: &str, opt: FrontendOptions) -> Vec<vina_g2p::Chunk> {
    Frontend::new().chunks(text, &opt).unwrap()
}

#[test]
fn quotes_do_not_end_a_sentence() {
    let s = r#"Nó hỏi: "Rồi sao nữa? Đi đâu?", đúng không anh? Ừ."#;
    assert_eq!(split_sentences(s).len(), 2);
    // An unbalanced quote falls back to plain splitting.
    assert_eq!(split_sentences("Anh nói \"đi. Rồi về. Xong.").len(), 3);
    assert_eq!(split_sentences("Giá 3.5 triệu. Rẻ.").len(), 2);
}

#[test]
fn chunks_stay_near_the_limit_and_keep_every_word() {
    let text = "Con đường làng quanh co uốn lượn giữa những cánh đồng lúa chín vàng thoang thoảng mùi rơm mới \
                và tiếng sáo diều vọng về từ phía bờ đê nơi lũ trẻ đang chạy đua cùng cơn gió chiều hè"
        .repeat(3);
    let opt = FrontendOptions { max_chars: 120, ..Default::default() };
    let out = chunks(&text, opt);
    assert!(out.len() > 3);
    assert!(out.iter().all(|c| c.text.chars().count() <= 120 + 16), "{out:#?}");
    let joined = out.iter().map(|c| c.source.as_str()).collect::<Vec<_>>().join(" ");
    assert_eq!(joined.split_whitespace().collect::<Vec<_>>(), text.split_whitespace().collect::<Vec<_>>());
}

#[test]
fn sources_keep_the_raw_text() {
    let out = chunks("Giá vàng hôm nay là 84,5 triệu đồng.\nTăng 18% so với quý trước.", Default::default());
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].source, "Giá vàng hôm nay là 84,5 triệu đồng.");
    assert!(out[0].text.contains("tám mươi bốn phẩy năm triệu"));
    assert_eq!(out[0].after, Boundary::Paragraph);
}

#[test]
fn replacements_match_whole_tokens() {
    let opt = FrontendOptions { replace: vec![("BTC".into(), "bitcoin".into())], ..Default::default() };
    let out = chunks("BTC giảm mạnh, theo TT-BTC của Bộ Tài chính.", opt);
    assert_eq!(out[0].text.matches("bitcoin").count(), 1, "{}", out[0].text);
}

#[test]
fn custom_phonemes_are_spliced_in() {
    let opt = FrontendOptions { phonemes: vec![("chánh niệm".into(), "XYZ".into())], ..Default::default() };
    let out = chunks("Hôm nay chúng ta học về Chánh niệm, rất hay.", opt);
    assert!(out[0].phonemes.contains(" XYZ,"), "{}", out[0].phonemes);
}

#[test]
fn pauses_cut_a_sentence() {
    let read = |s: &str| -> Vec<(String, (f32, f32))> {
        chunks(s, Default::default()).into_iter().map(|c| (c.source, c.rest)).collect()
    };
    assert_eq!(
        read("Khoan đã, [nghỉ 1,5s] để tôi nghĩ. [NGẮT 200ms]"),
        [("Khoan đã,".to_string(), (0.0, 1.5)), ("để tôi nghĩ.".to_string(), (0.0, 0.2))]
    );
    assert_eq!(read("[pause 2]\nXin chào các bạn."), [("Xin chào các bạn.".to_string(), (2.0, 0.0))]);
    assert_eq!(read("Một [ngắt] hai. [nghỉ 99s]\nBa.").iter().map(|c| c.1 .1).collect::<Vec<_>>(), [0.5, 10.0, 0.0]);
    // Other brackets are part of the text.
    assert_eq!(read("Xem mục [1] và [nghỉ hè] nhé.").len(), 1);
    // Short pieces are only merged where there is no pause.
    assert_eq!(read("Dạ. Vâng. [nghỉ 1s] Ừ. Thôi.").len(), 2);
}

#[test]
fn counts_syllables() {
    let f = Frontend::new();
    assert_eq!(syllables(&f.phonemize("Xin chào các bạn")), 4);
    assert_eq!(syllables("kəmpjˈuːɾɚ"), 3);
}

#[test]
fn odd_input_does_not_panic() {
    for t in ["", "   ", "...", "***", "\n\n", "[", "[]", "\"", "a", "😀😀", "<en>", "<|x|>", "$", "🇻🇳 Việt Nam"]
    {
        chunks(t, Default::default());
    }
}
