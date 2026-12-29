use vina_g2p::lang::vi::Normalizer;

#[test]
fn commas_and_long_numbers() {
    let n = Normalizer::new();
    let cases = [
        // thousands
        ("1,000", "một nghìn"),
        ("10,000", "mười nghìn"),
        ("100,000", "một trăm nghìn"),
        ("1,000,000", "một triệu"),
        ("-1,000", "âm một nghìn"),
        ("có 20,000 bước chân.", "có hai mươi nghìn bước chân."),
        ("1,500 lần", "một nghìn năm trăm lần"),
        ("1,000 tỷ đồng", "một nghìn tỷ đồng"),
        ("12,345 lượt xem", "mười hai nghìn ba trăm bốn mươi lăm lượt xem"),
        ("12,345 đồng", "mười hai nghìn ba trăm bốn mươi lăm đồng"),
        // decimals
        ("2,350 tỷ đồng", "hai phẩy ba lăm tỷ đồng"),
        ("3,141", "ba phẩy một bốn một"),
        ("0,125", "không phẩy một hai lăm"),
        ("0,125 m", "không phẩy một hai lăm mét"),
        ("0.125", "không chấm một hai lăm"),
        ("0.125 m", "không chấm một hai lăm mét"),
        ("1.250 m", "một nghìn hai trăm năm mươi mét"),
        ("0,500 kg", "không phẩy năm ki lô gam"),
        ("0,001", "không phẩy không không một"),
        ("2,5 triệu", "hai phẩy năm triệu"),
        ("1,25 người", "một phẩy hai lăm người"),
        // amounts and codes without separators
        ("1000000", "một triệu"),
        ("1000000 đồng", "một triệu đồng"),
        ("1234567 người", "một triệu hai trăm ba mươi bốn nghìn năm trăm sáu mươi bảy người"),
        ("1234567", "một hai ba bốn năm sáu bảy"),
        ("mã đơn 1000000", "mã đơn một không không không không không không"),
        ("số tài khoản 1903000000", "số tài khoản một chín không ba không không không không không không"),
        ("0901234000", "không chín không một hai ba bốn không không không"),
    ];
    let failures: Vec<_> = cases
        .into_iter()
        .filter_map(|(input, expected)| {
            let actual = n.normalize(input, false);
            (actual != expected).then_some((input, expected, actual))
        })
        .collect();
    assert!(failures.is_empty(), "{failures:#?}");
}
