//! How long a newcomer waits for a first sound while others are being served.
use std::time::{Duration, Instant};
use vina_tts::{Options, Tts};

const TEXT: &str = "Hôm nay trời Hà Nội se lạnh, phố phường tấp nập người qua lại. \
    Quán cà phê nhỏ đầu ngõ đã mở cửa từ sáu giờ sáng, mùi bánh mì nóng lan khắp con phố. \
    Chị bán hoa vừa sắp lại những bó cúc vàng vừa trò chuyện với khách quen. \
    Tiếng chuông nhà thờ vang lên, báo hiệu một ngày mới bắt đầu. \
    Mấy cậu học trò đạp xe qua hồ, cười nói rộn ràng dưới hàng cây.";

fn main() {
    let home = std::path::PathBuf::from(std::env::var_os("VINA_HOME").expect("VINA_HOME"));
    let tts = Tts::with_threads(&home, 0).unwrap();
    tts.speak("Xin chào.", &Options::default()).unwrap();
    let mut waits = Vec::new();
    for round in 0..4 {
        std::thread::scope(|s| {
            let people: Vec<_> = (0..4)
                .map(|i| {
                    let tts = &tts;
                    s.spawn(move || {
                        std::thread::sleep(Duration::from_millis(i * 170));
                        let (t, mut first) = (Instant::now(), None);
                        tts.stream(TEXT, &Options::default(), |_| {
                            first.get_or_insert(t.elapsed().as_millis());
                            true
                        })
                        .unwrap();
                        first.unwrap()
                    })
                })
                .collect();
            let w: Vec<_> = people.into_iter().map(|p| p.join().unwrap()).collect();
            println!("round {round}: {w:?} ms");
            waits.extend_from_slice(&w[1..]);
        });
    }
    waits.sort();
    println!("newcomers wait {} ms in the middle, {} ms at most", waits[waits.len() / 2], waits[waits.len() - 1]);
}
