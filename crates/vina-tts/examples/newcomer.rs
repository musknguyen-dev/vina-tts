//! How long a newcomer waits for a first sound while others are being served, and
//! whether anybody hears gaps: `newcomer [people] [threads]`.
use std::time::{Duration, Instant};
use vina_tts::{Options, Tts};

const TEXT: &str = "Hôm nay trời Hà Nội se lạnh, phố phường tấp nập người qua lại. \
    Quán cà phê nhỏ đầu ngõ đã mở cửa từ sáu giờ sáng, mùi bánh mì nóng lan khắp con phố. \
    Chị bán hoa vừa sắp lại những bó cúc vàng vừa trò chuyện với khách quen. \
    Tiếng chuông nhà thờ vang lên, báo hiệu một ngày mới bắt đầu. \
    Mấy cậu học trò đạp xe qua hồ, cười nói rộn ràng dưới hàng cây.";

fn main() {
    let home = std::path::PathBuf::from(std::env::var_os("VINA_HOME").expect("VINA_HOME"));
    let number = |i, or| std::env::args().nth(i).map_or(or, |v| v.parse().unwrap());
    let (count, threads) = (number(1, 4), number(2, 0));
    let tts = Tts::with_threads(&home, threads).unwrap();
    tts.speak("Xin chào.", &Options::default()).unwrap();
    let (mut waits, mut gaps) = (Vec::new(), 0.0);
    for round in 0..4 {
        std::thread::scope(|s| {
            let people: Vec<_> = (0..count)
                .map(|i| {
                    let tts = &tts;
                    s.spawn(move || {
                        std::thread::sleep(Duration::from_millis(i as u64 * 170));
                        let (t, mut first) = (Instant::now(), None);
                        // When what has arrived will have been played, and silence so far.
                        let (mut end, mut gap) = (0.0, 0.0);
                        tts.stream(TEXT, &Options::default(), |x| {
                            let now = t.elapsed().as_secs_f64();
                            first.get_or_insert((now * 1e3) as u32);
                            if end > 0.0 && now > end {
                                gap += now - end;
                            }
                            end = f64::max(end, now) + x.len() as f64 / 48_000.0;
                            true
                        })
                        .unwrap();
                        (first.unwrap(), gap)
                    })
                })
                .collect();
            let (w, g): (Vec<_>, Vec<_>) = people.into_iter().map(|p| p.join().unwrap()).unzip();
            println!("round {round}: {w:?} ms");
            gaps += g.iter().sum::<f64>();
            waits.extend_from_slice(&w[(count > 1) as usize..]);
        });
    }
    waits.sort();
    println!("gaps heard: {:.0} ms in all", gaps * 1e3);
    println!("newcomers wait {} ms in the middle, {} ms at most", waits[waits.len() / 2], waits[waits.len() - 1]);
}
