//! Speaking with the real model. Runs when `VINA_TEST_HOME` names a folder
//! where `vina-tts pull` has been run.
use std::time::Duration;

use vina_tts::{Options, Tts};

fn open() -> Option<Tts> {
    let home = std::env::var_os("VINA_TEST_HOME")?;
    Some(Tts::open(home.as_ref()).unwrap())
}

fn stream(tts: &Tts, script: &str, o: &Options) -> (Vec<f32>, usize) {
    let mut out = Vec::new();
    let segments = tts
        .stream(script, o, |x| {
            out.extend_from_slice(x);
            true
        })
        .unwrap();
    (out, segments.len())
}

#[test]
fn long_scripts() {
    let Some(tts) = open() else { return };
    let o = Options::default();
    let sentence = "Hôm nay trời đẹp, chúng ta cùng nhau đi dạo quanh hồ nhé. ";
    // Longer than one portion: once in lines, once in a single line.
    for script in [format!("{sentence}\n").repeat(24), sentence.repeat(50)] {
        let plan = tts.preview(&script, &o).unwrap();
        let read: String = plan.iter().map(|c| c.source.trim().to_string() + " ").collect();
        let words = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        assert_eq!(words(&read), words(&script), "nothing lost, nothing twice");

        let (alone, segments) = stream(&tts, &script, &o);
        assert_eq!(segments, plan.len());

        // Somebody who leaves in the middle, and somebody else who talks at
        // the same time, change when things are computed but not the result.
        let together = std::thread::scope(|s| {
            s.spawn(|| tts.stream(&script, &o, |_| false).unwrap());
            s.spawn(|| stream(&tts, "Xin chào các bạn.", &o));
            std::thread::sleep(Duration::from_millis(100));
            stream(&tts, &script, &o).0
        });
        // Pieces of other sizes round differently, far below what 16 bits show.
        assert_eq!(alone.len(), together.len());
        let most = alone.iter().zip(&together).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        println!("biggest difference {most:e}");
        assert!(most < 1e-5, "the same seed gives the same speech: {most}");
    }
}

#[test]
fn pauses_are_heard() {
    let Some(tts) = open() else { return };
    let o = Options::default();
    let speak = |s: &str| tts.speak(s, &o).unwrap();
    let pause = speak("Khoan đã nào, [nghỉ 2s] để tôi nghĩ một chút.");
    let gap = pause.segments[1].start - pause.segments[0].end;
    assert!((1.9..2.3).contains(&gap), "{gap}");
    // Streaming gives the same, before the final loudness.
    let script = "Chào cả nhà! [nghỉ 1s] Hôm nay trời đẹp.\nMột câu thường ở giữa. [nghỉ 1s]\nTạm biệt nhé.";
    let (streamed, segments) = stream(&tts, script, &o);
    let whole = speak(script);
    assert_eq!((streamed.len(), segments), (whole.samples.len(), whole.segments.len()));
    assert!(streamed.iter().zip(&whole.samples).all(|(a, b)| (a - b).abs() < 1e-3));
}

#[test]
fn mistakes_show_before_the_first_sound() {
    let Some(tts) = open() else { return };
    let nothing = |_: &[f32]| -> bool { panic!("no sound expected") };
    assert!(tts.stream(" \n ", &Options::default(), nothing).is_err());
    assert!(tts.stream("Xin chào.", &Options { voice: "không có".into(), ..Default::default() }, nothing).is_err());
}

#[test]
fn moods_change_what_follows_them() {
    let Some(tts) = open() else { return };
    let speak = |script: &str, o: &Options| tts.speak(script, o).unwrap();
    let o = Options::default();
    let plain = speak("Hôm nay trời đẹp, chúng ta đi chơi nhé.", &o);
    let sad = speak("[buồn] Hôm nay trời đẹp, chúng ta đi chơi nhé.", &o);
    assert_ne!(plain.samples, sad.samples);
    assert_eq!(sad.segments[0].text, "Hôm nay trời đẹp, chúng ta đi chơi nhé.");
    // The same by option, and a mark goes before the option.
    let by_option = Options { mood: Some("sad".into()), ..o.clone() };
    assert_eq!(speak("Hôm nay trời đẹp, chúng ta đi chơi nhé.", &by_option).samples, sad.samples);
    assert_eq!(speak("[bình thường] Hôm nay trời đẹp, chúng ta đi chơi nhé.", &by_option).samples, plain.samples);
    assert!(tts.speak("Xin chào.", &Options { mood: Some("đói".into()), ..o.clone() }).is_err());

    // A mood ends with its line, and pauses in front of a mark are kept.
    let script = "Mẹ ơi, con về rồi đây ạ. [nghỉ 1s] [vui] Con đỗ đại học rồi mẹ ơi! [bình thường] Mẹ ngồi xuống đi.\n[buồn] Giá mà bố còn sống nhỉ.\nCả nhà cùng ngồi lại.";
    let all = speak(script, &o);
    let said: Vec<&str> = all.segments.iter().map(|s| s.text.as_str()).collect();
    let right = [
        "Mẹ ơi, con về rồi đây ạ.",
        "Con đỗ đại học rồi mẹ ơi!",
        "Mẹ ngồi xuống đi.",
        "Giá mà bố còn sống nhỉ.",
        "Cả nhà cùng ngồi lại.",
    ];
    assert_eq!(said, right);
    let gap = |i: usize| all.segments[i + 1].start - all.segments[i].end;
    assert!(gap(0) > 0.95 && gap(1) < 0.75 && gap(2) > 0.6, "{} {} {}", gap(0), gap(1), gap(2));
    let first = "[nghỉ 1s] [giận] Ai cho con thức khuya như thế hả?";
    assert_eq!(speak(first, &o).segments.len(), 1);
}
