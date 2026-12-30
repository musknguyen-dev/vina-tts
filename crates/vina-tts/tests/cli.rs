//! Runs the program itself. The last test needs the model: it runs when
//! `VINA_TEST_HOME` names a folder where `vina-tts pull` has been run.
#![cfg(feature = "cli")]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_vina-tts")).args(args).env("VINA_HOME", home).output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn works_without_a_model() {
    let home = folder("empty");
    let help = run(&home, &["--help"]);
    assert!(help.status.success() && text(&help.stdout).contains("USAGE"));
    let voices = run(&home, &["voices"]);
    assert!(voices.status.success());
    assert_eq!(text(&voices.stdout).lines().count(), 25);
    let preview = run(&home, &["preview", "Giá 1.250.000đ"]);
    assert!(text(&preview.stdout).contains("một triệu hai trăm năm mươi nghìn đồng"));
}

#[test]
fn explains_mistakes() {
    let home = folder("mistakes");
    for (args, hint) in [
        (&["speak", "xin chào", "-o", "x.exe"][..], ".wav, .mp3"),
        (&["dance"], "unknown command"),
        (&["languages", "add", "xx"], "no language"),
        (&["remove", "hai dang"], "not one of your own voices"),
    ] {
        let o = run(&home, args);
        assert!(!o.status.success(), "{args:?}");
        assert!(text(&o.stderr).contains(hint), "{args:?}: {}", text(&o.stderr));
    }
}

#[test]
fn speaks() {
    let Some(home) = std::env::var_os("VINA_TEST_HOME").map(PathBuf::from) else { return };
    let out = folder("speaks");
    let (wav, srt) = (out.join("a.wav"), out.join("a.srt"));
    let say = |file: &Path| {
        let o = run(
            &home,
            &[
                "speak",
                "Xin chào Việt Nam. Hôm nay trời đẹp.",
                "-o",
                file.to_str().unwrap(),
                "--srt",
                srt.to_str().unwrap(),
            ],
        );
        assert!(o.status.success(), "{}", text(&o.stderr));
        std::fs::read(file).unwrap()
    };
    let first = say(&wav);
    assert_eq!(&first[..4], b"RIFF");
    // 48 kHz, 16 bit: between one and six seconds.
    assert!((96_000..600_000).contains(&first.len()), "{}", first.len());
    assert!(std::fs::read_to_string(&srt).unwrap().contains(" --> "));
    assert_eq!(first, say(&out.join("b.wav")), "the same seed gives the same file");
}

#[test]
fn a_smaller_copy_speaks() {
    let Some(home) = std::env::var_os("VINA_TEST_HOME").map(PathBuf::from) else { return };
    let small = folder("smaller");
    let o = run(&home, &["shrink", small.to_str().unwrap()]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let size = |dir: &Path| {
        ["speech.vina", "clone.vina"].iter().map(|f| std::fs::metadata(dir.join(f)).unwrap().len()).sum::<u64>()
    };
    // The standard model is this small already.
    assert!(size(&small) < 140_000_000, "{} of {}", size(&small), size(&home));
    let wav = small.join("a.wav");
    let o = run(&small, &["speak", "Xin chào Việt Nam. Hôm nay trời đẹp.", "-o", wav.to_str().unwrap()]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert!((96_000..600_000).contains(&std::fs::metadata(&wav).unwrap().len()));
    // Learning a voice needs the other file.
    let o = run(&small, &["clone", "Thử", wav.to_str().unwrap()]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let o = run(&small, &["shrink", small.to_str().unwrap()]);
    assert!(!o.status.success() && text(&o.stderr).contains("folder of its own"));
}

#[test]
fn hears_what_it_says() {
    let Some(home) = std::env::var_os("VINA_TEST_HOME").map(PathBuf::from) else { return };
    if !home.join("listen/vi.tzf").is_file() {
        return;
    }
    let dir = folder("hears");
    let (wav, srt) = (dir.join("a.wav"), dir.join("a.srt"));
    let said = "Sáng nay trời mưa to. Chúng tôi ở nhà nấu cơm.";
    let o = run(&home, &["speak", said, "--check", "-o", wav.to_str().unwrap()]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let o = run(&home, &["listen", wav.to_str().unwrap(), "-l", "vi", "-o", srt.to_str().unwrap()]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let heard = std::fs::read_to_string(&srt).unwrap().to_lowercase();
    assert!(heard.contains("trời mưa to") && heard.contains("nấu cơm") && heard.contains(" --> "), "{heard}");
}

/// An assistant talks to the program over its standard input and output.
#[test]
fn assistants_are_answered() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;
    let home = folder("mcp");
    let mut child = Command::new(env!("CARGO_BIN_EXE_vina-tts"))
        .arg("mcp")
        .env("VINA_HOME", &home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut to = child.stdin.take().unwrap();
    let mut from = BufReader::new(child.stdout.take().unwrap());
    let mut ask = |line: &str| {
        writeln!(to, "{line}").unwrap();
        let mut answer = String::new();
        from.read_line(&mut answer).unwrap();
        answer
    };
    let hello = ask(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#);
    assert!(hello.contains(r#""protocolVersion":"2025-11-25""#), "{hello}");
    let voices = ask(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"list_voices"}}"#);
    assert!(voices.contains("Trúc Ly") && voices.contains(r#""isError":false"#), "{voices}");
    let bad = ask(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"speak","arguments":{}}}"#);
    assert!(bad.contains(r#""isError":true"#), "{bad}");
    drop(to);
    assert!(child.wait().unwrap().success());
}
