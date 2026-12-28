# Hướng dẫn vina-tts

[Về trang chính](../README.md) · [English](guide.en.md)

- [Dòng lệnh](#dùng-dòng-lệnh)
- [Khoảng nghỉ và cách đọc từ](#khoảng-nghỉ-và-cách-đọc-từ)
- [Podcast](#podcast)
- [Tạo giọng từ bản ghi âm](#tạo-giọng-từ-bản-ghi-âm)
- [Tự cải thiện](#tự-cải-thiện)
- [API](#api)
- [Dùng trong Rust](#dùng-trong-rust)
- [Đưa lên web](#đưa-lên-web)

## Dùng dòng lệnh

```sh
vina-tts voices                                         # xem các giọng
vina-tts speak -f truyen.txt -v "Trúc Ly" -s 1.2 -o truyen.mp3 --srt truyen.srt
vina-tts srt phim.srt -o long-tieng.wav                 # lồng tiếng theo phụ đề
vina-tts clone "Giọng tôi" ghi-am.wav                   # học một giọng
vina-tts blend "Giọng mới" "Trúc Ly:60" "Ngọc Huyền:40" # pha giọng
vina-tts preview "Giá 1.250.000đ"                       # xem sẽ đọc thế nào
vina-tts --help
```

Xuất MP3, Opus, AAC, FLAC cần có `ffmpeg`. WAV thì không.

Kịch bản nhiều giọng: dòng bắt đầu bằng `@Tên giọng:` được đọc bằng giọng đó.

```text
@Hải Đăng: Chào em, hôm nay em thế nào?
@Trúc Ly: Dạ, em khỏe ạ.
```

## Khoảng nghỉ và cách đọc từ

`[nghỉ 1.5s]` hoặc `[ngắt 500ms]` chèn một khoảng lặng, dài nhất 10 giây. `[nghỉ]` là nửa giây.

```text
Và người thắng cuộc là... [nghỉ 1.5s] đội số ba!
```

Tên riêng, từ viết tắt hay ký hiệu nào cần đọc khác thì dạy một lần, từ đó về sau luôn đọc như vậy:

```sh
vina-tts teach "TP.HCM" "thành phố Hồ Chí Minh"
vina-tts words            # xem các từ đã dạy
vina-tts forget "TP.HCM"
```

Trên trang web, mở khung **Cách đọc riêng cho từ**.

## Podcast

```text
@Hải Đăng: Nghe nói em vừa bỏ việc về quê mở quán cà phê hả?
@Trúc Ly: Dạ đúng rồi anh. Tháng đầu lỗ sạch luôn, cả ngày bán được hai ly, mà một ly là --
@Hải Đăng: Đừng nói là mẹ em mua nha?
@Trúc Ly: Đúng rồi, mẹ em mua thật!
@Hải Đăng: (trời ơi)

@Hải Đăng: Thế bây giờ quán ra sao?
```

```sh
vina-tts podcast -f chuyen.txt -o chuyen.mp3
```

- Khoảng cách giữa hai lượt nói tùy nội dung: "dạ" và "đúng rồi" đáp ngay, câu hỏi được trả lời nhanh, "để em nghĩ" thì chậm hơn.
- `--` ở cuối dòng: người sau chen ngang.
- `(dạ)` cả dòng trong ngoặc: người nghe đệm nhỏ khi người kia đang nói.
- Dòng trống: chuyển sang chuyện khác, nghỉ lâu hơn.
- Khi một người kể dài, người nghe tự đệm "dạ" hoặc "ừ". Tắt bằng `--no-reactions`.

Trên trang web, bật ô **Podcast**. Trong API, thêm `"podcast": true`, và `"reactions": false` nếu không muốn tự đệm. Podcast được gửi khi đã xong cả bài, không phát dần.

## Tạo giọng từ bản ghi âm

Tốt nhất là 10 đến 30 giây, một người nói, trong phòng yên tĩnh. Ngắn nhất là 3 giây. Bản ghi sạch mất khoảng 4 giây; bản ghi ồn phải lọc mất khoảng 9 giây.

Chương trình tự chọn đoạn tốt nhất, lọc ồn khi cần, cắt tiếng ù trầm, đọc thử rồi chấm độ giống. Giọng nào quá nhiều âm trầm hoặc thiếu độ rõ thì được cân lại cho tự nhiên. Nó cũng báo khi bản ghi ồn, vỡ tiếng, quá ngắn hoặc có người khác nói.

Trên 9 bản ghi mẫu, 4 câu mỗi giọng, tạo 3 lượt, Whisper large-v3 nghe sai 6,3% số chữ, ngang với các giọng có sẵn. Chữ đầu câu là chỗ dễ hỏng nhất: sai 14%, giảm từ 28% nhờ thêm khoảng lặng sau bản mẫu.

## Tự cải thiện

Nghe câu nào sai, bôi đen câu đó trên trang web rồi bấm **Báo đọc sai**. Câu được lưu trên máy chạy vina-tts và được luyện trước ở lần cải thiện sau. Cách chạy: [tools/improve](../tools/improve/README.md).

## API

Phần mềm nào dùng được API giọng nói của OpenAI thì trỏ sang `http://localhost:8088/v1` là chạy.

```sh
curl http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Xin chào", "voice": "truc-ly", "response_format": "wav"}' -o chao.wav
```

| Đường dẫn | Việc |
|---|---|
| `POST /v1/audio/speech` | `input`, `voice`, `speed`, `response_format`, `stream`; thêm `seed`, `temperature`, `pause`, `loudness`, `podcast` |
| `POST /v1/audio/subtitled` | Trả âm thanh kèm thời điểm từng câu |
| `GET /v1/voices` | Danh sách giọng |
| `POST /v1/voices?name=Tên` | Tạo giọng từ tệp ghi âm trong thân yêu cầu |
| `DELETE /v1/voices/{id}` | Xóa giọng của bạn |
| `GET /v1/words` | Các từ đã dạy và cách đọc |
| `POST /v1/words` | Dạy cách đọc một từ: `word`, `text` |
| `DELETE /v1/words/{từ}` | Quên một từ |
| `POST /v1/mistakes` | Báo câu đọc sai để luyện: `text`, `voice` |

Máy chủ chỉ nhận kết nối từ chính máy này. Muốn mở ra mạng thì dùng `--host 0.0.0.0 --api-key ...`.

## Dùng trong Rust

```rust
use vina_tts::{Options, Tts};

let tts = Tts::open(&vina_tts::home())?;
let speech = tts.speak("Xin chào Việt Nam!", &Options::default())?;
vina_tts::audio::write_wav("chao.wav".as_ref(), &speech.samples, speech.rate)?;
```

`Tts::stream` trả âm thanh dần trong lúc tạo.

## Đưa lên web

`Dockerfile` đóng gói máy chủ; thư mục `web` là trang và cổng chuyển tiếp chạy trên Cloudflare Workers. Đặt `VINA_API_KEY` để trang đòi mật khẩu, và gắn ổ đĩa vào `/model/voices` để giữ giọng và cách đọc từ mà người dùng đã thêm.

```sh
docker build -t vina-tts .
docker run -p 8080:8080 -e VINA_API_KEY=mat-khau -v vina-voices:/model/voices vina-tts
```

Phần Cloudflare: chép `web/wrangler.jsonc` thành `web/wrangler.local.jsonc`, điền địa chỉ máy chủ rồi chạy `npx wrangler deploy -c wrangler.local.jsonc` trong thư mục `web`.
