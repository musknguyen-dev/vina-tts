# Hướng dẫn vina-tts

[Về trang chính](../README.md) · [English](guide.en.md)

- [Cài đặt](#cài-đặt)
- [Dòng lệnh](#dùng-dòng-lệnh)
- [Khoảng nghỉ](#khoảng-nghỉ)
- [Cảm xúc](#cảm-xúc)
- [Cách đọc riêng cho từ](#cách-đọc-riêng-cho-từ)
- [Podcast](#podcast)
- [Tạo giọng từ bản ghi âm](#tạo-giọng-từ-bản-ghi-âm)
- [Nghe ra chữ](#nghe-ra-chữ)
- [Đọc thứ tiếng khác](#đọc-thứ-tiếng-khác)
- [Tự cải thiện](#tự-cải-thiện)
- [MCP](#mcp)
- [API](#api)
- [Dùng trong Rust](#dùng-trong-rust)
- [Đưa lên web](#đưa-lên-web)

## Cài đặt

| Máy | Cách cài |
|---|---|
| Windows 10, 11 | `irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1 \| iex` |
| macOS (chip Apple và Intel) | `curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh \| sh` |
| Linux x86-64, ARM 64-bit | như macOS |
| Máy chủ, NAS | [Docker](#đưa-lên-web) |
| Điện thoại, máy tính bảng | chạy vina-tts trên máy tính rồi mở trang từ điện thoại, xem bên dưới |

Chương trình được dựng trên chính máy bạn. Nếu máy chưa có [Rust](https://rustup.rs) 1.89 trở lên, bộ cài tải một bản tạm rồi xóa đi khi xong. macOS cần công cụ dòng lệnh của Apple và Linux cần `gcc`; thiếu thì bộ cài chỉ cách cài.

Tùy chọn của bộ cài: `--no-start` không tự mở sau khi cài, `--no-model` chưa tải mô hình, `--uninstall` gỡ. Trên Windows là `-NoStart`, `-NoModel`, `-Uninstall`:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1))) -Uninstall
```

Chạy lại lệnh cài để cập nhật cả chương trình lẫn mô hình (`vina-tts pull` chỉ cập nhật mô hình). Mô hình bạn tự luyện không bị thay. Gỡ chương trình không xóa mô hình và giọng của bạn trong `~/.vina-tts`.

Dùng từ điện thoại trong cùng mạng Wi-Fi: chạy `vina-tts serve --host 0.0.0.0 --api-key mat-khau`, rồi mở `http://ĐỊA-CHỈ-IP-CỦA-MÁY-TÍNH:8088`. Trình duyệt chỉ cho dùng micro qua HTTPS nên phần ghi âm không chạy theo cách này.

## Dùng dòng lệnh

```sh
vina-tts voices                                         # xem các giọng
vina-tts speak -f truyen.txt -v "Trúc Ly" -s 1.2 -o truyen.mp3 --srt truyen.srt
vina-tts srt phim.srt -o long-tieng.wav                 # lồng tiếng theo phụ đề
vina-tts clone "Giọng tôi" ghi-am.wav                   # học một giọng
vina-tts blend "Giọng mới" "Trúc Ly:60" "Ngọc Huyền:40" # pha giọng
vina-tts preview "Giá 1.250.000đ"                       # xem sẽ đọc thế nào
vina-tts shrink mo-hinh-nho                             # chép mô hình ra bản nhỏ hơn một nửa
vina-tts --help
```

Dùng bản nhỏ: đặt biến môi trường `VINA_HOME` là thư mục vừa tạo. Giọng của bạn (thư mục `voices`) cần chép sang nếu muốn dùng tiếp.

Xuất MP3, Opus, AAC, FLAC cần có `ffmpeg`. WAV thì không.

Kịch bản nhiều giọng: dòng bắt đầu bằng `@Tên giọng:` được đọc bằng giọng đó.

```text
@Hải Đăng: Chào em, hôm nay em thế nào?
@Trúc Ly: Dạ, em khỏe ạ.
```

## Khoảng nghỉ

`[nghỉ 1.5s]` hoặc `[ngắt 500ms]` chèn một khoảng lặng, dài nhất 10 giây. `[nghỉ]` là nửa giây.

```text
Và người thắng cuộc là... [nghỉ 1.5s] đội số ba!
```

## Cảm xúc

Đặt cảm xúc trước câu, trong ngoặc vuông. Có hiệu lực tới cảm xúc tiếp theo hoặc hết dòng.

```text
[vui] Mẹ ơi, con đỗ rồi! [ngạc nhiên] Con nói thật không đấy?
[buồn] Giá mà bố còn sống. [bình thường] Hai mẹ con ngồi lặng một lúc.
```

Có năm loại: `[vui]`, `[buồn]`, `[giận]`, `[ngạc nhiên]`, `[dịu dàng]`; `[bình thường]` để trở lại giọng thường. Muốn cả bài một cảm xúc: `--mood vui`, hoặc `"mood": "vui"` khi gọi API. Trên trang web, chọn trong ô **Cảm xúc**.

Cảm xúc áp dụng cho cả câu, không nhấn được riêng một chữ. Giọng nghe hơi khác giọng thường một chút.

## Cách đọc riêng cho từ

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

## Nghe ra chữ

```sh
vina-tts languages                      # 73 thứ tiếng, và thứ tiếng nào đã có trên máy
vina-tts languages add vi en            # tải tiếng Việt và tiếng Anh, mỗi gói 30 đến 40 MB
vina-tts listen ghi-am.mp3              # in ra lời
vina-tts listen phim.mp3 -o phim.srt    # làm phụ đề, hoặc .vtt, .txt
vina-tts listen talk.mp3 -l en          # nói rõ thứ tiếng
vina-tts languages remove en
```

Không tải gì cho tới khi bạn thêm một thứ tiếng. Không ghi `-l` thì chương trình tự nhận ra thứ tiếng trong số đã có. Mọi việc chạy trên máy bạn, không gửi đi đâu.

Trên trang web, bấm **Nhận dạng ngay trên máy** để micro dùng phần nghe này thay cho trình duyệt.

### Tự nghe lại

```sh
vina-tts speak -f truyen.txt --check -o truyen.mp3
```

Mỗi câu đọc xong được nghe lại; câu nào nghe ra khác thì đọc lại, nhiều nhất 3 lần, rồi giữ lần rõ nhất. Thời gian tạo khoảng gấp đôi, và âm thanh chỉ có khi đã xong cả bài. Tên riêng lạ hoặc từ mượn có thể vẫn bị nghe nhầm dù đọc đúng.

## Đọc thứ tiếng khác

```sh
vina-tts speak "The train leaves at 9:30." -l en -o train.wav
vina-tts speak -f bonjour.txt -l fr -v M1 -o bonjour.mp3
vina-tts languages add speech           # tải trước, nếu muốn
vina-tts languages remove speech
```

Lần đầu dùng, chương trình tải một tệp 85 MB cho cả 30 thứ tiếng: Ả Rập, Anh, Ba Lan, Bồ Đào Nha, Bulgaria, Croatia, Đan Mạch, Đức, Estonia, Hà Lan, Hàn, Hindi, Hungary, Hy Lạp, Indonesia, Latvia, Litva, Nga, Nhật, Pháp, Phần Lan, Rumani, Séc, Slovakia, Slovenia, Tây Ban Nha, Thổ Nhĩ Kỳ, Thụy Điển, Ukraina và Ý. Chỉ đọc tiếng Việt thì không tải gì thêm.

Có 10 giọng: F1 đến F5 là nữ, M1 đến M5 là nam. Số, giờ, phần trăm, đô la và euro được đọc bằng chữ của thứ tiếng đó. `--steps 4` nhanh gấp đôi, kém rõ hơn một chút. Cảm xúc, podcast, dấu nghỉ, giọng tự tạo và `--check` chỉ dành cho tiếng Việt.

Mô hình này là Supertonic 3 của Supertone, nén còn 6 bit, theo giấy phép OpenRAIL-M: không dùng để giả giọng người khác hay lừa dối, và phải cho người nghe biết đó là giọng máy.

## Tự cải thiện

Nghe câu nào sai, bôi đen câu đó trên trang web rồi bấm **Báo đọc sai**. Câu được lưu trên máy chạy vina-tts và được luyện trước ở lần cải thiện sau. Cách chạy: [tools/improve](../tools/improve/README.md).

## MCP

Trợ lý AI có hỗ trợ [MCP](https://modelcontextprotocol.io) có thể dùng vina-tts trên máy bạn:

```sh
vina-tts mcp add       # thêm vào Claude Desktop, Claude Code và Cursor nếu máy có
vina-tts mcp config    # in cấu hình để dán vào trợ lý khác
vina-tts mcp remove
```

Khởi động lại trợ lý rồi nói, ví dụ: "Đọc đoạn này bằng giọng Trúc Ly và phát luôn cho tôi nghe".

| Công cụ | Việc |
|---|---|
| `speak` | Đọc văn bản hoặc podcast ra tệp, kèm phụ đề, phát ra loa |
| `list_voices` | Danh sách giọng |
| `dub_subtitles` | Lồng tiếng theo tệp `.srt` |
| `clone_voice` | Học giọng từ bản ghi âm, khi chủ giọng đã đồng ý |
| `transcribe` | Ghi lại lời trong bản ghi âm |
| `teach_word` | Dạy cách đọc một từ |

Tệp được lưu vào thư mục `vina-tts` trong thư mục người dùng; tệp đã có không bao giờ bị ghi đè. Tiếng nói được tạo trên máy bạn, còn những gì bạn viết cho trợ lý thì trợ lý đó vẫn nhận như thường.

## API

Phần mềm nào dùng được API giọng nói của OpenAI thì trỏ sang `http://localhost:8088/v1` là chạy.

```sh
curl http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Xin chào", "voice": "truc-ly", "response_format": "wav"}' -o chao.wav
```

| Đường dẫn | Việc |
|---|---|
| `POST /v1/audio/speech` | `input`, `voice`, `speed`, `response_format`, `stream`; thêm `seed`, `temperature`, `pause`, `loudness`, `podcast`, `check`, `language`, `steps` |
| `POST /v1/audio/subtitled` | Trả âm thanh kèm thời điểm từng câu |
| `POST /v1/audio/transcriptions` | Nghe ra chữ, theo API của OpenAI: `file`, `language`, `response_format` (`json`, `verbose_json`, `text`, `srt`, `vtt`) |
| `GET /v1/languages` | Các thứ tiếng nghe được và đọc được |
| `POST /v1/languages` | Tải thêm một thứ tiếng để nghe: `language`; hoặc phần đọc 30 thứ tiếng: `"speech": true` |
| `GET /v1/voices` | Danh sách giọng; `?language=en` cho thứ tiếng khác |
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
