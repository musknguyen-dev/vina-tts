# vina-tts

**Đọc tiếng Việt thành tiếng, nhanh và nhẹ, ngay trên máy của bạn.** Viết hoàn toàn bằng Rust, không cần Python hay card đồ họa. [English](README.en.md)

[![CI](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

![Trang web của vina-tts](docs/web.png)

Nghe thử: [kể chuyện](docs/samples/ke-chuyen.mp3) · [hai người nói chuyện](docs/samples/hoi-thoai.mp3) · [podcast](docs/samples/podcast.mp3)

## So sánh với VieNeu-TTS

| | **vina-tts** | VieNeu v3 Turbo | VieNeu v4 |
|---|---|---|---|
| Đọc 54 giây tiếng nói | **4,4 giây** | 27,7 giây | chưa đo |
| Bộ nhớ cao nhất | **347 MB** | 972 MB | không dùng máy bạn |
| Mở mô hình | **0,01 giây** | 5,7 giây | không cần |
| Số từ nghe sai | 7,7% | 6,7% | chưa đo |
| Cảm xúc trong văn bản | chưa có | **3 âm thanh** | **5 âm thanh** |
| Giọng có sẵn | 25 | 25 | **hơn 700** |
| Tạo giọng từ bản ghi âm | có | có | có, trên web của họ |
| Cài đặt | một tệp 19 MB và mô hình | Python, các gói và mô hình | không cần |
| Văn bản của bạn | ở lại trên máy | ở lại trên máy | gửi tới máy chủ của họ |
| Chi phí | miễn phí | miễn phí | miễn phí 3.000 ký tự mỗi ngày, sau đó trả phí |
| Mã nguồn | mở | mở | đóng |

<sub>Đo ngày 27/12/2026 trên Core i5-14400, Windows 11, 8 luồng, gói `vieneu` 3.9.2 bản int8. Số từ nghe sai: 40 câu, 4 giọng, mỗi câu đọc 2 lượt, Whisper large-v3 nghe lại; chênh lệch nằm trong mức ngẫu nhiên. Hai bản chạy trên máy dùng chung một mô hình mã nguồn mở nên chất giọng ngang nhau; khác nhau ở phần chạy mô hình.</sub>

## Bắt đầu

Windows, trong PowerShell:

```powershell
irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1 | iex
```

macOS và Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh | sh
```

Lệnh này cài chương trình, tải mô hình một lần (khoảng 410 MB) và thêm vina-tts vào danh sách ứng dụng. Không cần quyền quản trị. Nếu chưa có bản dựng sẵn cho máy bạn, nó tự biên dịch và cần [Rust](https://rustup.rs) 1.89 trở lên.

```sh
vina-tts serve --open     # mở trang web trên máy bạn
```

Hoặc đọc thẳng ra tệp:

```sh
vina-tts speak "Chào cả nhà, hôm nay là ngày 28/12/2026." -o chao.wav
```

## Làm được gì

- **Podcast:** các giọng trò chuyện tự nhiên, trả lời nhanh chậm theo câu hỏi, đệm "dạ", "ừ" và chen ngang được.
- **Tự cải thiện:** mô hình tự đọc, tự chấm và học từ bản đọc rõ nhất; bản mới chỉ được giữ khi thi tốt hơn bản cũ. [Cách làm](tools/improve/README.md)
- **Tạo giọng** từ 10 đến 30 giây ghi âm, hoặc pha các giọng với nhau.
- **Nói vào micro, ra giọng khác** ngay khi bạn ngắt hơi, tối đa 3 giọng cùng lúc.
- **Đọc đúng** số, ngày, tiền, đơn vị, viết tắt và từ tiếng Anh xen trong câu. Từ nào muốn đọc khác thì dạy một lần.
- **Phụ đề** SRT/VTT khớp tiếng, lồng tiếng từ phụ đề, kịch bản nhiều giọng.
- **Phát ngay:** tiếng đầu tiên sau khoảng 0,2 giây, kể cả văn bản dài.
- **MCP:** Claude, Cursor và trợ lý AI khác dùng được ngay sau `vina-tts mcp add`. [Cách dùng](docs/huong-dan.md#mcp)
- **API tương thích OpenAI**, dùng được như thư viện Rust.

Cách dùng từng phần: **[Hướng dẫn](docs/huong-dan.md)**

## Giới hạn

- Mô hình là mô hình mã nguồn mở có sẵn, không phải huấn luyện từ đầu.
- Đọc giọng trung tính: chưa có cảm xúc, tiếng cười hay thì thầm.
- Tự cải thiện cần card NVIDIA 6 GB. Nó sửa phát âm, không tạo thêm giọng mới.
- Chỉ đọc tiếng Việt và từ tiếng Anh xen kẽ. Chỉ chạy bằng CPU; chip ARM chưa thử trên máy thật.
- Khi nói vào micro, trình duyệt nhận dạng lời: Chrome và Edge gửi tiếng tới máy chủ của họ.

Chỉ tạo giọng của người đã đồng ý, và cho người nghe biết đó là giọng máy.

## Giấy phép

[Apache 2.0](LICENSE), dùng được cho mục đích thương mại. Thành phần của bên thứ ba: [NOTICE](NOTICE).

[Đóng góp](CONTRIBUTING.md) · [Quy tắc ứng xử](CODE_OF_CONDUCT.md) · [Bảo mật](SECURITY.md) · [Thay đổi](CHANGELOG.md)
