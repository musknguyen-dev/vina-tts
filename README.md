# vina-tts

**Đọc tiếng Việt thành tiếng, nhanh, nhẹ và có cảm xúc, ngay trên máy của bạn.** Mô hình mới **vina-tts-micro** chỉ 96 MB. Viết hoàn toàn bằng Rust, không cần Python hay card đồ họa. [English](README.en.md)

[![CI](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

![Trang web của vina-tts](docs/web.png)

Nghe thử: [cảm xúc](docs/samples/cam-xuc.mp3) (micro) · [kể chuyện](docs/samples/ke-chuyen.mp3) · [hai người nói chuyện](docs/samples/hoi-thoai.mp3) · [podcast](docs/samples/podcast.mp3)

**[Dùng thử ngay trên web](https://vina-tts.stevenguyenbt.dev)**, không cần cài đặt (trang web còn dùng bản 0.1.0, chưa có cảm xúc).

## Mới: vina-tts-micro

Mô hình chuẩn từ phiên bản 0.2.0: nhỏ hơn một nửa, nhanh hơn và đọc có cảm xúc.

| | Bản 0.1.0 | **vina-tts-micro** |
|---|---|---|
| Tải về | 410 MB | **130 MB** |
| Mô hình đọc | 201 MB | **96 MB** |
| Mô hình tạo giọng | 115 MB | **34 MB** |
| Bộ nhớ cao nhất | 449 MB | **348 MB** |
| Đọc 54 giây tiếng nói | 2,5 giây | **2,1 giây** |
| Đọc một câu | nhanh gấp 8,6 lần lời nói | **nhanh gấp 13,7 lần** |
| Cảm xúc | chưa có | **5 sắc thái** |

```text
[vui] Mẹ ơi, con đỗ rồi! [ngạc nhiên] Con nói thật không đấy? [bình thường] Mẹ ngồi xuống.
```

- **Nhỏ mà vẫn rõ:** trong bài thi 25 giọng, 10,7% từ nghe sai, so với 15,4% của mô hình gốc nén cùng cỡ.
- **Đọc đúng số lớn** viết kiểu 1,000 hay 1000000 đồng.
- **Đang dùng bản cũ?** Chạy lại lệnh cài, hoặc `vina-tts pull` nếu chỉ cần mô hình. Mô hình bạn tự luyện được giữ nguyên.

Micro được làm từ trọng số VieNeu v3 Turbo, luyện thêm rồi nén 4 bit.

## So sánh với VieNeu-TTS

| | **vina-tts** | VieNeu v3 Turbo | VieNeu v4 |
|---|---|---|---|
| Đọc 54 giây tiếng nói | **2,1 giây** | 27,7 giây | chưa đo |
| Bộ nhớ cao nhất | **348 MB** | 972 MB | không dùng máy bạn |
| Mở mô hình | **0,01 giây** | 5,7 giây | không cần |
| Số từ nghe sai | 7,7% | 6,7% | chưa đo |
| Cảm xúc trong văn bản | 5 sắc thái cho cả câu | **3 âm thanh** | **5 âm thanh** |
| Giọng có sẵn | 25 | 25 | **hơn 700** |
| Tạo giọng từ bản ghi âm | có | có | có, trên web của họ |
| Cài đặt | một tệp 19 MB và mô hình | Python, các gói và mô hình | không cần |
| Văn bản của bạn | ở lại trên máy | ở lại trên máy | gửi tới máy chủ của họ |
| Chi phí | miễn phí | miễn phí | miễn phí 3.000 ký tự mỗi ngày, sau đó trả phí |
| Mã nguồn | mở | mở | đóng |

Đo với vina-tts-micro trên Intel Core i5-14400; riêng số từ nghe sai đo với bản 0.1.0.

## Bắt đầu

Windows, trong PowerShell:

```powershell
irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1 | iex
```

macOS và Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh | sh
```

Chỉ một lệnh: vina-tts được dựng ngay trên máy bạn, mô hình được tải một lần (130 MB), rồi trang web tự mở. Lần đầu mất vài phút. Không cần quyền quản trị, không cần cài gì trước trên Windows. Lần sau, mở vina-tts từ danh sách ứng dụng, hoặc:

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
- **Cảm xúc:** đặt `[vui]`, `[buồn]`, `[giận]`, `[ngạc nhiên]` hoặc `[dịu dàng]` trước câu. [Cách dùng](docs/huong-dan.md#cảm-xúc)
- **Đọc đúng** số, ngày, tiền, đơn vị, viết tắt và từ tiếng Anh xen trong câu. Từ nào muốn đọc khác thì dạy một lần.
- **Phụ đề** SRT/VTT khớp tiếng, lồng tiếng từ phụ đề, kịch bản nhiều giọng.
- **Phát ngay:** tiếng đầu tiên sau khoảng 0,2 giây, kể cả văn bản dài.
- **MCP:** Claude, Cursor và trợ lý AI khác dùng được ngay sau `vina-tts mcp add`. [Cách dùng](docs/huong-dan.md#mcp)
- **API tương thích OpenAI**, dùng được như thư viện Rust.

Cách dùng từng phần: **[Hướng dẫn](docs/huong-dan.md)**

## Giới hạn

- Mô hình là mô hình mã nguồn mở có sẵn, không phải huấn luyện từ đầu.
- Cảm xúc áp dụng cho cả câu; chưa nhấn được riêng một chữ, chưa có tiếng cười hay thì thầm.
- Tự cải thiện cần card NVIDIA 6 GB. Nó sửa phát âm, không tạo thêm giọng mới.
- Chỉ đọc tiếng Việt và từ tiếng Anh xen kẽ. Chỉ chạy bằng CPU; chip ARM chưa thử trên máy thật.
- Khi nói vào micro, trình duyệt nhận dạng lời: Chrome và Edge gửi tiếng tới máy chủ của họ.

Chỉ tạo giọng của người đã đồng ý, và cho người nghe biết đó là giọng máy.

## Giấy phép

[Apache 2.0](LICENSE), dùng được cho mục đích thương mại. Thành phần của bên thứ ba: [NOTICE](NOTICE).

[Đóng góp](CONTRIBUTING.md) · [Quy tắc ứng xử](CODE_OF_CONDUCT.md) · [Bảo mật](SECURITY.md) · [Thay đổi](CHANGELOG.md)
