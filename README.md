# vina-tts

**Đọc tiếng Việt thành tiếng, nhanh, nhẹ và có cảm xúc, ngay trên máy của bạn.** Mô hình mới **vina-tts-micro** chỉ 96 MB. Viết hoàn toàn bằng Rust, không cần Python hay card đồ họa. [English](README.en.md)

[![CI](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

![Trang web của vina-tts](docs/web.png)

Nghe thử: [cảm xúc](docs/samples/cam-xuc.mp3) (micro) · [kể chuyện](docs/samples/ke-chuyen.mp3) · [hai người nói chuyện](docs/samples/hoi-thoai.mp3) · [podcast](docs/samples/podcast.mp3)

**[Dùng thử ngay trên web](https://vina-tts.stevenguyenbt.dev)**, không cần cài đặt.

## Mới: vina-tts-micro

Mô hình chuẩn từ phiên bản 0.2.0: nhỏ hơn một nửa, nhanh hơn và đọc có cảm xúc.

```text
[vui] Mẹ ơi, con đỗ rồi! [ngạc nhiên] Con nói thật không đấy? [bình thường] Mẹ ngồi xuống.
```

- **Nhỏ mà rõ hơn:** mô hình đọc còn 96 MB thay cho 201 MB, tải về 130 MB thay cho 410 MB, mà số từ nghe sai giảm từ 13,3% xuống 9,8%.
- **Đọc đúng số lớn** viết kiểu 1,000 hay 1000000 đồng.
- **Đang dùng bản cũ?** Chạy lại lệnh cài, hoặc `vina-tts pull` nếu chỉ cần mô hình. Mô hình bạn tự luyện được giữ nguyên.

Micro được làm từ trọng số VieNeu v3 Turbo, luyện thêm rồi nén 4 bit.

## Mới: vina-tts-langs

Từ phiên bản 0.3.0, vina-tts đọc thêm 30 thứ tiếng bằng một mô hình riêng, chỉ 85 MB cho tất cả. Ai chỉ đọc tiếng Việt thì không phải tải.

```sh
vina-tts speak "Hello! The train leaves at 9:30." -l en -o hello.wav
```

Nghe thử: [12 thứ tiếng](docs/samples/thu-tieng.mp3). Mô hình là Supertonic 3 của Supertone, nén còn 6 bit và chạy bằng mã Rust của dự án này.

Từ phiên bản 0.4.0, giọng bạn tự tạo và 25 giọng có sẵn cũng nói được tiếng Anh, Đức, Tây Ban Nha, Ý và Hàn (lần đầu tải thêm 76 MB):

```sh
vina-tts clone "Giọng tôi" ghi-am.wav
vina-tts speak "Now I speak English." -l en -v "Giọng tôi" -o english.wav
```

Cách này dùng MOSS-TTS-Nano nén 4 bit. Nó đọc sai nhiều hơn các giọng F1 đến M5; thêm `--check` để chương trình tự nghe và đọc lại câu hỏng.

## Bảng so sánh

| | **vina-tts-micro** | **vina-tts-langs** | vina-tts 0.1.0 | VieNeu v3 Turbo |
|---|---|---|---|---|
| Thứ tiếng | Việt, và từ tiếng Anh xen kẽ | **30 thứ tiếng**: Anh, Nhật, Hàn, Pháp, Đức... | Việt, và từ tiếng Anh xen kẽ | Việt, Anh |
| Đọc 54 giây tiếng nói | **2,1 giây** | ngang micro (1) | 2,5 giây | 27,7 giây |
| Bộ nhớ cao nhất | **348 MB** | **220 MB** | 449 MB | 972 MB |
| Mở mô hình | **0,01 giây** | 0,17 giây | **0,01 giây** | 5,7 giây |
| Số từ nghe sai | **9,8%** | 1,5% (2) | 13,3% | 14,4% |
| Mô hình đọc | **96 MB** | **85 MB** | 201 MB | chưa đo |
| Cảm xúc trong văn bản | **5 sắc thái cho cả câu** | chưa có | chưa có | 3 âm thanh |
| Giọng có sẵn | 25 | 10 | 25 | 25 |
| Tạo giọng từ bản ghi âm | có | Anh, Đức, Tây Ban Nha, Ý, Hàn (thêm 76 MB) | có | có |
| Cài đặt | một tệp 21 MB và mô hình | thêm một tệp 85 MB | một tệp 17 MB và mô hình | Python, các gói và mô hình |
| Văn bản của bạn | ở lại trên máy | ở lại trên máy | ở lại trên máy | ở lại trên máy |
| Chi phí | miễn phí | miễn phí | miễn phí | miễn phí |
| Mã nguồn | mở | mở | mở | mở |

Đo trên Intel Core i5-14400, VieNeu dùng bản int8. Số từ nghe sai, trừ langs: cả ba cùng đọc 100 câu chưa từng dùng để luyện, với 25 giọng, mỗi câu 3 lần, rồi Whisper large-v2 nghe lại. Micro được luyện với một máy nghe cùng họ, nên với tai người chênh lệch có thể nhỏ hơn.

(1) Đo xen kẽ với micro trên cùng máy: hai mô hình mất thời gian như nhau.

(2) Bài thi khác nên không so thẳng được với các cột kia: 90 câu của 30 thứ tiếng, 10 giọng, tinyasr nghe lại; tiếng Nhật không tính vì không tách từ. Tốt nhất là Anh, Đức, Hàn, Nga; yếu nhất là Bồ Đào Nha, Hà Lan và Nhật.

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

### Các lệnh cài đặt

| Việc | Lệnh |
|---|---|
| Cài mới, hoặc cập nhật bản đang dùng | chạy lệnh cài ở trên |
| Chỉ cập nhật mô hình tiếng Việt (micro) | `vina-tts pull` |
| Tải trước 30 thứ tiếng để đọc (langs, 85 MB) | `vina-tts languages add speech` |
| Bỏ phần 30 thứ tiếng | `vina-tts languages remove speech` |
| Tải trước phần cho giọng của bạn nói ngoại ngữ (76 MB) | `vina-tts languages add voices` |
| Thêm tiếng để nghe ra chữ (30 đến 40 MB mỗi gói) | `vina-tts languages add vi en` |
| Xem máy đã có gì | `vina-tts languages` |
| Dùng trong Claude, Cursor | `vina-tts mcp add` |
| Gỡ trên Windows | `& ([scriptblock]::Create((irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1))) -Uninstall` |
| Gỡ trên macOS và Linux | `curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh \| sh -s -- --uninstall` |

Không cần tải trước langs: lần đầu dùng `-l en`, hoặc bấm nút tải trên trang web, là đủ.

## Làm được gì

- **Podcast:** các giọng trò chuyện tự nhiên, trả lời nhanh chậm theo câu hỏi, đệm "dạ", "ừ" và chen ngang được.
- **Tự cải thiện:** mô hình tự đọc, tự chấm và học từ bản đọc rõ nhất; bản mới chỉ được giữ khi thi tốt hơn bản cũ. [Cách làm](tools/improve/README.md)
- **Tạo giọng** từ 10 đến 30 giây ghi âm, hoặc pha các giọng với nhau.
- **Nói vào micro, ra giọng khác** ngay khi bạn ngắt hơi, tối đa 3 giọng cùng lúc.
- **Nghe ra chữ** 73 thứ tiếng, ngay trên máy: `vina-tts listen ghi-am.mp3`. Mỗi thứ tiếng 30 đến 40 MB, chỉ tải khi bạn cần.
- **Đọc 30 thứ tiếng khác**, như Anh, Nhật, Hàn, Pháp, Đức: `vina-tts speak "Hello" -l en -o a.wav`. Một tệp 85 MB cho tất cả, chỉ tải khi bạn dùng. [Cách dùng](docs/huong-dan.md#đọc-thứ-tiếng-khác)
- **Tự nghe lại**: `--check` nghe từng câu vừa đọc, câu nào chưa rõ thì đọc lại.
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
- Chưa đọc được tiếng Trung. Các thứ tiếng khác chưa có cảm xúc, podcast và giọng tự tạo.
- Chỉ chạy bằng CPU; chip ARM chưa thử trên máy thật.
- Khi nói vào micro mà chưa tải phần nghe tiếng Việt, trình duyệt nhận dạng lời: Chrome và Edge gửi tiếng tới máy chủ của họ. Bấm **Nhận dạng ngay trên máy** để không gửi gì đi.

Chỉ tạo giọng của người đã đồng ý, và cho người nghe biết đó là giọng máy.

## Giấy phép

Mã nguồn và mô hình micro: [Apache 2.0](LICENSE), dùng được cho mục đích thương mại. Mô hình langs: [OpenRAIL-M](https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE), có điều khoản cấm dùng để giả giọng, lừa dối hoặc gây hại, và buộc cho biết tiếng nói là do máy tạo. Thành phần của bên thứ ba: [NOTICE](NOTICE).

[Đóng góp](CONTRIBUTING.md) · [Quy tắc ứng xử](CODE_OF_CONDUCT.md) · [Bảo mật](SECURITY.md) · [Thay đổi](CHANGELOG.md)
