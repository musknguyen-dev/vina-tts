// Turns the page into its trial for visitors without the password. It runs
// after the script of the page and uses what is defined there.
// The owner opens /#all and enters the password to have everything.
(async () => {
  const REPO = "https://github.com/musknguyen-dev/vina-tts";
  const root = document.documentElement, show = () => root.classList.remove("wait");
  if (location.hash === "#all" || store.get("key")) return show();
  let set;
  try { set = await (await fetch("/trial")).json(); } catch {}
  if (!set?.trial) return show();

  const W = {
    vi: { line: `Bản dùng thử: tối đa ${set.most} ký tự mỗi lần, 20 lần mỗi ngày. Muốn dùng không giới hạn, tạo giọng của mình và làm podcast dài, hãy cài miễn phí về máy.`, install: "Cài về máy", star: "Tặng sao trên GitHub", like: "Bạn thấy giọng đọc ổn chứ?", likeNote: "vina-tts miễn phí và mở mã nguồn. Nếu thấy hữu ích, một ngôi sao trên GitHub sẽ giúp nhiều người biết đến dự án hơn.",
      sent: "Văn bản được gửi tới máy chủ để tạo giọng và không được lưu lại.", copied: "Mới: các giọng Việt như Hải Đăng, Ngọc Huyền cũng nói được tiếng này. Kéo danh sách giọng đọc xuống để chọn.", terms: "Các giọng F1 đến M5 dùng mô hình Supertonic 3. Khi dùng, bạn đồng ý với điều khoản OpenRAIL-M: không giả giọng người khác, không lừa dối hay gây hại.", robot: "Đang kiểm tra bạn không phải người máy…", tick: "Hãy đánh dấu ô bên dưới để xác nhận bạn không phải người máy.", robotNo: "Chưa xác nhận được bạn không phải người máy. Hãy tải lại trang rồi thử lại.",
      long: `Mỗi lần tối đa ${set.most} ký tự.`, minute: "Bạn bấm hơi nhanh. Hãy chờ một phút rồi thử lại.", today: "Bạn đã dùng hết 20 lượt thử hôm nay. Cài về máy để dùng không giới hạn, miễn phí.", full: "Hôm nay trang dùng thử đã hết lượt cho mọi người. Mai bạn quay lại nhé, hoặc cài về máy để dùng ngay.", voice: "Bản dùng thử chỉ có các giọng trong danh sách.", down: "Máy tạo giọng đang khởi động. Hãy thử lại sau vài giây." },
    en: { line: `Trial: up to ${set.most} characters at a time, 20 times a day. Install it for free to have no limits, your own voice and long podcasts.`, install: "Install it", star: "Star on GitHub", like: "Do you like the voice?", likeNote: "vina-tts is free and open source. If you find it useful, a star on GitHub helps others discover it.",
      sent: "Your text is sent to the server to make the speech and is not kept.", copied: "New: the Vietnamese voices, such as Hải Đăng and Ngọc Huyền, speak this language too. Scroll down the list of voices to choose one.", terms: "The voices F1 to M5 use the Supertonic 3 model. By using them you accept the OpenRAIL-M terms: no impersonation, deception or harm.", robot: "Checking that you are not a robot…", tick: "Tick the box below to confirm that you are not a robot.", robotNo: "It could not be confirmed that you are not a robot. Reload the page and try again.",
      long: `At most ${set.most} characters at a time.`, minute: "That was a little fast. Wait a minute and try again.", today: "You have used today's 20 tries. Install it to have no limits, for free.", full: "Today's tries are used up for everybody. Come back tomorrow, or install it now.", voice: "The trial has the voices of the list only.", down: "The speech engine is starting. Try again in a few seconds." },
  };
  const w = k => W[lang][k], make = (tag, more) => Object.assign(document.createElement(tag), more);
  const link = (key, href, main) => { const a = make("a", { className: "button" + (main ? " main" : ""), href, target: "_blank", rel: "noopener" }); a.dataset.w = key; return a; };
  const text = (tag, key, className = "") => { const e = make(tag, { className }); e.dataset.w = key; return e; };

  // What only works with the password goes away.
  ["mirror", "wrong", "keybox"].forEach(id => { $(id).hidden = true; });
  document.querySelectorAll("aside details").forEach(e => { e.hidden = true; });
  for (const k in SAMPLES) SAMPLES[k] = SAMPLES[k].filter(x => [...x[1]].length <= set.most);
  if (!SAMPLES.long.length) delete SAMPLES.long;

  const head = make("div", { className: "row" }), other = $("lang");
  other.replaceWith(head);
  head.append(link("star", REPO), other);
  const line = make("div", { className: "card trial" });
  line.append(text("p", "line"), link("install", REPO + "#bắt-đầu"));
  document.querySelector("header").after(line);
  const count = make("output", { id: "count" }), sent = text("p", "sent", "note");
  $("mood").after(count);
  document.querySelector(".bar").after(sent);
  const terms = text("a", "terms", "note");
  Object.assign(terms, { href: REPO + "/releases/download/v0.3.0/LICENSE-langs-OpenRAIL-M", target: "_blank", rel: "noopener" });
  const copied = text("p", "copied", "note");
  sent.after(copied, terms);
  const length = () => { const n = [...$("text").value].length; count.textContent = `${n}/${set.most}`; count.classList.toggle("over", n > set.most); };
  $("text").addEventListener("input", length);
  const shown = () => { const vi = tongue === "vi"; terms.hidden = vi; copied.hidden = !ears?.voices?.languages.includes(tongue); $(vi ? "mood" : "tongueAdd").after(count); length(); };
  $("tongue").addEventListener("change", shown); shown();
  const like = make("div", { className: "card like" }), words1 = make("div");
  words1.append(text("b", "like"), text("p", "likeNote", "note"));
  like.append(words1, link("star", REPO, true));
  $("result").append(like);
  const box = make("div", { id: "robot" });
  $("status").after(box);

  const pageWords = words;
  words = () => { pageWords(); document.querySelectorAll("[data-w]").forEach(e => { e.textContent = w(e.dataset.w); }); };
  words(); length(); show();

  // The check, only when somebody wants to listen, and then once an hour.
  let until = 0, ready, widget, settle;
  const token = () => new Promise((yes, no) => {
    settle = { yes, no };
    ready ||= new Promise((ok, bad) => {
      document.head.append(make("script", { src: "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit", onload: ok, onerror: () => { ready = null; bad(); } }));
    });
    ready.then(() => {
      if (widget !== undefined) turnstile.reset(widget);
      else widget = turnstile.render(box, {
        sitekey: set.sitekey, action: "speak", execution: "execute", appearance: "interaction-only", "refresh-expired": "manual",
        "before-interactive-callback": () => { say(w("tick")); box.scrollIntoView({ block: "center", behavior: "smooth" }); },
        "after-interactive-callback": () => say(w("robot")),
        callback: x => settle.yes(x), "error-callback": () => { settle.no(); return true; }, "timeout-callback": () => settle.no(),
      });
      turnstile.execute(widget);
    }).catch(no);
  });
  async function enter() {
    if (until > Date.now() + 60e3) return;
    say(w("robot"));
    try {
      const r = await fetch("/trial", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token: await token() }) });
      if (!r.ok) throw 0;
      until = (await r.json()).until;
    } catch { throw Error(w("robotNo")); }
  }
  const pageSpeak = speak;
  let busy = false;
  speak = async only => {
    if (busy) return;
    if ([...$("text").value.trim()].length > set.most) return say(w("long"), 1);
    if (!$("text").value.trim()) return say(t("empty"), 1);
    busy = true; $("speak").disabled = true;
    try { await enter(); } catch (e) { return say(e.message, 1); } finally { busy = false; $("speak").disabled = false; }
    return pageSpeak(only);
  };
  api = async (path, options = {}) => {
    let r;
    try { r = await fetch(path, options); } catch (e) { if (e.name === "AbortError") throw e; throw Error(t("down")); }
    if (r.ok) return r;
    let said = {};
    try { said = (await r.json()).error || {}; } catch {}
    if (said.code === "robot") { until = 0; throw Error(w("robotNo")); }
    throw Error(W[lang][said.code] || said.message || r.statusText);
  };
})();
