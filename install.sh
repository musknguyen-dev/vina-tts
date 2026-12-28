#!/bin/sh
# Installs vina-tts for this user on Linux and macOS. No administrator needed.
#
#   curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh | sh
#
# Options (after `sh -s --` when piped):
#   --no-model        do not download the speech model (about 410 MB) now
#   --from-source     compile it here instead of taking the finished program
#   --archive FILE    install a release archive that is already on this computer
#   --uninstall       remove the program; your voices and the model are kept
set -eu

REPO=musknguyen-dev/vina-tts
BIN="${VINA_BIN:-$HOME/.local/bin}"
MARK='# added by vina-tts'
model=yes source=no archive='' uninstall=no

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
has() { command -v "$1" >/dev/null 2>&1; }
fetch() {
  if has curl; then curl -fsSL --proto '=https' --retry 3 -o "$2" "$1"
  elif has wget; then wget -qO "$2" "$1"
  else die "curl or wget is needed"; fi
}
sha256() { if has sha256sum; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

launcher() {
  if [ "$(uname -s)" = Darwin ]; then echo "$HOME/Applications/vina-tts.command"
  else echo "${XDG_DATA_HOME:-$HOME/.local/share}/applications/vina-tts.desktop"; fi
}

remove() {
  if [ -x "$BIN/vina-tts" ]; then "$BIN/vina-tts" mcp remove || true; fi
  rm -f "$BIN/vina-tts" "$(launcher)"
  for f in "$HOME/.profile" "$HOME/.bashrc" "$HOME/.zshrc"; do
    if [ -f "$f" ] && grep -qF "$MARK" "$f"; then
      grep -vF "$MARK" "$f" > "$f.vina" || true
      cat "$f.vina" > "$f"; rm -f "$f.vina"
    fi
  done
  say "vina-tts is removed. The model and your voices are still in ${VINA_HOME:-$HOME/.vina-tts}."
}

target() {
  case "$(uname -s)" in
    Darwin)
      # A shell under Rosetta says x86_64 on an Apple chip.
      if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ]; then echo aarch64-apple-darwin
      else echo x86_64-apple-darwin; fi ;;
    Linux)
      case "$(uname -m)" in
        x86_64 | amd64) echo x86_64-unknown-linux-gnu ;;
        aarch64 | arm64) echo aarch64-unknown-linux-gnu ;;
      esac ;;
  esac
}

# Puts the program of an archive into $tmp/vina-tts, if it runs here.
unpack() {
  mkdir "$tmp/out"
  tar -xzf "$1" -C "$tmp/out" || return 1
  found=$(find "$tmp/out" -type f -name vina-tts | head -n 1)
  [ -n "$found" ] || return 1
  chmod +x "$found"
  # Fails, for example, where the C library is older than the program expects.
  "$found" --version >/dev/null 2>&1 || return 1
  mv "$found" "$tmp/vina-tts"
}

download() {
  t=$(target)
  [ -n "$t" ] || { say "There is no finished program for $(uname -s) on $(uname -m)."; return 1; }
  base="https://github.com/$REPO/releases/latest/download"
  fetch "$base/SHA256SUMS.txt" "$tmp/sums" 2>/dev/null || { say "There is no finished release yet."; return 1; }
  line=$(grep -- "-$t\.tar\.gz\$" "$tmp/sums" | head -n 1)
  name=${line##* }; name=${name#\*}
  [ -n "$name" ] || { say "The release has no program for $t."; return 1; }
  say "Downloading $name"
  fetch "$base/$name" "$tmp/archive" || die "the download failed"
  [ "$(sha256 "$tmp/archive")" = "${line%% *}" ] || die "the download is damaged: its SHA-256 is wrong"
  unpack "$tmp/archive" || { say "The finished program does not run on this system."; return 1; }
}

compile() {
  if ! has cargo && [ -x "$HOME/.cargo/bin/cargo" ]; then PATH="$HOME/.cargo/bin:$PATH"; fi
  has cargo || die "compiling needs Rust. Install it from https://rustup.rs and run this again."
  say "Compiling vina-tts. This takes a few minutes."
  cargo install --git "https://github.com/$REPO" --locked --root "$tmp/cargo" vina-tts
  mv "$tmp/cargo/bin/vina-tts" "$tmp/vina-tts"
}

add_to_path() {
  case ":$PATH:" in *":$BIN:"*) return ;; esac
  for f in "$HOME/.profile" "$HOME/.bashrc" "$HOME/.zshrc"; do
    # macOS starts with zsh and without a .zshrc.
    if [ -f "$f" ] || { [ "$f" = "$HOME/.zshrc" ] && [ "$(uname -s)" = Darwin ]; } || [ "$f" = "$HOME/.profile" ]; then
      # shellcheck disable=SC2016
      grep -qsF "$MARK" "$f" || printf '\nexport PATH="%s:$PATH" %s\n' "$BIN" "$MARK" >> "$f"
    fi
  done
  say "Open a new terminal so that it finds the command vina-tts."
}

add_launcher() {
  f=$(launcher)
  mkdir -p "$(dirname "$f")"
  if [ "$(uname -s)" = Darwin ]; then
    printf '#!/bin/sh\nexec "%s" serve --open\n' "$BIN/vina-tts" > "$f"
    chmod +x "$f"
  else
    printf '[Desktop Entry]\nType=Application\nName=vina-tts\nComment=Vietnamese text to speech\nExec="%s" serve --open\nTerminal=true\nCategories=AudioVideo;Audio;\n' "$BIN/vina-tts" > "$f"
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --no-model) model=no ;;
    --from-source) source=yes ;;
    --archive) [ $# -gt 1 ] || die "--archive needs a file"; archive=$2; shift ;;
    --uninstall) uninstall=yes ;;
    *) die "unknown option $1" ;;
  esac
  shift
done
if [ $uninstall = yes ]; then remove; exit; fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' INT TERM
if [ -n "$archive" ]; then unpack "$archive" || die "$archive holds no vina-tts that runs here"
elif [ $source = yes ] || ! download; then compile; fi

mkdir -p "$BIN"
# Into place in one step, also while an older one is running.
cp "$tmp/vina-tts" "$BIN/.vina-tts.new"
mv -f "$BIN/.vina-tts.new" "$BIN/vina-tts"
say "Installed $("$BIN/vina-tts" --version) in $BIN"
add_to_path
add_launcher
if [ $model = yes ]; then "$BIN/vina-tts" pull; fi
say ""
say "  vina-tts serve --open    the web page, also in your list of applications"
say "  vina-tts mcp add         let Claude, Cursor and other assistants use it"
