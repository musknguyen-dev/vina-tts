#!/bin/sh
# Sets vina-tts up for this user on Linux and macOS and opens its page.
# The program is compiled on this computer. No administrator needed.
#
#   curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh | sh
#
# Options (after `sh -s --` when piped):
#   --no-start        do not start it afterwards
#   --no-model        do not download the speech model (130 MB) and do not start
#   --uninstall       remove the program; your voices and the model are kept
set -eu

REPO=musknguyen-dev/vina-tts
BIN="${VINA_BIN:-$HOME/.local/bin}"
MARK='# added by vina-tts'
model=yes start=yes uninstall=no

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
has() { command -v "$1" >/dev/null 2>&1; }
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

# What the compiler needs from the system: a linker.
linker() {
  if [ "$(uname -s)" = Darwin ]; then
    xcode-select -p >/dev/null 2>&1 && return
    xcode-select --install >/dev/null 2>&1 || true
    die "macOS is now asking to install Apple's command line tools. Agree, wait until it is done and run this again."
  fi
  has cc && return
  if has apt-get; then how='sudo apt-get install -y gcc libc6-dev'
  elif has dnf; then how='sudo dnf install -y gcc'
  elif has pacman; then how='sudo pacman -S --needed gcc'
  elif has zypper; then how='sudo zypper install -y gcc'
  elif has apk; then how='sudo apk add gcc musl-dev'
  else how='install gcc'; fi
  die "a linker is missing. Run this once, then the installer again:  $how"
}

# Uses the Rust that is here, or a copy of its own that is thrown away afterwards.
rust() {
  if ! has cargo && [ -x "$HOME/.cargo/bin/cargo" ]; then PATH="$HOME/.cargo/bin:$PATH"; fi
  minor=$(rustc --version 2>/dev/null | sed -n 's/^rustc 1\.\([0-9]*\)\..*/\1/p')
  if has cargo && [ "${minor:-0}" -ge 89 ]; then return; fi
  say "Fetching the Rust compiler (only for this, removed afterwards)"
  export RUSTUP_HOME="$tmp/rustup" CARGO_HOME="$tmp/cargo" RUSTUP_INIT_SKIP_PATH_CHECK=yes
  unset RUSTUP_TOOLCHAIN || true
  curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o "$tmp/rustup.sh"
  sh "$tmp/rustup.sh" -y -q --no-modify-path --profile minimal --default-toolchain stable >"$tmp/log" 2>&1 ||
    { cat "$tmp/log" >&2; die "the Rust compiler could not be fetched"; }
  PATH="$CARGO_HOME/bin:$PATH"
}

compile() {
  linker
  rust
  say "Compiling vina-tts on this computer. This takes a minute or two."
  # As fast as the release profile when it speaks, and much quicker to compile.
  export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_TARGET_DIR="$tmp/target"
  if [ -f "$here/crates/vina-tts/Cargo.toml" ]; then set -- --path "$here/crates/vina-tts"
  else set -- --git "https://github.com/$REPO" vina-tts; fi
  cargo install --quiet --locked --no-track --root "$tmp/new" "$@"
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
    --no-start) start=no ;;
    --uninstall) uninstall=yes ;;
    *) die "unknown option $1" ;;
  esac
  shift
done
if [ $uninstall = yes ]; then remove; exit; fi

has curl || die "curl is needed"
# Beside this script when it is run from a copy of the source; nothing when piped.
case "$0" in *install.sh) here=$(cd "$(dirname "$0")" && pwd) ;; *) here=/nowhere ;; esac
# In the home folder: /tmp may be small, or not allow programs to run.
tmp=$(mktemp -d "$HOME/.vina-tts-setup.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' INT TERM
compile

mkdir -p "$BIN"
# Into place in one step, also while an older one is running.
cp "$tmp/new/bin/vina-tts" "$BIN/.vina-tts.new"
mv -f "$BIN/.vina-tts.new" "$BIN/vina-tts"
say "Installed $("$BIN/vina-tts" --version) in $BIN"
add_to_path
add_launcher
say ""
say "  vina-tts serve --open    the web page, also in your list of applications"
say "  vina-tts speak Hello -l en -o hello.wav    30 more languages (85 MB on first use)"
say "  vina-tts mcp add         let Claude, Cursor and other assistants use it"
say ""
if [ $model = no ]; then exit; fi
"$BIN/vina-tts" pull
if [ $start = no ]; then exit; fi
rm -rf "$tmp" # exec does not come back to do it
say "The page opens in your browser. Close this window or press Ctrl+C to stop vina-tts."
exec "$BIN/vina-tts" serve --open
