<#
Sets vina-tts up for this user on Windows and opens its page. The program is
compiled on this computer. No administrator and no Visual Studio needed.

  irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1 | iex

With options:
  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1))) -NoStart

  -NoStart         do not start it afterwards
  -NoModel         do not download the speech model (130 MB) and do not start
  -Uninstall       remove the program; your voices and the model are kept
#>
param([switch]$NoStart, [switch]$NoModel, [switch]$Uninstall)

& {
  $ErrorActionPreference = 'Stop'
  $ProgressPreference = 'SilentlyContinue' # downloads are many times slower with it
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072 # TLS 1.2
  $repo = 'musknguyen-dev/vina-tts'
  $bin = if ($env:VINA_BIN) { $env:VINA_BIN } else { Join-Path $env:LOCALAPPDATA 'Programs\vina-tts' }
  $exe = Join-Path $bin 'vina-tts.exe'
  $shortcut = Join-Path ([Environment]::GetFolderPath('Programs')) 'vina-tts.lnk'

  # The user's PATH, without expanding the variables other programs put there.
  function Edit-UserPath([bool]$add) {
    $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
    $old = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    $mine = { $_.TrimEnd('\') -eq $bin }
    $there = @($old -split ';' | Where-Object $mine).Count -gt 0
    $new = $old
    if ($add -and -not $there) { $new = if ($old) { $old.TrimEnd(';') + ";$bin" } else { $bin } }
    if (-not $add -and $there) { $new = @($old -split ';' | Where-Object { -not (& $mine) }) -join ';' }
    if ($new -ne $old) {
      $kind = if ($old) { $key.GetValueKind('Path') } else { 'ExpandString' }
      $key.SetValue('Path', $new, $kind)
      # Tells running programs that something has changed.
      [Environment]::SetEnvironmentVariable('VINA_TTS_SETUP', '1', 'User')
      [Environment]::SetEnvironmentVariable('VINA_TTS_SETUP', $null, 'User')
    }
    $key.Close()
  }

  # A Rust compiler of its own, thrown away afterwards. This kind brings its linker along.
  function Get-Rust {
    Write-Host 'Fetching the Rust compiler (only for this, removed afterwards)'
    $env:RUSTUP_HOME = Join-Path $tmp 'rustup'
    $env:CARGO_HOME = Join-Path $tmp 'cargo'
    $env:RUSTUP_INIT_SKIP_PATH_CHECK = 'yes'
    $env:RUSTUP_TOOLCHAIN = $null
    $url = 'https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-gnu/rustup-init.exe'
    $setup = Join-Path $tmp 'rustup-init.exe'
    Invoke-WebRequest $url -OutFile $setup -UseBasicParsing
    $sum = ([string](Invoke-RestMethod "$url.sha256" -UseBasicParsing)).Trim().Split(' ')[0]
    if ((Get-FileHash $setup -Algorithm SHA256).Hash -ne $sum) { throw 'the download is damaged: its SHA-256 is wrong' }
    & $setup -y -q --no-modify-path --profile minimal --default-host x86_64-pc-windows-gnu --default-toolchain stable -c rust-mingw | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'the Rust compiler could not be fetched' }
    Join-Path $env:CARGO_HOME 'bin\cargo.exe'
  }

  function Invoke-Build([string]$cargo) {
    $from = if ($source) { '--path', (Join-Path $source 'crates\vina-tts') } else { '--git', "https://github.com/$repo", 'vina-tts' }
    # Without the pipe its output would become the result of this function.
    & $cargo install --quiet --locked --no-track --root (Join-Path $tmp 'new') @from | Out-Host
    $LASTEXITCODE -eq 0
  }

  function Build-Program {
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'vina-tts needs a 64-bit Windows' }
    # As fast as the release profile when it speaks, and much quicker to compile.
    $env:CARGO_PROFILE_RELEASE_LTO = 'off'
    $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '16'
    $env:CARGO_TARGET_DIR = Join-Path $tmp 'target'
    $cargo = (Get-Command cargo -ErrorAction SilentlyContinue).Source
    if (-not $cargo) { $cargo = Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe' }
    $rustc = Join-Path (Split-Path $cargo) 'rustc.exe'
    $ready = $false
    if ((Test-Path $cargo) -and (Test-Path $rustc)) {
      # The other kind of Rust for Windows needs the linker of Visual Studio, which may be missing.
      $about = (& $rustc -vV) -join ' '
      $ready = $about -match 'release: 1\.(\d+)\.' -and [int]$Matches[1] -ge 89 -and $about -match 'host: x86_64-pc-windows-gnu( |$)' -and
        (Test-Path (Join-Path (& $rustc --print sysroot) 'lib\rustlib\x86_64-pc-windows-gnu\bin\self-contained\x86_64-w64-mingw32-gcc.exe'))
    }
    if (-not $ready) { $cargo = Get-Rust }
    Write-Host 'Compiling vina-tts on this computer. This takes a minute or two.'
    if (-not (Invoke-Build $cargo)) { throw 'compiling failed' }
    Join-Path $tmp 'new\bin\vina-tts.exe'
  }

  if ($Uninstall) {
    if (Test-Path $exe) { & $exe mcp remove }
    Edit-UserPath $false
    foreach ($f in $shortcut, $exe, "$exe.old") { if (Test-Path $f) { Remove-Item $f -Force } }
    if ((Test-Path $bin) -and -not (Get-ChildItem $bin)) { Remove-Item $bin }
    $models = if ($env:VINA_HOME) { $env:VINA_HOME } else { Join-Path $env:USERPROFILE '.vina-tts' }
    Write-Host "vina-tts is removed. The model and your voices are still in $models."
    return
  }

  # Set when this is run from a copy of the source, not through iex.
  $source = if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot 'crates\vina-tts'))) { $PSScriptRoot }
  $names = 'RUSTUP_HOME', 'CARGO_HOME', 'RUSTUP_INIT_SKIP_PATH_CHECK', 'RUSTUP_TOOLCHAIN', 'CARGO_PROFILE_RELEASE_LTO', 'CARGO_PROFILE_RELEASE_CODEGEN_UNITS', 'CARGO_TARGET_DIR'
  $before = @{}
  foreach ($n in $names) { $before[$n] = [Environment]::GetEnvironmentVariable($n) }
  # Short, because many programs stop at paths of 260 characters.
  $tmp = Join-Path ([IO.Path]::GetTempPath()) ('vina-' + [Guid]::NewGuid().ToString('N').Substring(0, 6))
  $null = New-Item -ItemType Directory $tmp
  try {
    $new = Build-Program
    $null = New-Item -ItemType Directory -Force $bin
    # A program that is running cannot be replaced, but it can be renamed.
    if (Test-Path "$exe.old") { Remove-Item "$exe.old" -Force -ErrorAction SilentlyContinue }
    if (Test-Path $exe) { Move-Item $exe "$exe.old" -Force }
    Copy-Item $new $exe
    Remove-Item "$exe.old" -Force -ErrorAction SilentlyContinue
  } finally {
    # This window stays open: its settings go back to what they were.
    foreach ($n in $names) { [Environment]::SetEnvironmentVariable($n, $before[$n]) }
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
  }

  Write-Host "Installed $(& $exe --version) in $bin"
  Edit-UserPath $true
  if (($env:Path -split ';') -notcontains $bin) { $env:Path += ";$bin" }
  $link = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
  $link.TargetPath = $exe
  $link.Arguments = 'serve --open'
  $link.WorkingDirectory = $env:USERPROFILE
  $link.Description = 'Vietnamese text to speech'
  $link.Save()
  Write-Host ''
  Write-Host '  vina-tts serve --open    the web page, also in the Start menu'
  Write-Host '  vina-tts speak Hello -l en -o hello.wav    30 more languages (85 MB on first use)'
  Write-Host '  vina-tts mcp add         let Claude, Cursor and other assistants use it'
  Write-Host ''
  if ($NoModel) { return }
  & $exe pull
  if ($LASTEXITCODE -ne 0) { throw 'the model could not be downloaded; run: vina-tts pull' }
  if ($NoStart) { return }
  Write-Host 'The page opens in your browser. Close this window or press Ctrl+C to stop vina-tts.'
  & $exe serve --open
}
