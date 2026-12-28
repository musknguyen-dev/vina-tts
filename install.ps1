<#
Installs vina-tts for this user on Windows. No administrator needed.

  irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1 | iex

With options:
  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1))) -NoModel

  -NoModel         do not download the speech model (about 410 MB) now
  -FromSource      compile it here instead of taking the finished program
  -Archive FILE    install a release archive that is already on this computer
  -Uninstall       remove the program; your voices and the model are kept
#>
param([switch]$NoModel, [switch]$FromSource, [string]$Archive, [switch]$Uninstall)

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

  # The program of an archive, if it runs here.
  function Expand-Program([string]$zip) {
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $tmp 'out')
    $found = Get-ChildItem (Join-Path $tmp 'out') -Recurse -Filter vina-tts.exe | Select-Object -First 1
    if (-not $found) { return $null }
    try { $null = & $found.FullName --version } catch { return $null }
    if ($LASTEXITCODE -ne 0) { return $null }
    $found.FullName
  }

  function Get-Release {
    if (-not [Environment]::Is64BitOperatingSystem) { Write-Host 'There is no finished program for 32-bit Windows.'; return $null }
    $base = "https://github.com/$repo/releases/latest/download"
    $sums = Join-Path $tmp 'sums.txt'
    try { Invoke-WebRequest "$base/SHA256SUMS.txt" -OutFile $sums -UseBasicParsing }
    catch { Write-Host 'There is no finished release yet.'; return $null }
    # Windows on ARM runs this one too.
    $line = Get-Content $sums | Where-Object { $_ -match '-x86_64-pc-windows-msvc\.zip$' } | Select-Object -First 1
    if (-not $line) { Write-Host 'The release has no program for Windows.'; return $null }
    $sum, $name = $line -split '\s+\*?', 2
    Write-Host "Downloading $name"
    $zip = Join-Path $tmp 'archive.zip'
    Invoke-WebRequest "$base/$name" -OutFile $zip -UseBasicParsing
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sum) { throw 'the download is damaged: its SHA-256 is wrong' }
    Expand-Program $zip
  }

  function Build-Program {
    $cargo = (Get-Command cargo -ErrorAction SilentlyContinue).Source
    if (-not $cargo) { $cargo = Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe' }
    if (-not (Test-Path $cargo)) { throw 'compiling needs Rust. Install it from https://rustup.rs and run this again.' }
    Write-Host 'Compiling vina-tts. This takes a few minutes.'
    # Without the pipe its output would become the result of this function.
    & $cargo install --git "https://github.com/$repo" --locked --root (Join-Path $tmp 'cargo') vina-tts | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'compiling failed' }
    Join-Path $tmp 'cargo\bin\vina-tts.exe'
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

  $tmp = Join-Path ([IO.Path]::GetTempPath()) ('vina-tts-' + [Guid]::NewGuid())
  $null = New-Item -ItemType Directory $tmp
  try {
    $new = $null
    if ($Archive) {
      $new = Expand-Program $Archive
      if (-not $new) { throw "$Archive holds no vina-tts that runs here" }
    } elseif (-not $FromSource) { $new = Get-Release }
    if (-not $new) { $new = Build-Program }

    $null = New-Item -ItemType Directory -Force $bin
    # A program that is running cannot be replaced, but it can be renamed.
    if (Test-Path "$exe.old") { Remove-Item "$exe.old" -Force -ErrorAction SilentlyContinue }
    if (Test-Path $exe) { Move-Item $exe "$exe.old" -Force }
    Copy-Item $new $exe
    Remove-Item "$exe.old" -Force -ErrorAction SilentlyContinue
  } finally { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue }

  Write-Host "Installed $(& $exe --version) in $bin"
  Edit-UserPath $true
  if (($env:Path -split ';') -notcontains $bin) { $env:Path += ";$bin" }
  $link = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
  $link.TargetPath = $exe
  $link.Arguments = 'serve --open'
  $link.WorkingDirectory = $env:USERPROFILE
  $link.Description = 'Vietnamese text to speech'
  $link.Save()
  if (-not $NoModel) { & $exe pull; if ($LASTEXITCODE -ne 0) { throw 'the model could not be downloaded; run: vina-tts pull' } }
  Write-Host ''
  Write-Host '  vina-tts serve --open    the web page, also in the Start menu'
  Write-Host '  vina-tts mcp add         let Claude, Cursor and other assistants use it'
}
