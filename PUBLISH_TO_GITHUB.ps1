param(
    [string]$RepoName = "sps-enose-command-studio",
    [switch]$PrivateRepo
)

$ErrorActionPreference = "Continue"
$ProjRoot = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location -LiteralPath $ProjRoot

$env:PATH = "$env:LOCALAPPDATA\Programs\MinGit\cmd;$env:LOCALAPPDATA\Programs\gh\bin;C:\Program Files\Git\cmd;C:\Program Files\GitHub CLI;" + $env:PATH

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git belum terpasang. Jalankan: winget install --id Git.Git -e"
}
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI (gh) belum terpasang. Jalankan: winget install --id GitHub.cli -e"
}

Write-Host "[1/4] Memeriksa autentikasi GitHub CLI..." -ForegroundColor Cyan
gh auth status 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[AUTH] Login ke akun GitHub Anda melalui browser..." -ForegroundColor Yellow
    gh auth login --hostname github.com --git-protocol https --web
    if ($LASTEXITCODE -ne 0) { throw "Autentikasi GitHub dibatalkan/gagal." }
}

$ghUser = (gh api user --jq .login).Trim()
Write-Host "[OK] Login GitHub sebagai: $ghUser" -ForegroundColor Green

$visFlag = if ($PrivateRepo) { "--private" } else { "--public" }
$repoFull = "$ghUser/$RepoName"

Write-Host "[2/4] Membuat / menautkan repositori GitHub ($repoFull)..." -ForegroundColor Cyan
gh repo view $repoFull *> $null
if ($LASTEXITCODE -ne 0) {
    gh repo create $RepoName $visFlag --source=. --remote=origin --push --description "SPS E-Nose Command Studio v3.0: Python DSP, Chemometrics PCA/Silhouette, ESP32-S3 Rust, Gnuplot, Windows EXE & GitHub Pages"
    if ($LASTEXITCODE -ne 0) { throw "Gagal membuat/push repositori GitHub." }
} else {
    $hasOrigin = git remote get-url origin 2>$null
    if (-not $hasOrigin) { git remote add origin "https://github.com/$repoFull.git" }
    git push -u origin main
    if ($LASTEXITCODE -ne 0) { throw "Gagal push ke origin main." }
}

Write-Host "[3/4] Mengaktifkan GitHub Pages (branch: main, folder: /docs)..." -ForegroundColor Cyan
$pagesCheck = gh api "repos/$repoFull/pages" 2>$null
if ($LASTEXITCODE -ne 0) {
    gh api -X POST "repos/$repoFull/pages" -f "source[branch]=main" -f "source[path]=/docs"
    if ($LASTEXITCODE -ne 0) { Write-Warning "Gagal mengaktifkan Pages otomatis; cek Settings -> Pages di GitHub." }
}
$pagesUrl = "https://$ghUser.github.io/$RepoName/"

Write-Host "[4/4] Memperbarui tautan live di README.md & push..." -ForegroundColor Cyan
$readmePath = Join-Path $ProjRoot "README.md"
$txt = Get-Content -LiteralPath $readmePath -Raw -Encoding UTF8
$txtNew = $txt -replace "https://[A-Za-z0-9\-]+\.github\.io/sps-enose-command-studio/", $pagesUrl
if ($txtNew -ne $txt) {
    Set-Content -LiteralPath $readmePath -Value $txtNew -Encoding UTF8
    git add README.md
    git commit -m "docs: set verified live GitHub Pages URL"
    git push origin main
}

Write-Host "================================================================" -ForegroundColor Green
Write-Host " PUBLIKASI BERHASIL!" -ForegroundColor Yellow
Write-Host "  - URL Repositori GitHub : https://github.com/$repoFull"
Write-Host "  - URL Live Dashboard    : $pagesUrl"
Write-Host "================================================================" -ForegroundColor Green
