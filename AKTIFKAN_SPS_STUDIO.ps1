param(
    [int]$Port = 8765,
    [switch]$NoAppWindow
)

$ErrorActionPreference = "Stop"
$ProjRoot = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ExePath  = Join-Path $ProjRoot "SPS_ENose_Studio.exe"
$CsPath   = Join-Path $ProjRoot "desktop\SPS_ENose_Studio.cs"
$CscPath  = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  SPS E-NOSE COMMAND STUDIO v3.0 — POWERSHELL ACTIVATOR (.EXE)  " -ForegroundColor Yellow
Write-Host "================================================================" -ForegroundColor Cyan

if (-not (Test-Path -LiteralPath $ExePath)) {
    Write-Host "[BUILD] Mengompilasi SPS_ENose_Studio.exe (64-bit Native WinForms)..." -ForegroundColor Cyan
    & $CscPath /nologo /target:winexe /optimize+ "/out:$ExePath" /r:System.dll /r:System.Drawing.dll /r:System.Windows.Forms.dll "$CsPath"
    if ($LASTEXITCODE -ne 0) {
        throw "Gagal mengompilasi SPS_ENose_Studio.exe"
    }
}

$existing = Get-Process -Name "SPS_ENose_Studio" -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "[INFO] Menghentikan instance SPS_ENose_Studio.exe sebelumnya..." -ForegroundColor DarkYellow
    $existing | Stop-Process -Force
    Start-Sleep -Milliseconds 500
}

$argStr = "--port $Port"
if ($NoAppWindow) { $argStr += " --no-app-window" }

Write-Host "[LAUNCH] Mengaktifkan SPS_ENose_Studio.exe melalui .NET Process..." -ForegroundColor Green
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $ExePath
$psi.Arguments = $argStr
$psi.WorkingDirectory = $ProjRoot
$psi.UseShellExecute = $true
$proc = [System.Diagnostics.Process]::Start($psi)
Start-Sleep -Seconds 2

if (-not $proc.HasExited) {
    Write-Host "[ACTIVE] SPS_ENose_Studio.exe berjalan aktif!" -ForegroundColor Green
    Write-Host ("  - Nama Aplikasi : SPS_ENose_Studio.exe")
    Write-Host ("  - Windows PID   : " + $proc.Id)
    Write-Host ("  - Alamat Studio : http://127.0.0.1:" + $Port)
} else {
    Write-Host ("[WARN] SPS_ENose_Studio.exe keluar dengan kode: " + $proc.ExitCode) -ForegroundColor Yellow
}
