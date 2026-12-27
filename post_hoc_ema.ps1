param(
    [Parameter(Mandatory = $true)]
    [string]$Folder,
    [double[]]$SigmaRel = @(0.2, 0.1)
)

$ErrorActionPreference = "Stop"
# Find the TrainFlow root by walking up from this script and from the
# target folder, so the helper also works when copied elsewhere.
function Find-TrainFlowRoot([string]$start) {
    $dir = $start
    while ($dir) {
        if ((Test-Path (Join-Path $dir "python_embeded\python.exe")) -and
            (Test-Path (Join-Path $dir "training\sd-scripts\networks\lora_post_hoc_ema.py"))) {
            return $dir
        }
        $parent = Split-Path -Parent $dir
        if ($parent -eq $dir) { break }
        $dir = $parent
    }
    return $null
}
$root = Find-TrainFlowRoot (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $root -and (Test-Path $Folder)) {
    $root = Find-TrainFlowRoot (Resolve-Path $Folder).Path
}
if (-not $root) {
    throw "TrainFlow root not found (looked upward from the script and from $Folder). Place post_hoc_ema.bat/.ps1 in the TrainFlow root (next to app.py)."
}
$python = Join-Path $root "python_embeded\python.exe"
$tool = Join-Path $root "training\sd-scripts\networks\lora_post_hoc_ema.py"
Write-Host "TrainFlow root: $root"

if (-not (Test-Path $python)) { throw "python_embeded\python.exe not found: $python" }
if (-not (Test-Path $tool)) { throw "lora_post_hoc_ema.py not found: $tool (sd-scripts v0.13.1 required)" }
if (-not (Test-Path $Folder)) { throw "Folder not found: $Folder" }

# Collect checkpoints, excluding previous EMA outputs.
$files = Get-ChildItem -Path $Folder -Filter *.safetensors -File |
    Where-Object { $_.BaseName -notmatch "_ema(_s\d+)?$" }
if ($files.Count -lt 2) { throw "Need at least 2 checkpoint .safetensors files in: $Folder" }

# Group by project name (strip trailing -<step> suffix); pick the group
# whose newest file is the most recent, so mixed folders still work.
$groups = $files | Group-Object { $_.BaseName -replace "-(step)?\d+$", "" }
$group = $groups | Sort-Object { ($_.Group | Measure-Object LastWriteTime -Maximum).Maximum } -Descending |
    Select-Object -First 1
$project = $group.Name
$ckpts = @($group.Group | Sort-Object LastWriteTime)
$stepCkpts = @($ckpts | Where-Object { $_.BaseName -match "-step\d+$" })
if ($stepCkpts.Count -ge 2) { $ckpts = $stepCkpts }
if ($ckpts.Count -lt 2) { throw "Project '$project' has fewer than 2 checkpoints." }

Write-Host "Project: $project"
Write-Host "Checkpoints ($($ckpts.Count), oldest to newest):"
$ckpts | ForEach-Object { Write-Host "  $($_.Name)  $($_.LastWriteTime)" }

foreach ($sigma in $SigmaRel) {
    $tag = "s{0:000}" -f [int][Math]::Round($sigma * 100)
    $out = Join-Path $Folder "${project}_ema_${tag}.safetensors"
    Write-Host ""
    Write-Host "=== sigma_rel=$sigma -> $out ==="
    $args = @($tool) + @($ckpts | ForEach-Object { $_.FullName }) +
        @("--output_file", $out, "--sigma_rel", $sigma.ToString([Globalization.CultureInfo]::InvariantCulture), "--no_sort")
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "lora_post_hoc_ema.py failed (exit $LASTEXITCODE) for sigma_rel=$sigma" }
}

Write-Host ""
Write-Host "Done. Compare the *_ema_*.safetensors files against the final checkpoint with the same prompt/seed."
