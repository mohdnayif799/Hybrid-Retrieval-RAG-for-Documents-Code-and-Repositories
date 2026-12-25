# After v4: the system-instruction prompt on dev, its gate, then the new
# holdout once if dev passes (docs/DECISIONS.md, "After v4").
# Run from the repository folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_final_v5.ps1
# It updates the branch, prints the cost before any call (cap $2.50 for all
# evaluation so far), runs, and commits and pushes the results only when it
# finished. If it stops (network, quota), run it again: finished calls are
# cached, so it resumes where it stopped.
$branch = "claude/clever-bardeen-mwqega"
Set-Location (Split-Path -Parent $PSScriptRoot)
git fetch origin
git checkout $branch
git pull origin $branch
if ($LASTEXITCODE -ne 0) { Write-Host "git pull failed; nothing was run."; exit 1 }
$venv = if (Test-Path ".\venv\Scripts\python.exe") { ".\venv" } elseif (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv" } else { $null }
if (-not $venv) { python -m venv .venv; $venv = ".\.venv" }
$py = "$venv\Scripts\python.exe"
& $py -m pip install -q -r requirements.txt
& $py -m benchmark.v3.generation.final_v5 --final-look
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host "`nThe run stopped (exit $code). Nothing was committed. Run this same command again to resume; finished calls cost nothing."
    exit $code
}
$results = "benchmark/v3/generation/results"
git add "$results/dev_system.json" "$results/gate_v5.json"
if (Test-Path "$results/holdout2_v5.json") { git add "$results/holdout2_v5.json" }
git commit -m "After v4: system-instruction prompt results"
git push origin $branch
if ($LASTEXITCODE -ne 0) { Write-Host "`nThe results are committed on this computer but the push failed. Run: git push origin $branch"; exit 1 }
git fetch origin
Write-Host "`norigin is at:"
git log --oneline -1 "origin/$branch"
