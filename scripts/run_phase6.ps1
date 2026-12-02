# v4 Phase 6: the holdout's final look, generation side (docs/DECISIONS.md).
# Run from the repository folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase6.ps1
# It updates the branch, runs both arms on the 54 holdout questions (cap $0.32,
# estimate printed first), and only if the run finished, commits and pushes
# the results file. If it stops (cap, network), run it again: finished calls
# are cached, so it resumes for free.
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
& $py -m benchmark.v3.generation.phase6 --final-look --max-usd 0.32
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host "`nPhase 6 run stopped (exit $code). Nothing was committed. Run this same command again to resume; cached calls cost nothing."
    exit $code
}
git add benchmark/v3/generation/results/holdout_phase6.json
git commit -m "Phase 6: holdout generation results (final look)"
git push origin $branch
git fetch origin
Write-Host "`norigin is at:"
git log --oneline -1 "origin/$branch"
