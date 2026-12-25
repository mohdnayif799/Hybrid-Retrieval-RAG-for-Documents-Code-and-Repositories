# Final prompt round: V6 and V5 on dev, the pick, then the second holdout once
# if there is a pick (docs/DECISIONS.md, "Final prompt round (V6)").
# Run from the repository folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_final_v6.ps1
# It updates the branch, prints the cost before any call (cap $3.00 for all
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
if (-not $venv) { Write-Host "No venv or .venv folder here, so nothing was run. Use the folder the earlier runs used."; exit 1 }
$py = "$venv\Scripts\python.exe"
& $py -m benchmark.v3.generation.final_v6 --final-look
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host "`nThe run stopped (exit $code). Nothing was committed. Run this same command again to resume; finished calls cost nothing."
    exit $code
}
$results = "benchmark/v3/generation/results"
git add "$results/dev_v6.json" "$results/gate_v6.json"
if (Test-Path "$results/holdout2_v6.json") { git add "$results/holdout2_v6.json" }
git commit -m "Final prompt round: V6 results"
git push origin $branch
if ($LASTEXITCODE -ne 0) { Write-Host "`nThe results are committed on this computer but the push failed. Run: git push origin $branch"; exit 1 }
git fetch origin
Write-Host "`norigin is at:"
git log --oneline -1 "origin/$branch"
