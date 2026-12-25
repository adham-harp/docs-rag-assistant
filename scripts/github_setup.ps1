# Configure the GitHub repository settings for docs-rag-assistant.
#
# NOTE: This script has not been run yet.
# It changes settings on GitHub, so read it first. Use -DryRun to print the commands only.
# Requires the GitHub CLI (gh), already logged in with `gh auth login` as a repository admin.
#
# Usage: .\scripts\github_setup.ps1 [-DryRun]
# (Also accepts --dry-run, for parity with github_setup.sh.)
param(
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
foreach ($a in $args) {
    if ($a -eq '--dry-run') { $DryRun = $true }
    else { Write-Error "Unknown argument: $a. Usage: .\scripts\github_setup.ps1 [-DryRun | --dry-run]"; exit 2 }
}
$Failed = New-Object System.Collections.Generic.List[string]

$Repo = 'adham-harp/docs-rag-assistant'

# Optional step: warn and continue on failure, remember it for the summary.
function Try-Gh {
    param([string[]]$GhArgs)
    Write-Host ("+ gh " + ($GhArgs -join ' '))
    if (-not $DryRun) {
        & gh @GhArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Warning ("failed: gh " + ($GhArgs -join ' '))
            $Failed.Add('gh ' + ($GhArgs -join ' '))
        }
    }
}

# Required step: stops the script on failure.
function Invoke-Gh {
    param([string[]]$GhArgs)
    Write-Host ("+ gh " + ($GhArgs -join ' '))
    if (-not $DryRun) {
        & gh @GhArgs
        if ($LASTEXITCODE -ne 0) { throw "gh failed with exit code $LASTEXITCODE" }
    }
}

$BranchProtection = @'
{
  "required_status_checks": {
    "strict": false,
    "contexts": ["test (3.10)", "test (3.12)", "docker", "eval-smoke"]
  },
  "enforce_admins": false,
  "required_pull_request_reviews": {"required_approving_review_count": 0},
  "restrictions": null,
  "allow_force_pushes": false,
  "allow_deletions": false
}
'@

Write-Host "Repository: $Repo (dry run: $DryRun)"

$Visibility = (& gh repo view $Repo --json visibility --jq .visibility)
if ($LASTEXITCODE -ne 0) {
    if ($DryRun) { $Visibility = 'UNKNOWN' } else { throw 'could not read the repository visibility' }
}
Write-Host "Visibility: $Visibility"

Write-Host '== Description, features and merge settings'
Invoke-Gh @('repo', 'edit', $Repo,
    '--description', 'Question answering over your own documents, with sources and a measured retrieval evaluation.',
    '--enable-issues', '--enable-wiki=false', '--delete-branch-on-merge')

Write-Host '== Topics'
foreach ($topic in 'rag', 'retrieval-augmented-generation', 'fastapi', 'python', 'bm25',
    'vector-search', 'question-answering', 'nlp', 'docker', 'evaluation') {
    Try-Gh @('repo', 'edit', $Repo, '--add-topic', $topic)
}

Write-Host '== Security: vulnerability alerts, private vulnerability reporting, Dependabot security updates'
Try-Gh @('api', '-X', 'PUT', "repos/$Repo/vulnerability-alerts")
if ($Visibility -eq 'PUBLIC') {
    Try-Gh @('api', '-X', 'PUT', "repos/$Repo/private-vulnerability-reporting")
} else {
    Write-Host "SKIPPED: private vulnerability reporting needs a public repository (visibility: $Visibility)."
}
Try-Gh @('api', '-X', 'PUT', "repos/$Repo/automated-security-fixes")

Write-Host '== Branch protection on main (status checks must have run once to be selectable)'
if ($Visibility -ne 'PUBLIC') {
    Write-Host 'SKIPPED: branch protection needs a public repository or a paid plan; main is not protected.'
} else {
    Write-Host "+ gh api -X PUT repos/$Repo/branches/main/protection --input -"
    if ($DryRun) {
        Write-Host $BranchProtection
    } else {
        $BranchProtection | & gh api -X PUT "repos/$Repo/branches/main/protection" --input -
        if ($LASTEXITCODE -ne 0) {
            Write-Warning 'failed: branch protection'
            $Failed.Add('branch protection')
        }
    }
}

if ($Failed.Count -gt 0) {
    Write-Host "Summary: $($Failed.Count) optional step(s) failed:"
    $Failed | ForEach-Object { Write-Host "  - $_" }
    exit 1
}
Write-Host 'Summary: all steps finished without errors.'
Write-Host 'Done.'
