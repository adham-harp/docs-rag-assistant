#!/usr/bin/env bash
# Configure the GitHub repository settings for docs-rag-assistant.
#
# NOTE: This script has not been run yet.
# It changes settings on GitHub, so read it first. Use --dry-run to print the commands only.
# Requires the GitHub CLI (gh), already logged in with `gh auth login` as a repository admin.
#
# Usage: bash scripts/github_setup.sh [--dry-run]
set -euo pipefail

REPO="adham-harp/docs-rag-assistant"
DRY_RUN=0
case "${1:-}" in
  "") ;;
  --dry-run) DRY_RUN=1 ;;
  *) echo "Usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

FAILED=()

# Required step: stops the script on failure (set -e).
run() {
  echo "+ $*"
  if [ "$DRY_RUN" -eq 0 ]; then
    "$@"
  fi
}

# Optional step: warn and continue on failure, remember it for the summary.
try() {
  echo "+ $*"
  if [ "$DRY_RUN" -eq 0 ]; then
    if ! "$@"; then
      echo "WARNING: failed: $*" >&2
      FAILED+=("$*")
    fi
  fi
}

BRANCH_PROTECTION='{
  "required_status_checks": {
    "strict": false,
    "contexts": ["test (3.10)", "test (3.12)", "docker", "eval-smoke"]
  },
  "enforce_admins": false,
  "required_pull_request_reviews": {"required_approving_review_count": 0},
  "restrictions": null,
  "allow_force_pushes": false,
  "allow_deletions": false
}'

echo "Repository: $REPO (dry run: $DRY_RUN)"

if [ "$DRY_RUN" -eq 0 ]; then
  VISIBILITY="$(gh repo view "$REPO" --json visibility --jq .visibility)"
else
  VISIBILITY="$(gh repo view "$REPO" --json visibility --jq .visibility 2>/dev/null || echo UNKNOWN)"
fi
echo "Visibility: $VISIBILITY"

echo "== Description, features and merge settings"
run gh repo edit "$REPO" \
  --description "Question answering over your own documents, with sources and a measured retrieval evaluation." \
  --enable-issues \
  --enable-wiki=false \
  --delete-branch-on-merge

echo "== Topics"
for topic in rag retrieval-augmented-generation fastapi python bm25 vector-search \
  question-answering nlp docker evaluation; do
  try gh repo edit "$REPO" --add-topic "$topic"
done

echo "== Security: vulnerability alerts, private vulnerability reporting, Dependabot security updates"
try gh api -X PUT "repos/$REPO/vulnerability-alerts"
if [ "$VISIBILITY" = "PUBLIC" ]; then
  try gh api -X PUT "repos/$REPO/private-vulnerability-reporting"
else
  echo "SKIPPED: private vulnerability reporting needs a public repository (visibility: $VISIBILITY)."
fi
try gh api -X PUT "repos/$REPO/automated-security-fixes"

echo "== Branch protection on main (status checks must have run once to be selectable)"
if [ "$VISIBILITY" != "PUBLIC" ]; then
  echo "SKIPPED: branch protection needs a public repository or a paid plan; main is not protected."
else
  echo "+ gh api -X PUT repos/$REPO/branches/main/protection --input - <<< \$BRANCH_PROTECTION"
  if [ "$DRY_RUN" -eq 0 ]; then
    if ! printf '%s' "$BRANCH_PROTECTION" | gh api -X PUT "repos/$REPO/branches/main/protection" --input -; then
      echo "WARNING: failed: branch protection" >&2
      FAILED+=("branch protection")
    fi
  else
    echo "$BRANCH_PROTECTION"
  fi
fi

if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "Summary: ${#FAILED[@]} optional step(s) failed:" >&2
  printf '  - %s\n' "${FAILED[@]}" >&2
  exit 1
fi
echo "Summary: all steps finished without errors."
echo "Done."
