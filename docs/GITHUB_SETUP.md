# GitHub setup checklist

Steps that only the repository owner can do in the GitHub web interface or from a local clone.
Nothing here has been done automatically.

Current state, as reported by the owner:

- The repository is private on a free plan. Branch protection and rulesets are not enforced, so
  `main` is not protected. Private vulnerability reporting is unavailable until the repository is
  public. Both settings need a public repository or a paid plan.
- The About description and 10 topics are set. Dependabot alerts, security updates and the
  dependency graph are enabled, and branches are deleted automatically after merge.
- CI was reported green on commit 98d39fd. Keep checking the Actions tab after each push.
- `v0.1.0` is tagged (commit 54c6d4e) and the GitHub Release was created manually in the web
  interface on 2026-12-25. That tag predates the release workflow, so the workflow did not run for
  it and no image was pushed for v0.1.0.

## 1. Push

```bash
git remote -v          # should show https://github.com/adham-harp/docs-rag-assistant
git push -u origin main
```

Then open the **Actions** tab and wait for the `CI` workflow. Its jobs are `test` (Python 3.10 and
3.12), `docker` and `eval-smoke`.

## 2. Repository settings with the setup scripts

> Not verified until first run: This script has not been run yet.

Instead of the manual list in step 3, log in with `gh auth login` and run one of these from the
repository root. Run with the dry-run flag first; it only prints the commands.

```bash
bash scripts/github_setup.sh --dry-run
bash scripts/github_setup.sh
```

```powershell
.\scripts\github_setup.ps1 -DryRun
.\scripts\github_setup.ps1
```

They set the description and topics, enable issues, disable the wiki, enable vulnerability alerts
and Dependabot security updates, and turn on delete-branch-on-merge. The scripts first read the
repository visibility. Only when it is `PUBLIC` do they also enable private vulnerability reporting
and protect `main`: required checks `test (3.10)`, `test (3.12)`, `docker` and `eval-smoke`, a pull
request required with zero approvals (solo maintainer), admins can bypass, no force pushes, no
deletions. While the repository is private both are skipped with a message, so `main` stays
unprotected. The other steps warn and continue on failure, print a summary, and the script exits
non-zero if any step failed. The status checks can only be selected after the CI workflow has run
once. If a job in `.github/workflows/ci.yml` is renamed, update the scripts.

## 3. Manual alternative

- About box: description `Question answering over your own documents, with sources and a measured retrieval evaluation.`; website blank; topics `rag`, `retrieval-augmented-generation`, `fastapi`, `python`, `bm25`, `vector-search`, `question-answering`, `nlp`, `docker`, `evaluation`.
- Settings > Code security: Dependabot alerts and security updates. `.github/dependabot.yml` already configures weekly version updates. Private vulnerability reporting (needed for the link in `SECURITY.md`) needs a public repository; until then that link does not work.
- Settings > Branches (needs a public repository or a paid plan): rule for `main` requiring the four status checks above and a pull request with 0 approvals, admins can bypass, no force pushes, no deletions. Until then `main` is not protected.

## 4. Future releases (v0.1.1 and later)

> Not verified until first run: `.github/workflows/release.yml` has not run yet. It applies to
> tags from v0.1.1 on; v0.1.0 was released manually.

Do this only after CI is green on `main`. Add a section `## [0.1.1] - YYYY-MM-DD` to
`CHANGELOG.md` first (the release notes are taken from the section whose heading starts with
`## [0.1.1]`, so keep that form), commit and push it. Then check that the tag does not exist yet:

```bash
git ls-remote --tags origin
git tag -a v0.1.1 -m "v0.1.1"
git push origin v0.1.1
```

Pushing the tag runs the release workflow: it checks that the tagged commit is on `main`, runs
`ruff check`, `ruff format --check` and pytest on Python 3.12, builds and pushes the Docker image
`ghcr.io/adham-harp/docs-rag-assistant` with the semver tag (for example `0.1.1`), and then creates
a GitHub Release with the changelog notes. A tag containing `-` (for example `v0.2.0-rc.1`) is
marked as a pre-release. Check the **Actions** tab. No other binaries are built. The package is
private by default; to make it public, open the package under your profile > Packages > Package
settings > Change visibility (only if you want it public). Pulling a private image needs
`docker login ghcr.io` with a token that has the `read:packages` scope.

## 5. GitHub Codespaces

> Not verified until first run: `.devcontainer/devcontainer.json` has not been opened in a
> Codespace yet.

The repository page > Code > Codespaces > Create codespace on main, or use the badge in the
README. The badge works only for people with access to the repository. The setup installs
`requirements-dev.txt` and forwards port 8000. The service has no authentication. Codespaces
forwards ports as private by default; do not change it.

## 6. Optional

- Pin the repository on your profile (profile page > Customize your pins).
- Upload a social preview image in Settings > General > Social preview. Only use an image you made;
  the repository does not ship one.
