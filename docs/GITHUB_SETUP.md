# GitHub setup checklist

Steps that only the repository owner can do in the GitHub web interface or from a local clone.
Nothing here has been done automatically.

> The CI workflow and the Docker image are **not verified** until the first run of the workflow on
> GitHub is green. Check the Actions tab after the first push, and fix failures before tagging a
> release.

## 1. Push

```bash
git remote -v          # should show https://github.com/adham-harp/docs-rag-assistant
git push -u origin main
```

Then open the **Actions** tab and wait for the `CI` workflow. Its jobs are `test` (Python 3.10 and
3.12), `docker` and `eval-smoke`.

## 2. About box (repository home page, gear icon)

- Description: `Question answering over your own documents, with sources and a measured retrieval evaluation.`
- Website: leave blank.
- Topics: `rag`, `retrieval-augmented-generation`, `fastapi`, `python`, `bm25`, `vector-search`,
  `question-answering`, `nlp`, `docker`, `evaluation`.

## 3. Security settings (Settings > Code security)

- Enable **Private vulnerability reporting** (needed for the link in `SECURITY.md` and the issue
  template chooser).
- Enable **Dependabot alerts**. Optionally enable **Dependabot security updates**.
- `.github/dependabot.yml` already configures weekly version updates for pip, GitHub Actions and
  Docker.

## 4. Branch protection for `main` (Settings > Branches > Add rule)

The status checks only appear in the list after the workflow has run at least once.

- Branch name pattern: `main`
- Require a pull request before merging.
- Require status checks to pass before merging, and select:
  - `test (3.10)`
  - `test (3.12)`
  - `docker`
  - `eval-smoke`
- Require branches to be up to date before merging (optional).
- Do not allow force pushes or deletions.

These names come from the job names in `.github/workflows/ci.yml`. If you rename a job, update the
rule.

## 5. Release v0.1.0

Do this only after CI is green on `main`. Update `CHANGELOG.md` first: change the heading
`[0.1.0] - 2026-12-23 (unreleased)` to the real release date and remove the note about unverified
CI if it no longer applies. Then:

```bash
git add CHANGELOG.md
git commit -m "docs: prepare 0.1.0 release"
git push
git tag -a v0.1.0 -m "v0.1.0"
git push origin v0.1.0
```

On GitHub: **Releases > Draft a new release**, choose tag `v0.1.0`, use the 0.1.0 section of the
changelog as the notes, and publish. Do not attach binaries; none are built.

## 6. Optional

- Pin the repository on your profile (profile page > Customize your pins).
- Upload a social preview image in Settings > General > Social preview. Only use an image you made;
  the repository does not ship one.
