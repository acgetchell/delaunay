# Releasing delaunay

Run these commands from the repository root in one Bash or zsh session. Stop at the first failure.
On resuming, run only the first unfinished command. Use the recorded IDs to check uncertain results.
**Wait** means check the original operation while pending. On failure or an uncertain result, follow recovery before retrying.

## Contents

| [Prepare the release PR](#step-1-prepare-the-release-pr) | [Publish after merge](#step-2-publish-after-the-pr-is-merged) |
| --- | --- |
| [1.1 Start the release branch](#11-start-the-release-branch) | [2.1 Accept signed evidence](#21-accept-signed-evidence) |
| [1.2 Verify metadata and dependencies](#12-verify-metadata-and-dependencies) | [2.2 Tag the reviewed commit](#22-tag-the-reviewed-commit) |
| [1.3 Acquire and back up benchmarks](#13-acquire-and-back-up-benchmarks) | [2.3 Verify the original draft](#23-verify-the-original-draft) |
| [1.4 Review and commit the candidate](#14-review-and-commit-the-candidate) | [2.4 Stage and verify the assets](#24-stage-and-verify-the-assets) |
| [1.5 Run the push gates](#15-run-the-push-gates) | [2.5 Review and publish on GitHub](#25-review-and-publish-on-github) |
| [1.6 Open and merge the release PR](#16-open-and-merge-the-release-pr) | [2.6 Request publication to crates.io](#26-request-publication-to-cratesio) |
|  | [2.7 Approve and watch the upload](#27-approve-and-watch-the-upload) |
|  | [2.8 Check the published crate](#28-check-the-published-crate) |
|  | [2.9 Complete the release](#29-complete-the-release) |

[Resume a release](RECOVERING_RELEASES.md) · [Correct a candidate after measurement](RECOVERING_RELEASES.md#correct-a-candidate-after-acquisition)

## Step 1. Prepare the release PR

<a id="11-prepare-the-environment"></a><a id="prepare-the-environment"></a><a id="12-land-dependency-maintenance"></a>
<a id="13-create-the-release-branch"></a><a id="1-create-the-release-branch"></a><a id="validate-shared-tooling-adoption"></a>
<a id="release-command-alignment"></a>

### 1.1 Start the release branch

Run `just update` in a separate maintenance PR and review both Cargo graphs, the uv lock and pins.
**Wait for the maintenance PR to merge.** Start clean with the [pinned tools](dev/commands.md#justfile-usage).
Replace `vX.Y.Z` and `NNN` with the stable tag and open release tracker number.

```bash
TAG=vX.Y.Z
RELEASE_TRACKER=NNN
git --no-pager remote -v
gh auth status
gh issue view "$RELEASE_TRACKER" --repo acgetchell/delaunay --json title,state,milestone,url
```

Confirm `origin`, account and milestone. Complete the [upstream checks](dev/upstream_integration.md#release-workflow-validation) for tooling changes.

```bash
git switch main && git pull --ff-only origin main && just setup &&
  git switch -c "release/$TAG"
```

[Recovery for 1.1](RECOVERING_RELEASES.md#11-start-the-release-branch).

<a id="14-update-release-metadata"></a><a id="2-update-release-metadata"></a><a id="15-generate-the-changelog"></a>
<a id="3-generate-the-release-changelog"></a><a id="16-check-the-release-version-and-date"></a><a id="6-validate-the-release-branch"></a>
<a id="17-build-dependency-receipts"></a><a id="18-verify-dependency-provenance"></a>

### 1.2 Verify metadata and dependencies

```bash
just update-version "$TAG" && just changelog-release "$TAG" && just release-version-check &&
just release-dependency-builds && just release-dependencies
```

Check the predecessor, UTC citation date, concept DOI, notes and archives, examples, package metadata and both Cargo locks.
Verify the Python build receipts and locked Cargo graphs on the acquisition machine.

[Recovery for 1.2](RECOVERING_RELEASES.md#12-verify-metadata-and-dependencies).

<a id="19-prepare-the-benchmark-comparison"></a><a id="110-acquire-release-benchmarks"></a><a id="4-generate-release-performance-measurements"></a>
<a id="111-back-up-the-acquisition"></a>

### 1.3 Acquire and back up benchmarks

For a custom owner, export `RRT_RELEASE_ACQUISITION` as an absolute path before preparation. Check the selected revisions and
[workload](../benches/README.md#how-the-workflow-fits-together) before timing.

```bash
just performance-prepare
```

Confirm the package and previous stable tag. Start the 173-case comparison once.

```bash
just performance-release
```

**Wait for both scientific gates, the paired run and report promotion.** Expect five-minute heartbeats.
Check `docs/performance_current.md` and `docs/performance-runs/`. Set `BACKUP_ROOT` to an existing private directory
on independent storage outside the checkout and acquisition.

```bash
ACQUISITION="${RRT_RELEASE_ACQUISITION:-$PWD/../release-handoffs/acgetchell/delaunay/$TAG/acquisition}"
RELEASE_BACKUP=$(mktemp -d "${BACKUP_ROOT:?Set BACKUP_ROOT}/delaunay-$TAG.XXXXXX") &&
  cp -R "$ACQUISITION" "$RELEASE_BACKUP/acquisition" &&
  diff -qr "$ACQUISITION" "$RELEASE_BACKUP/acquisition" &&
  printf 'Acquisition: %s\nBackup: %s\n' "$ACQUISITION" "$RELEASE_BACKUP"
```

Record both paths. Keep using the original acquisition. [Recover an interrupted run](RECOVERING_RELEASES.md#110-acquire-release-benchmarks)
before considering another measurement.

[Recovery for 1.3](RECOVERING_RELEASES.md#13-acquire-and-back-up-benchmarks).

<a id="112-preview-the-readme-snapshot"></a><a id="113-publish-the-readme-snapshot"></a><a id="5-publish-the-readme-performance-snapshot"></a>
<a id="114-dry-run-the-cargo-package"></a><a id="115-inspect-the-candidate-files"></a><a id="7-review-stage-and-commit-the-release-artifacts"></a>
<a id="116-stage-the-release-artifacts"></a><a id="117-review-the-staged-diff"></a><a id="118-commit-the-reviewed-candidate"></a>

### 1.4 Review and commit the candidate

```bash
just performance-readme --preview
```

Match all four construction rows to the retained report before publishing the README and CSV.

```bash
just performance-readme && just publish-check &&
git --no-pager status --short --untracked-files=all &&
git --no-pager diff
```

Inspect new files too. Include metadata, locks, notes, README, CSV, report and retained runs. Stage only reviewed release paths.
Use `git add -- <paths>` instead of the first command below if unrelated files are present.

```bash
git add -A -- . &&
git --no-pager diff --cached --check && git --no-pager diff --cached --stat && git --no-pager diff --cached
```

After reviewing the staged diff and accounting for all files, commit and record the preparation SHA.

```bash
git commit -m "chore(release): release $TAG" &&
  PREPARATION_SHA=$(git --no-pager rev-parse HEAD) && printf '%s\n' "$PREPARATION_SHA"
```

[Recovery for 1.4](RECOVERING_RELEASES.md#14-review-and-commit-the-candidate).

<a id="119-verify-benchmark-evidence"></a><a id="120-run-the-security-checks"></a><a id="121-run-local-ci"></a>
<a id="122-review-the-outgoing-changes"></a><a id="handling-fixes-found-during-preparation"></a>
<a id="resuming-an-unpublished-release-after-another-pr"></a><a id="recovering-a-failed-run"></a>

### 1.5 Run the push gates

Confirm a clean candidate. Review the branch diff, index, working tree and non-ignored untracked files for unrelated work before sending to CodeRabbit.

```bash
just release-preflight && just security && just ci && just review origin/main
```

**Wait for all four to pass.** Retain the included review result and [large-file receipts](dev/commands.md#local-coderabbit-review).
For changes, [reconcile the acquisition](RECOVERING_RELEASES.md#correct-a-candidate-after-acquisition) and repeat the gates on the final commit.

[Recovery for 1.5](RECOVERING_RELEASES.md#15-run-the-push-gates).

<a id="123-push-the-release-branch"></a><a id="8-push-the-branch-and-open-the-pr"></a><a id="124-open-the-release-pr"></a>
<a id="125-merge-the-release-pr"></a>

### 1.6 Open and merge the release PR

```bash
git push -u origin "release/$TAG" &&
  gh pr create --repo acgetchell/delaunay --base main --head "release/$TAG" --title "chore(release): release $TAG"
```

Include the tracker, acquisition, preparation SHA and gate results. Set `RELEASE_PR` to the returned PR number.

```bash
gh pr checks "$RELEASE_PR" --repo acgetchell/delaunay --required --watch &&
  gh pr view "$RELEASE_PR" --repo acgetchell/delaunay --json headRefOid,reviewDecision,mergeStateStatus,url |
  jq -e --arg sha "${PREPARATION_SHA:?Set PREPARATION_SHA}" 'if .headRefOid == $sha then . else error("PR head changed") end'
```

**Wait for required checks and reviews** on the recorded preparation SHA. Merge through the PR and **wait for any merge queue**.

```bash
gh pr view "$RELEASE_PR" --repo acgetchell/delaunay --json state,mergeCommit,url
```

Require `MERGED`. Record the full `mergeCommit.oid` as `RELEASE_COMMIT`.

[Recovery for 1.6](RECOVERING_RELEASES.md#16-open-and-merge-the-release-pr).

## Step 2. Publish after the PR is merged

<a id="21-check-out-the-merge-commit"></a><a id="1-synchronize-main"></a><a id="22-accept-and-back-up-the-signed-evidence"></a>
<a id="22-wait-for-ci-on-the-merge-commit"></a><a id="2-verify-the-release-commit"></a><a id="4-verify-the-release-commit"></a>
<a id="23-accept-the-signed-evidence"></a><a id="24-back-up-the-accepted-evidence"></a><a id="reusable-ci-evidence"></a>

### 2.1 Accept signed evidence

Use the merge SHA from the PR. Require an exact match and a clean checkout through tagging.

```bash
git switch main && git pull --ff-only origin main &&
  test "$(git --no-pager rev-parse HEAD)" = "${RELEASE_COMMIT:?Set RELEASE_COMMIT}" &&
  changes=$(git --no-pager status --porcelain --untracked-files=all) && test -z "$changes"
```

**Wait for the original main push.** Repeat the listing until **CI**, **Clippy Security Analysis** and **Repository Rule SARIF** pass.

```bash
gh run list --repo acgetchell/delaunay --event push --branch main --commit "$RELEASE_COMMIT" \
  --json workflowName,databaseId,attempt,status,conclusion,url
```

Record the CI run and attempt covering portable checks, all three native builds, the package producer and signer.

```bash
just release-evidence && just release-status
```

Match the acquisition, commit, run, attempt, artifact and crate SHA-256 to the [signed evidence](dev/ci_validation.md#exact-commit-release-boundary).
Set `COMMIT_DIR` to the printed commit directory. Keep this function in the release shell.
It saves a fresh verified copy even if a command fails or its response is uncertain.
Stop on any error and preserve earlier copies.

```bash
with_evidence_backup() (
  src=${COMMIT_DIR:?Set COMMIT_DIR}
  test -f "$src/policy.json" && test -f "$src/acceptance.json" && test -f "$src/evidence/acceptance.json" || exit 1
  copy=$(mktemp -d "${RELEASE_BACKUP:?Restore RELEASE_BACKUP}/signed.XXXXXX") || exit 1
  result=0
  "$@" || result=$?
  cp -R "$src/." "$copy/" && diff -qr "$src" "$copy" || exit 1
  printf 'Verified backup %s\n' "$copy"
  exit "$result"
)
with_evidence_backup
```

[Recovery for 2.1](RECOVERING_RELEASES.md#21-accept-signed-evidence).

<a id="23-create-and-verify-the-annotated-tag"></a><a id="3-create-and-verify-the-annotated-tag"></a>
<a id="2-create-and-verify-the-annotated-tag"></a><a id="25-create-the-annotated-tag"></a><a id="24-push-the-annotated-tag"></a>
<a id="4-push-the-tag"></a><a id="3-push-the-tag"></a><a id="26-push-the-annotated-tag"></a>

### 2.2 Tag the reviewed commit

```bash
just tag "$TAG"
```

Read the annotation. Push only if `Verified annotated tag` names the accepted merge SHA.

```bash
git push origin "refs/tags/$TAG"
```

[Recovery for 2.2](RECOVERING_RELEASES.md#22-tag-the-reviewed-commit).

<a id="25-find-the-draft-run"></a><a id="26-check-the-original-attempt"></a><a id="27-retain-the-draft-identity"></a>
<a id="27-wait-for-draft-preparation"></a>

### 2.3 Verify the original draft

**Wait for the tag push** to appear in **Prepare GitHub release**. Repeat the lookup while pending. Stop on ambiguous matches.

```bash
gh run list --repo acgetchell/delaunay --workflow prepare-release.yml --event push --branch "$TAG" \
  --commit "$RELEASE_COMMIT" --json databaseId,attempt,status,conclusion,url
```

Set `WRITER_RUN_ID` to the original run ID. **Wait for both `verify` and `prepare` to succeed on attempt one.**

```bash
gh run view "$WRITER_RUN_ID" --repo acgetchell/delaunay --attempt 1 --json headSha,attempt,status,conclusion,jobs,url
```

Save both artifacts under the backup from acquisition. Require `handoff.json`, `draft-receipt.json` and `target.json`.
Match repository, tag and commit and record the numeric `RELEASE_ID` before staging.

```bash
gh run download "$WRITER_RUN_ID" --repo acgetchell/delaunay --dir "${RELEASE_BACKUP:?Restore RELEASE_BACKUP}/writer-$WRITER_RUN_ID" \
  --name "draft-handoff-$WRITER_RUN_ID-1" --name "draft-state-$WRITER_RUN_ID-1"
```

[Recovery for 2.3](RECOVERING_RELEASES.md#23-verify-the-original-draft).

<a id="28-stage-the-crate-and-benchmark-assets"></a><a id="6-attach-the-accepted-acquisition-and-review-the-draft"></a>
<a id="6-run-benchmarks-and-review-the-draft"></a><a id="29-stage-the-benchmark-assets"></a><a id="29-dispatch-benchmark-verification"></a>
<a id="210-dispatch-benchmark-attachment"></a><a id="210-wait-for-benchmark-verification"></a><a id="211-wait-for-benchmark-attachment"></a>

### 2.4 Stage and verify the assets

```bash
with_evidence_backup just release-stage
```

Check the draft URL, signed crate, benchmark archive, policy and acceptance against `transfer.json`.
Save `staging.json`, `draft/target.json` and the transfer. Confirm 30-day Actions retention is acceptable before dispatch.

```bash
with_evidence_backup just release-benchmarks "$TAG"
```

Back up `benchmark-dispatch.json` and its run receipt. Set `BENCHMARK_RUN_ID` from the returned URL.
**Wait for the original dispatch.** Only [documented recovery](RECOVERING_RELEASES.md#210-wait-for-benchmark-verification) permits a retry.

```bash
gh run watch "$BENCHMARK_RUN_ID" --repo acgetchell/delaunay --exit-status &&
gh run view "$BENCHMARK_RUN_ID" --repo acgetchell/delaunay --json attempt,headSha,conclusion,jobs,url
```

Require `verify` and `confirm-draft` to pass in the same authorized attempt. Retain both job IDs and the attempt.

[Recovery for 2.4](RECOVERING_RELEASES.md#24-stage-and-verify-the-assets).

<a id="211-inspect-the-staged-draft"></a><a id="5-inspect-the-prepared-draft-github-release"></a><a id="5-create-the-draft-github-release"></a>
<a id="28-inspect-the-prepared-draft"></a><a id="212-record-the-draft-review"></a><a id="212-review-the-draft-assets"></a>
<a id="213-publish-the-github-release"></a><a id="7-publish-the-reviewed-draft-and-approve-cargo-publication"></a>
<a id="214-verify-the-immutable-github-release"></a>

### 2.5 Review and publish on GitHub

```bash
just release-inspect "$TAG"
```

Open the draft. Compare ID, tag, commit, title and notes to the target and changelog. Match every uploaded asset's ID, name,
size and SHA-256 against the transfer, signed crate and acquisition. Keep exclusive control through publication.

```bash
with_evidence_backup just release-review "$TAG"
```

Check the review receipt against the inventory, verification jobs and any read recovery. Only then publish as the maintainer.

```bash
with_evidence_backup just release-publish "$TAG"
```

**Wait for the original published event.** Match the tag, numeric release ID and commit. Repeat only the listing while pending.

```bash
gh run list --repo acgetchell/delaunay --workflow verify-release.yml --event release --commit "$RELEASE_COMMIT" \
  --json databaseId,attempt,status,conclusion,displayTitle,url
```

Require successful verification and the `published-release-RUN_ID-1` receipt from attempt one.
If setup or retention failed, [authenticate the original event](RECOVERING_RELEASES.md#214-verify-the-immutable-github-release) before dispatch.

[Recovery for 2.5](RECOVERING_RELEASES.md#25-review-and-publish-on-github).

<a id="215-confirm-trusted-publishing"></a><a id="216-dispatch-publication-to-cratesio"></a>
<a id="configure-trusted-publishing-before-the-next-release"></a>

### 2.6 Request publication to crates.io

```bash
gh api repos/acgetchell/delaunay/immutable-releases &&
gh api repos/acgetchell/delaunay/environments/crates-io &&
gh api repos/acgetchell/delaunay/environments/crates-io/deployment-branch-policies
```

Require immutability, the designated reviewer and `v*` tags only. Confirm the live crates.io publisher for
`acgetchell/delaunay`, `publish-crates.yml` and `crates-io` against the [account setup](RECOVERING_RELEASES.md#trusted-publishing-setup).
Record settings, permissions and allowlist evidence before dispatch.

```bash
with_evidence_backup just release-upload "$TAG"
```

Retain `dispatch.json`, the transfer and original event proof. **Wait for the dispatched run** to appear at the returned URL.

```bash
gh run list --repo acgetchell/delaunay --workflow publish-crates.yml --event workflow_dispatch --branch "$TAG" \
  --commit "$RELEASE_COMMIT" --json databaseId,attempt,status,url
```

Set `REGISTRY_RUN_ID` and `ATTEMPT` from that deployment.
[Recover a lost response](RECOVERING_RELEASES.md#216-dispatch-publication-to-cratesio) before trying again.

[Recovery for 2.6](RECOVERING_RELEASES.md#26-request-publication-to-cratesio).

<a id="217-verify-the-deployment-request"></a><a id="218-approve-the-cratesio-deployment"></a><a id="219-wait-for-the-crate-upload"></a>

### 2.7 Approve and watch the upload

**Wait for `verify` on that dispatch**, repeating the read-only check below. Match the release, tag, commit and attempt.
The dry run must reproduce the archive and verify the dispatch proof before approval.

```bash
gh run view "$REGISTRY_RUN_ID" --repo acgetchell/delaunay --attempt "$ATTEMPT" --json displayTitle,headSha,attempt,status,jobs,url
```

When `verify` succeeds and `publish` awaits approval, open that run.

```bash
gh run view "$REGISTRY_RUN_ID" --repo acgetchell/delaunay --web
```

Choose **Review deployments → crates-io → Approve and deploy**. **Wait for the approved publisher** to reproduce and upload the crate.

```bash
gh run watch "$REGISTRY_RUN_ID" --repo acgetchell/delaunay --exit-status
```

Keep the post-upload checksum result even if Cargo times out. [Check visibility before retrying](RECOVERING_RELEASES.md#219-wait-for-the-crate-upload).

[Recovery for 2.7](RECOVERING_RELEASES.md#27-approve-and-watch-the-upload).

<a id="220-verify-registry-availability"></a><a id="8-verify-registry-availability-and-downstream-resolution"></a>
<a id="221-compare-the-crate-checksum"></a><a id="222-check-default-consumer-resolution"></a><a id="223-check-consumer-features"></a>
<a id="224-test-downstream-triangle-gluing"></a>

### 2.8 Check the published crate

**Wait for registry visibility.** Verify the immutable inventory and compare the crates.io checksum with `archive.sha256`
in the signed `validation.json`. Record both values. Stop on any mismatch.

```bash
just release-verify "$TAG" &&
curl --fail --silent --show-error "https://crates.io/api/v1/crates/delaunay/${TAG#v}" | jq -er '.version.checksum'
```

In one shell, use a fresh Cargo home. Check defaults first, then features, then the tagged triangle gluing test.
Keep the printed directory and test result for downstream releases.

```bash
CONSUMER="$(mktemp -d)" && printf '%s\n' "$CONSUMER"
consumer_cargo() {
  uv run --locked --no-sync --group dev research-repo-tools toolchain run --tool cargo -- \
    env CARGO_HOME="$CONSUMER/cargo-home" cargo "$@"
}
MANIFEST="${CONSUMER:?Missing consumer directory}/project/Cargo.toml"
(
  set -e
  consumer_cargo new --vcs none --name delaunay_release_check "$CONSUMER/project"
  consumer_cargo add --manifest-path "$MANIFEST" "delaunay@=${TAG#v}"
  consumer_cargo check --locked --manifest-path "$MANIFEST"
  consumer_cargo add --manifest-path "$MANIFEST" "delaunay@=${TAG#v}" \
    --features bench,bench-logging,cli,count-allocations,diagnostics,slow-tests
  consumer_cargo check --locked --manifest-path "$MANIFEST"
  consumer_cargo add --manifest-path "$MANIFEST" --dev ciborium@0.2.2 serde_json@1
  mkdir -p "$CONSUMER/project/tests"
  git --no-pager show "${TAG}:tests/triangle_gluing.rs" > "$CONSUMER/project/tests/triangle_gluing.rs"
  consumer_cargo test --locked --manifest-path "$MANIFEST" --test triangle_gluing
)
```

[Recovery for 2.8](RECOVERING_RELEASES.md#28-check-the-published-crate).

<a id="225-verify-the-zenodo-record"></a><a id="9-verify-the-zenodo-release-metadata"></a><a id="226-complete-the-release-tracker"></a>
<a id="227-remove-the-local-release-branch"></a><a id="10-remove-the-merged-release-branch"></a><a id="228-remove-the-remote-release-branch"></a>

### 2.9 Complete the release

**Wait for Zenodo** to list this version under the concept DOI. Open the resolved URL, select the version-specific record
and compare `$TAG` including its `v` and the citation date.

```bash
curl -fsSL -o /dev/null -w '%{url_effective}\n' https://doi.org/10.5281/zenodo.16931097 &&
grep '^date-released:' CITATION.cff &&
gh issue view "$RELEASE_TRACKER" --repo acgetchell/delaunay --web
```

Record the tag, merge SHA, run IDs and attempts, registry URL, checksums, consumer results and Zenodo record.
Close the tracker only when all criteria pass. Then remove the merged local branch.

```bash
git switch main && git branch -d "release/$TAG" &&
git --no-pager ls-remote origin "refs/heads/release/$TAG"
```

Delete the remote branch only if it still points to the reviewed PR head.

```bash
git push --force-with-lease="refs/heads/release/$TAG:${PREPARATION_SHA:?Set the reviewed PR head}" origin --delete "refs/heads/release/$TAG"
```

[Recovery for 2.9](RECOVERING_RELEASES.md#29-complete-the-release).
