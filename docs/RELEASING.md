# Releasing delaunay

Prepare each stable `vX.Y.Z` in a release PR and acquire its scientific benchmarks once. After merge, bind that acquisition to the
signed Cargo evidence for the merge commit. Publish the benchmark archive on GitHub and approve the `delaunay` upload to crates.io.

## Contents

| [Step 1. Prepare the release PR](#step-1-prepare-the-release-pr) | [Step 2. Publish after the PR is merged](#step-2-publish-after-the-pr-is-merged) |
| --- | --- |
| [1.1 Prepare the environment][s1.1] | [2.1 Check out the merge commit][s2.1] |
| [1.2 Land dependency maintenance][s1.2] | [2.2 Wait for CI on the merge commit][s2.2] |
| [1.3 Create the release branch][s1.3] | [2.3 Accept the signed evidence][s2.3] |
| [1.4 Update release metadata][s1.4] | [2.4 Back up the accepted evidence][s2.4] |
| [1.5 Generate the changelog][s1.5] | [2.5 Create the annotated tag][s2.5] |
| [1.6 Check the release version and date][s1.6] | [2.6 Push the annotated tag][s2.6] |
| [1.7 Build dependency receipts][s1.7] | [2.7 Wait for draft preparation][s2.7] |
| [1.8 Verify dependency provenance][s1.8] | [2.8 Stage the crate and benchmark assets][s2.8] |
| [1.9 Prepare the benchmark comparison][s1.9] | [2.9 Dispatch benchmark verification][s2.9] |
| [1.10 Acquire release benchmarks][s1.10] | [2.10 Wait for benchmark verification][s2.10] |
| [1.11 Back up the acquisition][s1.11] | [2.11 Inspect the staged draft][s2.11] |
| [1.12 Preview the README snapshot][s1.12] | [2.12 Record the draft review][s2.12] |
| [1.13 Publish the README snapshot][s1.13] | [2.13 Publish the GitHub release][s2.13] |
| [1.14 Dry-run the Cargo package][s1.14] | [2.14 Verify the immutable GitHub release][s2.14] |
| [1.15 Inspect the candidate files][s1.15] | [2.15 Confirm Trusted Publishing][s2.15] |
| [1.16 Stage the release artifacts][s1.16] | [2.16 Dispatch publication to crates.io][s2.16] |
| [1.17 Review the staged diff][s1.17] | [2.17 Verify the deployment request][s2.17] |
| [1.18 Commit the reviewed candidate][s1.18] | [2.18 Approve the crates.io deployment][s2.18] |
| [1.19 Verify benchmark evidence][s1.19] | [2.19 Wait for the crate upload][s2.19] |
| [1.20 Run the security checks][s1.20] | [2.20 Verify registry availability][s2.20] |
| [1.21 Run local CI][s1.21] | [2.21 Compare the crate checksum][s2.21] |
| [1.22 Review the outgoing changes][s1.22] | [2.22 Check default consumer resolution][s2.22] |
| [1.23 Push the release branch][s1.23] | [2.23 Check consumer features][s2.23] |
| [1.24 Open the release PR][s1.24] | [2.24 Test downstream triangle gluing][s2.24] |
| [1.25 Merge the release PR][s1.25] | [2.25 Verify the Zenodo record][s2.25] |
|   | [2.26 Complete the release tracker][s2.26] |
|   | [2.27 Remove the local release branch][s2.27] |
|   | [2.28 Remove the remote release branch][s2.28] |

[Recovery guide](RECOVERING_RELEASES.md) · [Reusable CI evidence](#reusable-ci-evidence) · [Release command alignment](#release-command-alignment) ·
[Tooling adoption](#validate-shared-tooling-adoption) · [Trusted Publishing](#configure-trusted-publishing-before-the-next-release)

## Step 1. Prepare the release PR

<a id="prepare-the-environment"></a>

### 1.1 Prepare the environment

From a clean Delaunay checkout, set the intended stable tag in Bash or zsh. Check that `origin` is `acgetchell/delaunay` and
that your GitHub session has access.
Use the [development setup](dev/commands.md#justfile-usage) before the first Just invocation.

```bash
TAG=vX.Y.Z
git --no-pager remote -v
gh auth status
just setup
```

[Recovery for step 1.1](RECOVERING_RELEASES.md#11-prepare-the-environment).

### 1.2 Land dependency maintenance

Run `just update` in a separate maintenance PR before release preparation. Review both Cargo resolution roots, the uv lock and tool pins.
After the changes land, start from a clean, current `main`.

```bash
git switch main
git pull --ff-only origin main
```

[Recovery for step 1.2](RECOVERING_RELEASES.md#12-land-dependency-maintenance).

<a id="1-create-the-release-branch"></a>

### 1.3 Create the release branch

```bash
git switch -c "release/$TAG"
```

[Recovery for step 1.3](RECOVERING_RELEASES.md#13-create-the-release-branch).

<a id="2-update-release-metadata"></a>

### 1.4 Update release metadata

```bash
just update-version "$TAG"
```

Review the root and fixture lockfiles, Cargo and Python package metadata, README and active dependency examples, and `CITATION.cff`.
Keep the concept DOI `10.5281/zenodo.16931097`. The recipe selects the predecessor from published stable GitHub releases and
defaults the release date to today in UTC.

[Recovery for step 1.4](RECOVERING_RELEASES.md#14-update-release-metadata).

<a id="3-generate-the-release-changelog"></a>

### 1.5 Generate the changelog

```bash
just changelog-release "$TAG"
```

Review `CHANGELOG.md` and any rotated `docs/archives/changelog/` files. The prospective tag uses the date in `CITATION.cff`.

[Recovery for step 1.5](RECOVERING_RELEASES.md#15-generate-the-changelog).

<a id="6-validate-the-release-branch"></a>

### 1.6 Check the release version and date

```bash
just release-version-check
```

Check that the single target heading, citation date and package version agree.

[Recovery for step 1.6](RECOVERING_RELEASES.md#16-check-the-release-version-and-date).

### 1.7 Build dependency receipts

```bash
just release-dependency-builds
```

This prepares the local Python source-build receipts and fetches both locked Cargo graphs.

[Recovery for step 1.7](RECOVERING_RELEASES.md#17-build-dependency-receipts).

### 1.8 Verify dependency provenance

```bash
just release-dependencies
```

Verify the prepared dependencies on the machine that will acquire the release benchmarks.

[Recovery for step 1.8](RECOVERING_RELEASES.md#18-verify-dependency-provenance).

### 1.9 Prepare the benchmark comparison

```bash
just performance-prepare
```

Check the current package, previous stable tag and scientific workload before timing. RRT retains the acquisition outside the checkout.
For a custom location, export `RRT_RELEASE_ACQUISITION` with an absolute path before preparation and restore it in each new release shell.

[Recovery for step 1.9](RECOVERING_RELEASES.md#19-prepare-the-benchmark-comparison).

<a id="4-generate-release-performance-measurements"></a>

### 1.10 Acquire release benchmarks

```bash
just performance-release
```

Allow time for the 173-case release-signal comparison. Schema 6 runs a sequential baseline/current trial. Both libraries must pass discovery and scientific
gates with the common harness. Progress defaults to a five-minute heartbeat. Check the promoted `docs/performance_current.md` and `docs/performance-runs/`.

[Recovery for step 1.10](RECOVERING_RELEASES.md#110-acquire-release-benchmarks).

### 1.11 Back up the acquisition

Save the entire external acquisition directory, including `preparation.json`, `run.json`, `evidence.json`,
`policy.json`, `publication.json` and both digest files.
Record its absolute path. The default is `../release-handoffs/acgetchell/delaunay/$TAG/acquisition/`.

[Recovery for step 1.11](RECOVERING_RELEASES.md#111-back-up-the-acquisition).

### 1.12 Preview the README snapshot

```bash
just performance-readme --preview
```

Compare the four selected construction rows with the complete report.

[Recovery for step 1.12](RECOVERING_RELEASES.md#112-preview-the-readme-snapshot).

<a id="5-publish-the-readme-performance-snapshot"></a>

### 1.13 Publish the README snapshot

```bash
just performance-readme
```

Review the marked section in `README.md` and `docs/assets/bench/release-performance.csv`. Both come from the retained run.

[Recovery for step 1.13](RECOVERING_RELEASES.md#113-publish-the-readme-snapshot).

### 1.14 Dry-run the Cargo package

```bash
just publish-check
```

This validates crates.io metadata and dry-runs the locked package with the release artifacts in the working tree.

[Recovery for step 1.14](RECOVERING_RELEASES.md#114-dry-run-the-cargo-package).

<a id="7-review-stage-and-commit-the-release-artifacts"></a>

### 1.15 Inspect the candidate files

```bash
git --no-pager status --short --untracked-files=all
git --no-pager diff
```

Inspect new files as well. Account for version metadata, root and fixture locks, changelog archives, README, CSV, performance report and run history.
The external owner directory stays outside the commit.

[Recovery for step 1.15](RECOVERING_RELEASES.md#115-inspect-the-candidate-files).

### 1.16 Stage the release artifacts

From the repository root, once every listed change belongs to the release, stage the complete candidate, including new run records and deletions.

```bash
git add -A -- .
```

If unrelated work is present, use `git add --` with the individually reviewed paths.

[Recovery for step 1.16](RECOVERING_RELEASES.md#116-stage-the-release-artifacts).

### 1.17 Review the staged diff

```bash
git --no-pager diff --cached --check
git --no-pager diff --cached --stat
git --no-pager diff --cached
```

Compare the index with the expected release artifacts, including the new benchmark files. Check for omitted unstaged or
untracked outputs before committing.

[Recovery for step 1.17](RECOVERING_RELEASES.md#117-review-the-staged-diff).

### 1.18 Commit the reviewed candidate

```bash
git commit -m "chore(release): release $TAG"
```

Record the preparation SHA. The following gates run on that clean commit.

[Recovery for step 1.18](RECOVERING_RELEASES.md#118-commit-the-reviewed-candidate).

### 1.19 Verify benchmark evidence

```bash
just release-preflight
```

This checks the original acquisition and exact publication receipt against the clean preparation commit.

[Recovery for step 1.19](RECOVERING_RELEASES.md#119-verify-benchmark-evidence).

### 1.20 Run the security checks

```bash
just security
```

[Recovery for step 1.20](RECOVERING_RELEASES.md#120-run-the-security-checks).

### 1.21 Run local CI

```bash
just ci
```

Retain the result for the same preparation commit.

[Recovery for step 1.21](RECOVERING_RELEASES.md#121-run-local-ci).

### 1.22 Review the outgoing changes

Before sending the diff to CodeRabbit, confirm that the branch changes, staged and unstaged edits, and non-ignored untracked files all belong to this release.

```bash
just review origin/main
```

Retain the terminal result of the included review and the
[receipt-backed review](dev/commands.md#local-coderabbit-review) for any large raw payload assigned to preflight.

[Recovery for step 1.22](RECOVERING_RELEASES.md#122-review-the-outgoing-changes).

<a id="8-push-the-branch-and-open-the-pr"></a>

### 1.23 Push the release branch

```bash
git push -u origin "release/$TAG"
```

[Recovery for step 1.23](RECOVERING_RELEASES.md#123-push-the-release-branch).

### 1.24 Open the release PR

```bash
gh pr create --repo acgetchell/delaunay --base main --head "release/$TAG" --title "chore(release): release $TAG"
```

Link the release tracker, acquisition and preparation SHA, preflight and push-gate results in the PR body.

[Recovery for step 1.24](RECOVERING_RELEASES.md#124-open-the-release-pr).

### 1.25 Merge the release PR

Wait for required hosted checks and reviews on the final revision. Merge through the repository’s PR flow and record the PR number and merge SHA.

[Recovery for step 1.25](RECOVERING_RELEASES.md#125-merge-the-release-pr).

## Step 2. Publish after the PR is merged

<a id="1-synchronize-main"></a>

### 2.1 Check out the merge commit

Set `RELEASE_COMMIT` to the full merge SHA from the release PR. Work from a clean checkout at that exact commit through tagging.

```bash
(
  set -e
  git switch main
  git pull --ff-only origin main
  git --no-pager show --no-patch "$RELEASE_COMMIT"
  if [[ "$(git --no-pager rev-parse HEAD)" != "$RELEASE_COMMIT" ]]; then
    echo 'Stop at step 2.1. HEAD differs from the release PR merge commit.' >&2
    exit 1
  fi
  changes=$(git --no-pager status --porcelain --untracked-files=all)
  if [[ -n "$changes" ]]; then
    echo 'Stop at step 2.1. The release checkout has local changes.' >&2
    exit 1
  fi
)
```

[Recovery for step 2.1](RECOVERING_RELEASES.md#21-check-out-the-merge-commit).

### 2.2 Wait for CI on the merge commit

Find the original push to `main`. Check the portable and three native build gates, Clippy and repository-rule SARIF, package producer and separate signer.
Record the run and attempt that passed together.

```bash
gh run list --repo acgetchell/delaunay --workflow ci.yml --event push --branch main \
  --commit "$RELEASE_COMMIT" --json databaseId,attempt,status,conclusion,url
```

[Recovery for step 2.2](RECOVERING_RELEASES.md#22-wait-for-ci-on-the-merge-commit).

<a id="2-verify-the-release-commit"></a>
<a id="4-verify-the-release-commit"></a>

### 2.3 Accept the signed evidence

```bash
just release-evidence
```

Check the acceptance’s final commit, native run, attempt, artifact and crate checksum against the original benchmark acquisition.
Record the external handoff path and the SHA-256 of the accepted crate.

[Recovery for step 2.3](RECOVERING_RELEASES.md#23-accept-the-signed-evidence).

### 2.4 Back up the accepted evidence

Run `just release-status` and back up the entire commit directory it prints. Preserve its layout. Keep the candidate's `policy.json` and
`acceptance.json` alongside `evidence/`, which contains the native `selection.json`, its own `acceptance.json` and the original signed artifact ZIP.

[Recovery for step 2.4](RECOVERING_RELEASES.md#24-back-up-the-accepted-evidence).

<a id="3-create-and-verify-the-annotated-tag"></a>
<a id="2-create-and-verify-the-annotated-tag"></a>

### 2.5 Create the annotated tag

```bash
just tag "$TAG"
```

Check the annotation and peeled commit against the accepted main commit.

[Recovery for step 2.5](RECOVERING_RELEASES.md#25-create-the-annotated-tag).

<a id="4-push-the-tag"></a>
<a id="3-push-the-tag"></a>

### 2.6 Push the annotated tag

```bash
git push origin "refs/tags/$TAG"
```

The tag push starts **Prepare GitHub release**.

[Recovery for step 2.6](RECOVERING_RELEASES.md#26-push-the-annotated-tag).

### 2.7 Wait for draft preparation

Open attempt one of **Prepare GitHub release** for the tag push. Keep the original draft handoff, `draft-state` artifact,
`draft-receipt.json` and `target.json`.

```bash
gh run list --repo acgetchell/delaunay --workflow prepare-release.yml --event push --branch "$TAG" \
  --commit "$RELEASE_COMMIT" --json databaseId,attempt,status,conclusion,url
```

[Recovery for step 2.7](RECOVERING_RELEASES.md#27-wait-for-draft-preparation).

<a id="6-attach-the-accepted-acquisition-and-review-the-draft"></a>
<a id="6-run-benchmarks-and-review-the-draft"></a>
<a id="29-stage-the-benchmark-assets"></a>

### 2.8 Stage the crate and benchmark assets

```bash
just release-stage
```

From the clean tagged checkout, RRT verifies the original draft receipt and stages the signed `.crate`, canonical benchmark archive,
`policy.json` and `acceptance.json`. Keep the printed draft URL and back up `staging.json`, `draft/target.json` and `transfer.json`
in the commit directory from [step 2.4](#24-back-up-the-accepted-evidence). The transfer identifies each asset by name, ID, size and SHA-256.

[Recovery for step 2.8](RECOVERING_RELEASES.md#28-stage-the-crate-and-benchmark-assets).

<a id="210-dispatch-benchmark-attachment"></a>

### 2.9 Dispatch benchmark verification

Confirm the staged crate, benchmark archive, policy and acceptance may be retained as an Actions artifact for 30 days.

```bash
just release-benchmarks "$TAG"
```

Keep the run URL. RRT records the request in `benchmark-dispatch.json` and its run ID in `benchmark-dispatch.run.json` beside the transfer.
Back up the commit directory again after the dispatch command returns, including the original request and any receipt.

[Recovery for step 2.9](RECOVERING_RELEASES.md#29-dispatch-benchmark-verification).

<a id="211-wait-for-benchmark-attachment"></a>

### 2.10 Wait for benchmark verification

Set `BENCHMARK_RUN_ID` to the number in the dispatch URL.

```bash
gh run watch "$BENCHMARK_RUN_ID" --repo acgetchell/delaunay --exit-status
```

Require attempt one to succeed. Its verifier authenticates the staged archive against the retained acquisition and the staged crate against signed CI bytes.
The final `confirm-draft` job reads the draft again and checks every asset ID and digest against the original transfer.

[Recovery for step 2.10](RECOVERING_RELEASES.md#210-wait-for-benchmark-verification).

<a id="5-inspect-the-prepared-draft-github-release"></a>
<a id="5-create-the-draft-github-release"></a>
<a id="28-inspect-the-prepared-draft"></a>

### 2.11 Inspect the staged draft

```bash
just release-inspect "$TAG"
```

Open the printed draft URL. Compare the numeric release ID, tag and commit with the original target.
Read the title and notes against the changelog. Check the asset IDs, sizes and SHA-256 digests against the signed crate and the retained benchmark records.

[Recovery for step 2.11](RECOVERING_RELEASES.md#211-inspect-the-staged-draft).

<a id="212-review-the-draft-assets"></a>

### 2.12 Record the draft review

```bash
just release-review "$TAG"
```

Check the recorded review against the inventory inspected in step 2.11. The receipt binds the original benchmark verification run, attempt and job.
Keep exclusive control of the draft and assets through publication.

[Recovery for step 2.12](RECOVERING_RELEASES.md#212-record-the-draft-review).

<a id="7-publish-the-reviewed-draft-and-approve-cargo-publication"></a>

### 2.13 Publish the GitHub release

```bash
just release-publish "$TAG"
```

Use the maintainer’s authenticated GitHub session. RRT checks the recorded review, captured draft and original benchmark verification before publication.

[Recovery for step 2.13](RECOVERING_RELEASES.md#213-publish-the-github-release).

### 2.14 Verify the immutable GitHub release

```bash
gh run list --repo acgetchell/delaunay --workflow verify-release.yml --event release \
  --commit "$RELEASE_COMMIT" --json databaseId,attempt,status,conclusion,displayTitle,url
```

Wait for **Verify published GitHub release** for this exact tag and numeric release ID. Require attempt one to succeed and retain its
`published-release-RUN_ID-1` receipt. This read-only workflow verifies the immutable release and its assets. The receipt is required for registry dispatch.

[Recovery for step 2.14](RECOVERING_RELEASES.md#214-verify-the-immutable-github-release).

### 2.15 Confirm Trusted Publishing

Verify the live crates.io publisher for `acgetchell/delaunay`, `publish-crates.yml` and environment `crates-io`. Confirm the
required reviewer and `v*` tag restriction.
Record the settings in the release tracker. [Trusted Publishing setup](#configure-trusted-publishing-before-the-next-release)

[Recovery for step 2.15](RECOVERING_RELEASES.md#215-confirm-trusted-publishing).

### 2.16 Dispatch publication to crates.io

```bash
just release-upload "$TAG"
```

Open **Publish to crates.io** for that tag and commit. Keep its run ID and attempt.
RRT journals the reviewed transfer and proof of the original published event before dispatch.

[Recovery for step 2.16](RECOVERING_RELEASES.md#216-dispatch-publication-to-cratesio).

### 2.17 Verify the deployment request

Wait for the registry run’s `verify` job. Check its release, commit and attempt. It builds the package with Cargo's dry run,
verifies the reproduced archive against the original dispatch proof, and records the runtime for the protected publisher.

[Recovery for step 2.17](RECOVERING_RELEASES.md#217-verify-the-deployment-request).

### 2.18 Approve the crates.io deployment

In that run, choose **Review deployments**, select **crates-io**, and choose **Approve and deploy**.

[Recovery for step 2.18](RECOVERING_RELEASES.md#218-approve-the-cratesio-deployment).

### 2.19 Wait for the crate upload

Wait for the approved `publish` job. It reproduces the crate with the verified runtime, checks the original dispatch proof and archive bytes,
then requests a short-lived OIDC token. Native `cargo publish` packages the same locked checkout again for upload.
Keep the post-upload checksum verification result even if Cargo times out.
[RRT's Cargo publication contract](https://github.com/acgetchell/research-repo-tools/issues/291)

[Recovery for step 2.19](RECOVERING_RELEASES.md#219-wait-for-the-crate-upload).

<a id="8-verify-registry-availability-and-downstream-resolution"></a>

### 2.20 Verify registry availability

```bash
just release-verify "$TAG"
```

Confirm the immutable release and its reviewed asset inventory. RRT compares the crates.io checksum with the exact staged crate.

[Recovery for step 2.20](RECOVERING_RELEASES.md#220-verify-registry-availability).

### 2.21 Compare the crate checksum

Compare the crates.io checksum for the exact version with `archive.sha256` in the signed `validation.json` from the accepted main-push artifact.
Record both values.

```bash
curl --fail --silent --show-error "https://crates.io/api/v1/crates/delaunay/${TAG#v}" | jq -er '.version.checksum'
```

[Recovery for step 2.21](RECOVERING_RELEASES.md#221-compare-the-crate-checksum).

### 2.22 Check default consumer resolution

Use the release toolchain and a fresh Cargo home. Run this and the next two steps from the tagged checkout in the same Bash or zsh session.
Keep the printed consumer directory for recovery.

```bash
CONSUMER="$(mktemp -d)"
printf '%s\n' "$CONSUMER"
consumer_cargo() {
  uv run --locked --no-sync --group dev research-repo-tools toolchain run --tool cargo -- \
    env CARGO_HOME="$CONSUMER/cargo-home" cargo "$@"
}
consumer_cargo new --vcs none --name delaunay_release_check "$CONSUMER/project"
MANIFEST="$CONSUMER/project/Cargo.toml"
consumer_cargo add --manifest-path "$MANIFEST" "delaunay@=${TAG#v}"
consumer_cargo check --locked --manifest-path "$MANIFEST"
```

[Recovery for step 2.22](RECOVERING_RELEASES.md#222-check-default-consumer-resolution).

### 2.23 Check consumer features

```bash
consumer_cargo add --manifest-path "$MANIFEST" "delaunay@=${TAG#v}" \
  --features bench,bench-logging,cli,count-allocations,diagnostics,slow-tests
consumer_cargo check --locked --manifest-path "$MANIFEST"
```

[Recovery for step 2.23](RECOVERING_RELEASES.md#223-check-consumer-features).

### 2.24 Test downstream triangle gluing

```bash
consumer_cargo add --manifest-path "$MANIFEST" --dev ciborium@0.2.2 serde_json@1
mkdir -p "$CONSUMER/project/tests"
git --no-pager show "${TAG}:tests/triangle_gluing.rs" > "$CONSUMER/project/tests/triangle_gluing.rs"
consumer_cargo test --locked --manifest-path "$MANIFEST" --test triangle_gluing
```

Retain the result before dependent causal-triangulations releases.

[Recovery for step 2.24](RECOVERING_RELEASES.md#224-test-downstream-triangle-gluing).

<a id="9-verify-the-zenodo-release-metadata"></a>

### 2.25 Verify the Zenodo record

Open the version-specific Zenodo record under concept DOI `10.5281/zenodo.16931097`. Check its software version, including the leading `v`, and compare
its publication date with `date-released` in `CITATION.cff`.

[Recovery for step 2.25](RECOVERING_RELEASES.md#225-verify-the-zenodo-record).

### 2.26 Complete the release tracker

Record the tag, merge SHA, benchmark and publishing runs and attempts, registry URL and checksum, consumer test results and Zenodo record.
Close the release tracker when its acceptance criteria are complete.

[Recovery for step 2.26](RECOVERING_RELEASES.md#226-complete-the-release-tracker).

<a id="10-remove-the-merged-release-branch"></a>

### 2.27 Remove the local release branch

After verification, switch back to `main` and delete the merged local branch.

```bash
git switch main
git branch -d "release/$TAG"
```

[Recovery for step 2.27](RECOVERING_RELEASES.md#227-remove-the-local-release-branch).

### 2.28 Remove the remote release branch

If the PR merge left the branch on GitHub, remove that branch.

```bash
git push origin --delete "release/$TAG"
```

[Recovery for step 2.28](RECOVERING_RELEASES.md#228-remove-the-remote-release-branch).

<a id="handling-fixes-found-during-preparation"></a>
<a id="resuming-an-unpublished-release-after-another-pr"></a>

## Recovering a failed run

Use the [recovery guide](RECOVERING_RELEASES.md) for the interrupted numbered step. For a changed candidate, start with
[corrections after acquisition](RECOVERING_RELEASES.md#correct-a-candidate-after-acquisition).

## Reusable CI evidence

RRT v0.3.6 owns the release handoff from the first benchmark acquisition through registry verification. Delaunay declares the
173 scientific cases, required native jobs, package features, archive name and approval environment.

Trusted main CI verifies default and all-feature Cargo packages. A separate signer authenticates `cargo-producer-RUN_ID-ATTEMPT`
by artifact ID, digest, run and attempt. The signed `release-evidence-RUN_ID-ATTEMPT` artifact retains
the original crate, `validation.json` and Sigstore bundle for 30 days.
The `cargo-archive` guarantee binds the archive and tool identities to the original commit and CI run.

`just release-evidence` verifies the original acquisition digest, exact generated outputs and signed native selection against the clean final commit.
The commit handoff stores the signed native evidence under `evidence/` and keeps `policy.json` and `acceptance.json` at its root.
RRT checks those records again before tagging and staging.

The common harness runs the 10/15/20/25/100 sample counts declared by Delaunay's release-signal plan on both source exports.
Discovery has a 30-minute ceiling. Each scientific gate and timing command has a six-hour ceiling.
Use `just performance-release --progress-cadence 60` for one-minute heartbeats during acquisition.
The published archive retains `evidence/run.json`, `evidence/evidence.json`, `reuse.json` and the original samples under
`criterion/trial-1/release-signal/`. To inspect a published comparison, use `just performance-github-assets "$TAG" "$BASELINE_TAG"` with its declared baseline.

| Recipe | Purpose |
| --- | --- |
| `changelog-release TAG [DATE]` | Generate prospective notes with the prepared citation date |
| `changelog-preview [--tag TAG] [--date DATE]` | Preview generation without publishing files |
| `release-dependency-builds` | Prepare local source-build receipts for the current release inputs |
| `performance-prepare` | Capture release/ref assertions without timing |
| `performance-release` | Acquire once, freeze owner records, promote reports |
| `performance-resume` | Resume the original checkpoint, subject to shared recovery checks |
| `performance-capture` | Retry retention from the original benchmark inputs |
| `performance-promote`, `performance-readme` | Render retained evidence and publish README outputs |
| `release-package DIRECTORY` | Verify the Cargo package and write the validated crate |
| `release-evidence` | Accept or revalidate final-main evidence and the original acquisition |
| `release-status` | Print the handoff directory and retained state for the current commit |
| `release-assets ARGS` | Inspect the draft or recover its original writer journal with RRT’s release asset commands |
| `release-run RECIPE [ARGS]` | Run a local release recipe with the pinned uv |
| `release-stage` | Attach the signed crate, canonical benchmark archive, policy and acceptance to the original draft |
| `release-benchmarks TAG [--recover-run RUN_ID]` | Dispatch staged benchmark verification or recover the original run |
| `release-inspect TAG`, `release-review TAG` | Compare the live draft with retained records and record maintainer review |
| `release-publish TAG` | Publish the reviewed draft from the maintainer’s session |
| `release-recover-event TAG ARGS` | Recover an eligible original published-event setup failure with a reproduced crate |
| `release-upload TAG [FAILED_RUN_ID]` | Open or recover the protected crates.io deployment |
| `release-verify TAG` | Verify the immutable assets and crates.io checksum |

## Release command alignment

The released [la-stack v0.5.3 guide](https://github.com/acgetchell/la-stack/blob/7165ed562f2e4611d201e574fc1f600a8ad8b33e/docs/RELEASING.md),
[recipes](https://github.com/acgetchell/la-stack/blob/7165ed562f2e4611d201e574fc1f600a8ad8b33e/justfile)
and [workflows](https://github.com/acgetchell/la-stack/tree/7165ed562f2e4611d201e574fc1f600a8ad8b33e/.github/workflows)
define the comparison for [#693](https://github.com/acgetchell/delaunay/issues/693).
The tag resolves to `7165ed562f2e4611d201e574fc1f600a8ad8b33e`. Its non-yanked
registry checksum matches the lockfile at the original Delaunay adoption
revision [#699](https://github.com/acgetchell/delaunay/pull/699). The current
Cargo lockfiles resolve [la-stack 0.5.4](https://crates.io/crates/la-stack/0.5.4).
The [v0.5.3 release record](https://github.com/acgetchell/la-stack/issues/333)
links the successful native and signed package-evidence run and records the
remaining fresh-consumer failures from that release.

- `update-version`, `changelog-release`, `release-version-check` and
  `publish-check` synchronize release metadata and validate the candidate.
  One acquisition supplies reports and the README. Delaunay retains its
  scientific workload and default/all-feature Cargo package checks.
- `release-evidence` inspects the original acquisition and signed final-main
  evidence. `tag` revalidates the saved acceptance and writes the annotation
  from the changelog section shown by `release-notes`. Delaunay binds the
  signed Cargo archive digest before tagging.
- A tag push prepares the draft using signed native evidence. `release-stage` attaches the signed crate and benchmark evidence.
  `release-benchmarks TAG` verifies those exact bytes on the original dispatch.
- `release-inspect TAG` and `release-review TAG` bind approval to the captured draft. `release-publish TAG` publishes it.
  `verify-release.yml` retains the published event. `release-upload TAG` carries that event and the reviewed transfer across
  deployment approval. The protected job reproduces the crate before requesting a crates.io token.

## Validate shared-tooling adoption

Complete shared-tooling adoption before preparing the consumer release. The
initial release command migration was tracked by
[#693](https://github.com/acgetchell/delaunay/issues/693); its published-package,
native and operational acceptance belongs to
[#696](https://github.com/acgetchell/delaunay/issues/696). See the current
[RRT adoption notes](dev/tooling_adoption.md#v036-release-workflow-adoption).

Reconcile the manifest, lock, isolated runtime pins, Just recipes and composite
actions against the published supplying package. A version bump does not rewrite
existing workflow arguments. For source evidence verification, keep
`tooling/release-evidence.toml` relative to the source `--root`; retain the
external handoff copy for the isolated writer. Preserve path containment.

Keep full contributor setup for local development. Release phases must select
only their required tools, consistently through sync, check, export and run.
Retain necessary native dependency preparation separately. Verification and
recovery must not implicitly install unrelated tools, rebuild packages or acquire
benchmarks. Preserve the explicit post-approval Cargo reproduction boundary.

Execute the consumer's actual shell blocks and transitive recipes against the
installed published package with inert provider boundaries. Require successful
policy parsing and original handoff/journal recovery; retain failure sentinels
for unintended setup, builds and acquisition. YAML presence checks alone do not
establish that those commands work. Keep live permissions, tag-only writes and
publication checks within their existing authorization boundaries.

Record native checks and hosted cold/warm setup, operation and complete-job
durations under #696 with source/package identities, runner, cache state,
run/attempt, configured timeout and justified budget margin. Distinguish queue
time and applicable approval waits from execution. Reuse eligible retained
evidence only when its identity, context and freshness still match; command
integration tests alone do not require another benchmark acquisition. Pending
consumer validation does not block RRT publication.

## Configure Trusted Publishing before the next release

Follow the current [crates.io setup requirements](https://crates.io/docs/trusted-publishing).
Trusted Publishing requires an already-published crate and crate ownership;
initial publication uses an API token. `delaunay` already exists, so no throwaway
version or initial upload is needed. As its owner, register this exact identity
under the crate's [Settings → Trusted Publishing](https://crates.io/crates/delaunay/settings):

| Field | Value |
| --- | --- |
| Publisher | GitHub |
| Repository owner | `acgetchell` |
| Repository name | `delaunay` |
| Workflow filename | `publish-crates.yml` |
| Environment name | `crates-io` |

Choose **Add**, enter the values above, and submit **Add** on the registration
form. Use only the workflow filename, without `.github/workflows/`.
Although the form calls the environment optional, include `crates-io` to bind
this publisher to the approval gate. Verify the saved row shows all four
identity fields and owner ID `434849`. An existing matching row needs no new
registration. Adding the publisher does not publish a crate version.

Create GitHub's `crates-io` environment with required maintainer reviewers,
administrator bypass disabled, and selected deployment tags matching `v*` only
(no branches). The reviewed payloads are
[`crates-io-environment.json`](../.github/settings/crates-io-environment.json) and
[`crates-io-tags.json`](../.github/settings/crates-io-tags.json).
Use `acgetchell` (user ID 434849) as the required reviewer and
permit that maintainer to approve their own deployment; self-review prevention
needs another eligible reviewer. The stable-tag and reviewed-commit gates still
apply after deployment approval. If repository Actions policy uses an allowlist,
add only the reviewed, pinned `rust-lang/crates-io-auth-action` entry from
[`actions-selected.json`](../.github/settings/actions-selected.json) while
preserving existing entries. Publishing-workflow dependency updates require
maintainer review rather than Dependabot automatic approval. Do not add a
long-lived `CARGO_REGISTRY_TOKEN` secret.

Workflow YAML does not apply account configuration. Inspect
`gh api repos/acgetchell/delaunay/immutable-releases`; `enabled` must be `true`.
Record the actual crates.io publisher identity, GitHub environment
reviewers/tag policy, allowlist, and permissions evidence in the active release
tracker before publication. [#618](https://github.com/acgetchell/delaunay/issues/618)
records the initial setup.
Validate the source with `just check-config`, `just python-check`,
`just test-python`, `just check-docs` and `just doc-check`; PR tests use simulated
providers and never upload crates. Native CI and successful approved publication
remain separate rollout evidence.

On October 22, 2026, authenticated crates.io settings confirmed the exact
publisher above, including owner ID `434849` and environment `crates-io`.
GitHub API readback confirmed release immutability enabled, required
`acgetchell` review with self-review permitted, administrator bypass disabled,
and `v*` tags only. The Actions allowlist contains the exact reviewed
authentication-action commit. These values match the workflow on GitHub and
the artifact-promotion changes.

That readback recorded the crates.io **Require trusted publishing for all new
versions** option as unchecked. This optional restriction is separate from
publisher registration. Re-read live settings before changing them, preserving
newer entries. Record v0.8.5 OIDC publication and downstream resolution in
[release tracker #696](https://github.com/acgetchell/delaunay/issues/696).

[s1.1]: #11-prepare-the-environment
[s1.2]: #12-land-dependency-maintenance
[s1.3]: #13-create-the-release-branch
[s1.4]: #14-update-release-metadata
[s1.5]: #15-generate-the-changelog
[s1.6]: #16-check-the-release-version-and-date
[s1.7]: #17-build-dependency-receipts
[s1.8]: #18-verify-dependency-provenance
[s1.9]: #19-prepare-the-benchmark-comparison
[s1.10]: #110-acquire-release-benchmarks
[s1.11]: #111-back-up-the-acquisition
[s1.12]: #112-preview-the-readme-snapshot
[s1.13]: #113-publish-the-readme-snapshot
[s1.14]: #114-dry-run-the-cargo-package
[s1.15]: #115-inspect-the-candidate-files
[s1.16]: #116-stage-the-release-artifacts
[s1.17]: #117-review-the-staged-diff
[s1.18]: #118-commit-the-reviewed-candidate
[s1.19]: #119-verify-benchmark-evidence
[s1.20]: #120-run-the-security-checks
[s1.21]: #121-run-local-ci
[s1.22]: #122-review-the-outgoing-changes
[s1.23]: #123-push-the-release-branch
[s1.24]: #124-open-the-release-pr
[s1.25]: #125-merge-the-release-pr
[s2.1]: #21-check-out-the-merge-commit
[s2.2]: #22-wait-for-ci-on-the-merge-commit
[s2.3]: #23-accept-the-signed-evidence
[s2.4]: #24-back-up-the-accepted-evidence
[s2.5]: #25-create-the-annotated-tag
[s2.6]: #26-push-the-annotated-tag
[s2.7]: #27-wait-for-draft-preparation
[s2.8]: #28-stage-the-crate-and-benchmark-assets
[s2.9]: #29-dispatch-benchmark-verification
[s2.10]: #210-wait-for-benchmark-verification
[s2.11]: #211-inspect-the-staged-draft
[s2.12]: #212-record-the-draft-review
[s2.13]: #213-publish-the-github-release
[s2.14]: #214-verify-the-immutable-github-release
[s2.15]: #215-confirm-trusted-publishing
[s2.16]: #216-dispatch-publication-to-cratesio
[s2.17]: #217-verify-the-deployment-request
[s2.18]: #218-approve-the-cratesio-deployment
[s2.19]: #219-wait-for-the-crate-upload
[s2.20]: #220-verify-registry-availability
[s2.21]: #221-compare-the-crate-checksum
[s2.22]: #222-check-default-consumer-resolution
[s2.23]: #223-check-consumer-features
[s2.24]: #224-test-downstream-triangle-gluing
[s2.25]: #225-verify-the-zenodo-record
[s2.26]: #226-complete-the-release-tracker
[s2.27]: #227-remove-the-local-release-branch
[s2.28]: #228-remove-the-remote-release-branch
