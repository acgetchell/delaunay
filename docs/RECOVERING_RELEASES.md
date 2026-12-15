# Recovering an unfinished Delaunay release

Find the interrupted [release checkpoint](RELEASING.md#contents). Restore the checkout, `TAG`, `RELEASE_TRACKER`, acquisition owner,
`RELEASE_BACKUP` and `RELEASE_COMMIT`. Resume at the first unfinished command in that checkpoint.
Use the recorded release ID, workflow run and attempt when a remote action may already have succeeded.
For the default owner, return to the same checkout and its sibling `release-handoffs/` directory. For a custom acquisition,
set `RRT_RELEASE_ACQUISITION` to its original absolute path. Run `just release-status` from the release commit to locate the handoff.
If you resume in a new shell after accepting signed evidence, set `COMMIT_DIR` to the commit directory printed by `just release-status`.
Run the `with_evidence_backup` block in [step 2.1](RELEASING.md#21-accept-signed-evidence)
to restore the function and verify a fresh backup before resuming.

- [Preparing the release PR](#preparing-the-release-pr)
- [Publishing after merge](#publishing-after-merge)
- [Correcting a candidate after acquisition](#correct-a-candidate-after-acquisition)
- [Repeating the registry visibility check](#repeat-registry-visibility)
- [Trusted Publishing setup](#trusted-publishing-setup)

## Preparing the release PR

### 1.1 Start the release branch

<!-- markdownlint-disable-next-line MD033 -->
<a id="11-prepare-the-environment"></a>
**Prepare the environment.**
Restore the pinned tools using the [development setup](dev/commands.md#justfile-usage). In a new shell, restore `TAG` and `RELEASE_TRACKER`.
If the issue is closed or the milestone differs, find the open tracker for this release before continuing.
Check the remote and authenticated account before resuming.

<!-- markdownlint-disable-next-line MD033 -->
<a id="12-land-dependency-maintenance"></a>
**Land dependency maintenance.**
If `just update` stopped, inspect its completed changes and finish them in the maintenance PR. If it ran during release preparation,
preserve the diff and the original acquisition. Reconcile changed inputs before measuring or reusing results.

<!-- markdownlint-disable-next-line MD033 -->
<a id="13-create-the-release-branch"></a>
**Create the release branch.**
If the branch exists, inspect `git --no-pager log -1 "release/$TAG"` and its diff against `origin/main`. Resume the matching
branch after checking its worktree.

[Return to 1.1](RELEASING.md#11-start-the-release-branch).

### 1.2 Verify metadata and dependencies

<!-- markdownlint-disable-next-line MD033 -->
<a id="14-update-release-metadata"></a>
**Update release metadata.**
Inspect the diff and any rollback diagnostics. If retrying on a later UTC day, pass `--date YYYY-MM-DD` with the original declared date.
For an intentional date change, regenerate the changelog before acquisition.

<!-- markdownlint-disable-next-line MD033 -->
<a id="15-generate-the-changelog"></a>
**Generate the changelog.**
Use `just changelog-preview --tag "$TAG"` to inspect the proposed notes. Correct the metadata or generation inputs, then regenerate the notes and archives.

<!-- markdownlint-disable-next-line MD033 -->
<a id="16-check-the-release-version-and-date"></a>
**Check the release version and date.**
Compare `Cargo.toml`, `CITATION.cff` and the generated heading. In [step 1.2](RELEASING.md#12-verify-metadata-and-dependencies),
correct the metadata before regenerating notes.

<!-- markdownlint-disable-next-line MD033 -->
<a id="17-build-dependency-receipts"></a>
**Build dependency receipts.**
Restore the release checkout, interpreter and locked environment. Rebuild receipts after changes to `pyproject.toml`, `uv.lock`
or `dependency-sources.toml`.

<!-- markdownlint-disable-next-line MD033 -->
<a id="18-verify-dependency-provenance"></a>
**Verify dependency provenance.**
Refresh stale or missing receipts at [step 1.2](RELEASING.md#12-verify-metadata-and-dependencies). Investigate a changed registry
source or digest before using it for measurement.

[Return to 1.2](RELEASING.md#12-verify-metadata-and-dependencies).

### 1.3 Acquire and back up benchmarks

<!-- markdownlint-disable-next-line MD033 -->
<a id="19-prepare-the-benchmark-comparison"></a>
**Prepare the benchmark comparison.**
Check the release history, locally available tags and `target/bench-reports/preparation.json`. If acquisition has begun,
inspect its checkpoint before repeating preparation.

<!-- markdownlint-disable-next-line MD033 -->
<a id="110-acquire-release-benchmarks"></a>
**Acquire release benchmarks.**
Inspect `target/bench-reports/release-checkpoint` on the acquiring machine. Resume a partial acquisition with `just performance-resume`.
If the original payload and envelope are complete but retention stopped, run `just performance-capture`.
If the report is missing or its promotion stopped, run `just performance-promote` against the same outputs after capture.
See [benchmark corrections](#correct-a-candidate-after-acquisition).

<!-- markdownlint-disable-next-line MD033 -->
<a id="111-back-up-the-acquisition"></a>

#### Back up the acquisition

If the copy or comparison failed, check storage space and permissions. Keep the original acquisition intact.
Create a fresh backup directory and compare again. Preserve `preparation.json`, `run.json`, `evidence.json`, `policy.json`,
`publication.json` and both digest files. Never repeat the measurement to repair a failed copy.

Restore the external acquisition directory from the trusted backup. Compare its preparation, acquisition and publication digests with the records
from the original acquiring machine before using them.

[Return to 1.3](RELEASING.md#13-acquire-and-back-up-benchmarks).

### 1.4 Review and commit the candidate

<!-- markdownlint-disable-next-line MD033 -->
<a id="112-preview-the-readme-snapshot"></a>
**Preview the README snapshot.**
If rows or identities disagree, inspect the retained run, consumer TOML and report. Recover incomplete promotion at
[step 1.3](RELEASING.md#13-acquire-and-back-up-benchmarks).

<!-- markdownlint-disable-next-line MD033 -->
<a id="113-publish-the-readme-snapshot"></a>
**Publish the README snapshot.**
Preserve any rollback paths. Recheck the preview and repeat publication against the same owner. If a measured input changed, follow
[benchmark corrections](#correct-a-candidate-after-acquisition).

<!-- markdownlint-disable-next-line MD033 -->
<a id="114-dry-run-the-cargo-package"></a>
**Dry-run the Cargo package.**
Read the Cargo metadata or packaging diagnostic. Fix source or packaged documentation before proceeding and reconcile any post-acquisition change.

<!-- markdownlint-disable-next-line MD033 -->
<a id="115-inspect-the-candidate-files"></a>
**Inspect the candidate files.**
Compare every path with the intended release outputs. Preserve unrelated work and resolve unexpected paths before staging or sending the diff for review.

<!-- markdownlint-disable-next-line MD033 -->
<a id="116-stage-the-release-artifacts"></a>
**Stage the release artifacts.**
If staging stopped or selected an unintended path, inspect `git --no-pager status --short`. Adjust the index by path,
preserving working files, and repeat the staged review.

<!-- markdownlint-disable-next-line MD033 -->
<a id="117-review-the-staged-diff"></a>
**Review the staged diff.**
Correct an omission at [step 1.4](RELEASING.md#14-review-and-commit-the-candidate). For a content mismatch, correct the source or
regenerate its output, then stage and inspect the complete diff again.

<!-- markdownlint-disable-next-line MD033 -->
<a id="118-commit-the-reviewed-candidate"></a>
**Commit the reviewed candidate.**
If the result is uncertain, use `git --no-pager show --stat HEAD` and `git --no-pager status --short` to determine whether the
reviewed commit already exists.
If it does, record its full SHA as `PREPARATION_SHA` and continue to preflight. Otherwise recheck the index before committing.

[Return to 1.4](RELEASING.md#14-review-and-commit-the-candidate).

### 1.5 Run the push gates

<!-- markdownlint-disable-next-line MD033 -->
<a id="119-verify-benchmark-evidence"></a>
**Verify benchmark evidence.**
Restore the original owner and clean commit. Use [benchmark corrections](#correct-a-candidate-after-acquisition) for a source,
harness, workload or receipt mismatch.

<!-- markdownlint-disable-next-line MD033 -->
<a id="120-run-the-security-checks"></a>
**Run the security checks.**
Inspect the failing scanner and report. Fix a confirmed issue, reconcile any measured input change, and refresh all push gates on the final candidate.

<!-- markdownlint-disable-next-line MD033 -->
<a id="121-run-local-ci"></a>
**Run local CI.**
Use the failing recipe in [development commands](dev/commands.md) to diagnose the failure. After a correction, repeat the
affected candidate steps and run full CI.

<!-- markdownlint-disable-next-line MD033 -->
<a id="122-review-the-outgoing-changes"></a>
**Review the outgoing changes.**
If the base is stale, refresh `origin/main` and review the final diff. Resolve unexpected skipped files or valid findings, then refresh the gates.
An incomplete review blocks the push. If CodeRabbit requests paid consent, follow the [local review policy](dev/commands.md#local-coderabbit-review).

[Return to 1.5](RELEASING.md#15-run-the-push-gates).

### 1.6 Open and merge the release PR

<!-- markdownlint-disable-next-line MD033 -->
<a id="123-push-the-release-branch"></a>
**Push the release branch.**
Compare `git --no-pager rev-parse HEAD` with `git --no-pager ls-remote origin "refs/heads/release/$TAG"`.
Continue with the PR if they match. If the remote differs, reconcile it before pushing.

<!-- markdownlint-disable-next-line MD033 -->
<a id="124-open-the-release-pr"></a>
**Open the release PR.**
Use `gh pr list --repo acgetchell/delaunay --state all --head "release/$TAG"` to find an existing PR before creating one.

<!-- markdownlint-disable-next-line MD033 -->
<a id="125-merge-the-release-pr"></a>
**Merge the release PR.**
While checks or reviews are pending, wait on the original PR. A merged PR needs no second merge.
Read `mergeCommit.oid` from the PR and verify its reviewed head. For a corrected candidate, follow
[benchmark corrections](#correct-a-candidate-after-acquisition).

[Return to 1.6](RELEASING.md#16-open-and-merge-the-release-pr).

## Publishing after merge

### 2.1 Accept signed evidence

<!-- markdownlint-disable-next-line MD033 -->
<a id="21-check-out-the-merge-commit"></a>
**Check out the merge commit.**
If `main` has advanced, confirm the PR merge SHA belongs to `origin/main`, then use `git switch --detach "$RELEASE_COMMIT"` from a clean tree.
Preserve local edits before switching.

<!-- markdownlint-disable-next-line MD033 -->
<a id="22-accept-and-back-up-the-signed-evidence"></a><a id="22-wait-for-ci-on-the-merge-commit"></a>

#### Accept and back up the signed evidence

Check the [main-push run](RELEASING.md#21-accept-signed-evidence). Wait while it is queued or running.
For a failed attempt, reconcile the cause before rerunning all its jobs within GitHub’s 30-day window. A manual dispatch cannot supply main-push evidence.
If no eligible run can be recovered, land a new reviewed commit before tagging. See
[exact-commit validation](dev/ci_validation.md#exact-commit-release-boundary).

<!-- markdownlint-disable-next-line MD033 -->
<a id="23-accept-the-signed-evidence"></a>
<!-- markdownlint-disable-next-line MD033 -->
<a id="24-back-up-the-accepted-evidence"></a>

Use `just release-status` to locate the commit handoff. Restore the complete commit directory if already accepted.
Check `evidence/selection.json`, its ZIPs and `evidence/acceptance.json` against the original run and artifact digests.
Check the candidate `acceptance.json` in the parent directory against that selection. Repeat `just release-evidence` on the same clean commit.
Reconcile any conflict with the original signed evidence before proceeding.

The signed `release-evidence-RUN_ID-ATTEMPT` artifact retains the original crate, `validation.json` and Sigstore bundle for 30 days.
The signer authenticates `cargo-producer-RUN_ID-ATTEMPT` by artifact ID, digest, run and attempt.
Back up the original signed ZIP, `evidence/selection.json`, both acceptance records and the root policy together.

[Return to 2.1](RELEASING.md#21-accept-signed-evidence).

### 2.2 Tag the reviewed commit

<!-- markdownlint-disable-next-line MD033 -->
<a id="23-create-and-verify-the-annotated-tag"></a><a id="25-create-the-annotated-tag"></a>

#### Create and verify the annotated tag

Inspect `git --no-pager tag --list "$TAG"`. If present, check the annotation with `git --no-pager cat-file tag "refs/tags/$TAG"` and
compare `git --no-pager rev-parse "refs/tags/$TAG^{commit}"` with the accepted SHA. Hold a conflicting tag for reconciliation.
Continue to the push only after confirming the original annotation and commit.

For a missing tag, restore the signed handoff. For a missing locked Cargo dependency, run `just release-fetch-dependencies` to refill
the managed cache. Use `just tag-preview "$TAG" --commit "$RELEASE_COMMIT"` to check metadata and notes. A preview cannot establish acceptance.

To select the reviewed record explicitly, set `ACCEPTANCE` to the absolute path of **the candidate** `acceptance.json` in the directory printed
by `just release-status`. The controller rejects a different path, including the native selection under `evidence/`.

```bash
just tag "$TAG" --acceptance "$ACCEPTANCE" --commit "$RELEASE_COMMIT"
```

If metadata must change, make a correction PR and follow [corrections after acquisition](#correct-a-candidate-after-acquisition).
Repeat [evidence acceptance](RELEASING.md#21-accept-signed-evidence) for the new merge commit.

<!-- markdownlint-disable-next-line MD033 -->
<a id="24-push-the-annotated-tag"></a><a id="26-push-the-annotated-tag"></a>
**Push the annotated tag.**
Use `git --no-pager ls-remote origin "refs/tags/$TAG" "refs/tags/$TAG^{}"`. Compare both the tag object and peeled commit with the local tag.
If both match, continue to draft preparation. Retry only after a successful lookup confirms absence.

[Return to 2.2](RELEASING.md#22-tag-the-reviewed-commit).

### 2.3 Verify the original draft

<!-- markdownlint-disable-next-line MD033 -->
<a id="2527-recover-the-original-draft"></a><a id="27-wait-for-draft-preparation"></a>

#### Recover the original draft

If no tag-push run appears, compare the [remote tag](#24-push-the-annotated-tag) and reviewed commit first.
Wait for queued work. Never substitute a later writer or create another draft to recover a download.

Set `WRITER_RUN_ID` to the original tag-push run from [step 2.3](RELEASING.md#23-verify-the-original-draft).
Inspect attempt one and record its job conclusions and artifact IDs before another attempt changes the run history.

```bash
gh run view "$WRITER_RUN_ID" --repo acgetchell/delaunay --attempt 1 --json jobs,url
gh api --paginate "repos/acgetchell/delaunay/actions/runs/$WRITER_RUN_ID/artifacts" \
  --jq '.artifacts[] | [.id, .name, .digest, .expired] | @tsv'
```

If `verify` succeeded and `prepare` stopped before creating a draft or reserving its journal, preserve the
`release-runtime-<run>-1` and `draft-handoff-<run>-1` artifacts and the writer log. Hold staging and give those records,
the tag and commit to the RRT maintainer. RRT permits fresh draft state only in the original run’s first attempt.

If the writer may have created a draft, preserve the complete `draft-state` journal and inspect the release and provider history independently.
With the original release ID and journal, follow [RRT’s authenticated recovery procedure][draft-recovery].
If there is a pending journal and no matching draft, preserve the pending intent for maintainer reconciliation.

If preparation succeeded but download failed, restore the original backup location and retry only the download into a fresh directory.
Match both artifact names to the recorded run and attempt. Reconcile missing or expired artifacts before staging.

[Return to 2.3](RELEASING.md#23-verify-the-original-draft).

### 2.4 Stage and verify the assets

<!-- markdownlint-disable-next-line MD033 -->
<a id="28-stage-the-crate-and-benchmark-assets"></a><a id="recover-staging"></a>

#### Stage the crate and benchmark assets

Retry `just release-stage` from the same clean checkout and handoff. RRT uses `staging.json` to resume uploads against the original asset IDs.
If the original writer failed after creating the draft, independently confirm its run ID and numeric release ID, then use
`just release-stage --recover-draft "$WRITER_RUN_ID" "$RELEASE_ID"`. Preserve the original draft receipt and journal.
A conflicting digest or release ID needs reconciliation before proceeding. [RRT draft recovery][draft-recovery]

<!-- markdownlint-disable-next-line MD033 -->
<a id="29-dispatch-benchmark-verification"></a>

#### Dispatch benchmark verification

With a saved run receipt, repeat `just release-benchmarks "$TAG"` to reopen the original run.
If the response was lost, find the original **Release Benchmarks** attempt for this tag and commit, then recover its ID.

```bash
gh run list --repo acgetchell/delaunay --workflow release-benchmarks.yml --event workflow_dispatch --branch "$TAG" \
  --commit "$RELEASE_COMMIT" --json databaseId,attempt,status,conclusion,url
```

If the lookup returns no run, keep `benchmark-dispatch.json`, `transfer.json` and any receipt. Hold redispatch while the
original request’s outcome is uncertain. Reconcile the history with the RRT maintainer before proceeding.
For a confirmed original run, set `BENCHMARK_RUN_ID` to its `databaseId` and recover the receipt.

```bash
just release-benchmarks "$TAG" --recover-run "$BENCHMARK_RUN_ID"
```

RRT compares the first attempt’s `benchmark-dispatch-<run>-1` input receipt with the retained request and transfer.
If the journal is missing, restore a backup containing the original `benchmark-dispatch.json`. A backup taken before dispatch contains
the staged transfer only. If that is the only backup, hold dispatch, preserve the existing run and its input receipt, and reconcile
the original request with the RRT maintainer. Reconcile ambiguous history or a superseded attempt before continuing.
[RRT benchmark recovery][benchmark-recovery]

<!-- markdownlint-disable-next-line MD033 -->
<a id="210-wait-for-benchmark-verification"></a>

#### Wait for benchmark verification

Use the watch command in [step 2.4](RELEASING.md#24-stage-and-verify-the-assets) with the original run ID. Keep the acquisition, draft, asset IDs,
`transfer.json`, dispatch journal, receipt and job logs together. Hold publication while any failure remains unresolved.

If the only failure was **Retrieve exact independently selected draft assets** in `fetch` or **Confirm live draft inventory** in `confirm-draft`,
check that **Confirm exhausted GitHub read retries** succeeded in that job. From the original handoff, select the original dispatch ID and run

```bash
just release-benchmarks "$TAG" --resume-fetch "$BENCHMARK_RUN_ID"
```

RRT verifies the failed attempt, hosted inputs and live draft before requesting a full rerun of that dispatch.
Preserve `benchmark-recovery-ATTEMPT.json` for each authorized attempt. Wait for both verification jobs on the new attempt.
If the response is lost, keep the authorization and inspect the original run before repeating the command.
For ambiguous requests, missing receipts, mismatched assets or verification failures, hold publication and follow
[RRT's recovery limits][benchmark-retries]. Do not manually rerun jobs, dispatch again or replace the assets.

[Return to 2.4](RELEASING.md#24-stage-and-verify-the-assets).

### 2.5 Review and publish on GitHub

<!-- markdownlint-disable-next-line MD033 -->
<a id="211-inspect-the-staged-draft"></a>
**Inspect the staged draft.**
Check the exact ID from `draft/target.json` against the current inventory.

```bash
gh api --paginate "repos/acgetchell/delaunay/releases/$RELEASE_ID/assets" \
  --jq '.[] | [.id, .name, .state, .size, .digest] | @tsv'
```

Reconcile missing or changed assets against the original [staging journal](#28-stage-the-crate-and-benchmark-assets) and transfer.
Review notes and title against the changelog and original receipt.

<!-- markdownlint-disable-next-line MD033 -->
<a id="212-record-the-draft-review"></a>
**Record the draft review.**
Confirm the original verification at [step 2.4](RELEASING.md#24-stage-and-verify-the-assets). Inspect the live draft and its receipts again
at [step 2.5](RELEASING.md#25-review-and-publish-on-github). Record the review once the transfer, notes and asset IDs agree.
For a draft recovered at [step 2.4](#28-stage-the-crate-and-benchmark-assets), use
`just release-review "$TAG" --recover-draft "$WRITER_RUN_ID" "$RELEASE_ID"` with the same IDs.

<!-- markdownlint-disable-next-line MD033 -->
<a id="213-publish-the-github-release"></a>

#### Publish the GitHub release

After a lost publication response, read the original release by numeric ID before issuing another write.

```bash
gh api "repos/acgetchell/delaunay/releases/$RELEASE_ID" \
  --jq '{id, tag_name, name, body, draft, prerelease, immutable, assets: [.assets[] | {id, name, state, size, digest}]}'
```

For a mutable draft, return to [draft inspection](RELEASING.md#25-review-and-publish-on-github) and reconcile the review before retrying.
If the writer required draft recovery at [step 2.4](#28-stage-the-crate-and-benchmark-assets), pass the same IDs to
`just release-publish "$TAG" --recover-draft "$WRITER_RUN_ID" "$RELEASE_ID"` when retrying a reviewed draft.
For a matching immutable release, skip publication and go directly to [published-event verification](#214-verify-the-immutable-github-release).
Preserve `transfer.json` and the reviewed digests if the inventory or release ID differs.

<!-- markdownlint-disable-next-line MD033 -->
<a id="214-verify-the-immutable-github-release"></a>

#### Verify the immutable GitHub release

Inspect attempt one of the original `verify-release.yml` run for the exact release ID, tag and commit. Preserve the run ID and logs.
After successful verification, the workflow retries a failed upload once and compares any stored receipt with the original bytes.
Set `PUBLISHED_EVENT_RUN` to the original run ID and record the ID and digest of any `published-release-RUN_ID-1` artifact.

```bash
gh run view "$PUBLISHED_EVENT_RUN" --repo acgetchell/delaunay --attempt 1 --json jobs,url
gh api --paginate "repos/acgetchell/delaunay/actions/runs/$PUBLISHED_EVENT_RUN/artifacts" \
  --jq '.artifacts[] | [.id, .name, .digest, .expired] | @tsv'
```

Recovery accepts two failure histories on attempt one.

- Setup failed before **Verify published release**. Verification and receipt retention were skipped and no receipt exists.
- **Verify published release** succeeded and **Retain published release receipt** was the only failed step.
  RRT authenticates any stored receipt against the original release, artifact identity and accepted hashes.

Hold crates.io dispatch if verification failed, the original event is ambiguous, or a receipt is duplicated, expired or inconsistent.
A successful first attempt requires its original receipt. Later attempts cannot replace that evidence.

On a host matching the signed package producer, restore the handoff and compare Cargo and verbose rustc versions against `archive.tools`
in `validation.json`. Reproduce the crate in an empty target outside the checkout.

```bash
TARGET_DIR=$(mktemp -d) &&
  uv run --locked --no-sync --group dev research-repo-tools toolchain run --tool cargo -- \
    cargo package --locked --no-verify --package delaunay --target-dir "$TARGET_DIR" &&
  just release-recover-event "$TAG" --run-id "$PUBLISHED_EVENT_RUN" --target-dir "$TARGET_DIR"
```

Preserve `recovered-event.json` in the commit handoff. Continue only when RRT authenticates the recovery.

[Return to 2.5](RELEASING.md#25-review-and-publish-on-github).

### 2.6 Request publication to crates.io

<!-- markdownlint-disable-next-line MD033 -->
<a id="215-confirm-trusted-publishing"></a>
**Confirm Trusted Publishing.**
Compare live settings with the [reviewed account configuration](#trusted-publishing-setup).
Have the crate owner correct a missing or mismatched registration before dispatch.

<!-- markdownlint-disable-next-line MD033 -->
<a id="216-dispatch-publication-to-cratesio"></a>

#### Dispatch publication to crates.io

After an uncertain response, inspect the original dispatch history for the tag and commit.

```bash
gh run list --repo acgetchell/delaunay --workflow publish-crates.yml --event workflow_dispatch --branch "$TAG" \
  --commit "$RELEASE_COMMIT" --json databaseId,attempt,status,conclusion,url
```

Restore `dispatch.json` and the reviewed transfer from the commit handoff. Run `just release-upload "$TAG"` to reopen the active deployment.
RRT uses the attempt-one `registry-dispatch-<run>-1` input artifact to recover a lost response. If multiple runs or conflicting inputs
prevent a match, reconcile the history before approving.

[Return to 2.6](RELEASING.md#26-request-publication-to-cratesio).

### 2.7 Approve and watch the upload

<!-- markdownlint-disable-next-line MD033 -->
<a id="217-verify-the-deployment-request"></a>

#### Verify the deployment request

While `verify` is running, wait. Confirm the original registry run, attempt, commit and environment before any approval.
If the run is missing or ambiguous, use [dispatch recovery](#216-dispatch-publication-to-cratesio).

Inspect the failed `verify` job and restore its prerequisite. If verification failed and `publish` was skipped on every attempt,
`just release-upload "$TAG" "$FAILED_RUN_ID"` checks registry absence and the complete history before dispatching a replacement.
Use the latest failed dispatch ID. Keep the original signed crate, acceptance, handoff and published assets.

If `verify` timed out or was cancelled before the publisher started, inspect the jobs for each attempt of that dispatch.
Set `ATTEMPT` to the attempt number you are inspecting.

```bash
gh api --paginate "repos/acgetchell/delaunay/actions/runs/$FAILED_RUN_ID/attempts/$ATTEMPT/jobs" \
  --jq '.jobs[] | [.name, .conclusion, .html_url] | @tsv'
just release-registry "$TAG" --expect absent
```

Record the job URLs and conclusions alongside the original dispatch receipt. If the version is visible, continue to
[step 2.8](RELEASING.md#28-check-the-published-crate). If it is absent and every `publish` job was skipped, hold publication
and give the RRT maintainer the dispatch and attempt IDs for recovery. RRT requires a `failure` conclusion for replacement dispatch.
Same-run recovery requires a publisher that previously started after successful verification.

<!-- markdownlint-disable-next-line MD033 -->
<a id="218-approve-the-cratesio-deployment"></a>
**Approve the crates.io deployment.**
If the browser fails to open, use the `url` from `gh run view`. Use `just release-upload "$TAG"` to reopen a pending deployment.
If approval already started the publisher, continue to [watching the upload](RELEASING.md#27-approve-and-watch-the-upload).

<!-- markdownlint-disable-next-line MD033 -->
<a id="219-wait-for-the-crate-upload"></a>

#### Wait for the crate upload

Inspect the original `publish` job and exact crates.io version. If the version is visible,
proceed to [registry verification](RELEASING.md#28-check-the-published-crate).
For a stopped publisher, set `REGISTRY_RUN_ID` to the `databaseId` of the original **Publish to crates.io** run for this tag and commit
from the [dispatch history](#216-dispatch-publication-to-cratesio). Verify the version is absent, then rerun all jobs of that
deployment so verification and approval belong to the same attempt.

```bash
just release-registry "$TAG" --expect absent &&
  gh run rerun "$REGISTRY_RUN_ID" --repo acgetchell/delaunay
```

[Return to 2.7](RELEASING.md#27-approve-and-watch-the-upload).

### 2.8 Check the published crate

<!-- markdownlint-disable-next-line MD033 -->
<a id="220-verify-registry-availability"></a>
**Verify registry availability.**
Restore the commit handoff and repeat `just release-verify "$TAG"`. Inspect the [registry visibility](#repeat-registry-visibility)
diagnostics before deciding whether an upload stopped or the registry is still serving an older response.

<!-- markdownlint-disable-next-line MD033 -->
<a id="221-compare-the-crate-checksum"></a>
**Compare the crate checksum.**
Reopen the artifact selected in [step 2.1](RELEASING.md#21-accept-signed-evidence) and confirm its run, attempt, crate
version and signature. A genuine checksum mismatch requires investigation
before downstream use. Published crate bytes are immutable.

<!-- markdownlint-disable-next-line MD033 -->
<a id="222-check-default-consumer-resolution"></a>
**Check default consumer resolution.**
Reopen the original consumer directory, restore the shell variables and function, and inspect its manifest and lock. Complete any missing setup once.
Check the registry source, exact version and supported toolchain before retrying the failed Cargo command.

<!-- markdownlint-disable-next-line MD033 -->
<a id="223-check-consumer-features"></a>
**Check consumer features.**
Inspect the consumer’s declared features and lockfile. Reuse the same registry-resolved crate and rerun the feature check.
Preserve the diagnostic for a supported configuration that fails.

<!-- markdownlint-disable-next-line MD033 -->
<a id="224-test-downstream-triangle-gluing"></a>
**Test downstream triangle gluing.**
Use the tagged test file and the same registry-resolved consumer. Preserve a reproducible failure in the release tracker.
Corrections to a published package require a new version.

[Return to 2.8](RELEASING.md#28-check-the-published-crate).

### 2.9 Complete the release

<!-- markdownlint-disable-next-line MD033 -->
<a id="225-verify-the-zenodo-record"></a>
**Verify the Zenodo record.**
If DOI resolution fails, open the [concept record](https://doi.org/10.5281/zenodo.16931097) directly.
Wait for the version-specific record. Correct a metadata mismatch and keep the tracker open.

<!-- markdownlint-disable-next-line MD033 -->
<a id="226-complete-the-release-tracker"></a>
**Complete the release tracker.**
Reopen the tracker from the release PR. Check for missing artifacts or results and return to the action that owns them.
If closure was interrupted, check its state before trying again.

<!-- markdownlint-disable-next-line MD033 -->
<a id="227-remove-the-local-release-branch"></a>
**Remove the local release branch.**
If the branch is already absent, continue to remote cleanup. If Git reports unmerged changes, compare the branch with the merged
PR and preserve outstanding work.

<!-- markdownlint-disable-next-line MD033 -->
<a id="228-remove-the-remote-release-branch"></a>
**Remove the remote release branch.**
Check `git --no-pager ls-remote origin "refs/heads/release/$TAG"`. An empty successful lookup finishes cleanup.
If the branch exists, compare it with the reviewed `PREPARATION_SHA` and the merged PR's `headRefOid`.
If any value differs or the lease fails, preserve the branch and investigate the intervening commits.
Never update the expected SHA just to retry deletion. Resume [cleanup](RELEASING.md#29-complete-the-release) only after all three agree.

[Return to 2.9](RELEASING.md#29-complete-the-release).

## Correct a candidate after acquisition

A changed measured input, harness, workload, compiler, dependency or host invalidates the comparison. Acceptance allows differences from the
acquired tree only for the two declared outputs (`README.md` and `docs/assets/bench/release-performance.csv`) and exact receipt-bound generated files.
Apply metadata corrections outside those outputs, including a `CITATION.cff` date change, before starting a fresh acquisition.
Reuse the original run for a rendering failure.

Keep the completed acquisition’s owner directory, receipts and checkpoint in place. Use the following steps for a fresh acquisition of the corrected candidate.

1. Create a sibling backup directory and record its path in the tracker.

   ```bash
   SCRATCH_BACKUP=$(mktemp -d "../delaunay-$TAG-scratch.XXXXXXXX") && printf '%s\n' "$SCRATCH_BACKUP"
   ```

2. Save the old preparation and move its completed payload and evidence together. If interrupted, check the scratch and backup directories for each file
   and finish the move into the same backup. To resume the old acquisition, restore all three files to their original paths with the old owner and checkpoint.

   ```bash
   cp -p target/bench-reports/preparation.json "$SCRATCH_BACKUP/" &&
     mv target/bench-reports/performance.run.json target/bench-reports/performance.evidence.json "$SCRATCH_BACKUP/"
   ```

3. Export a fresh absolute `RRT_RELEASE_ACQUISITION` and set `NEW_CHECKPOINT` to an unused checkpoint path below `target/bench-reports/`.
   Record both in the tracker. In [step 1.3](RELEASING.md#13-acquire-and-back-up-benchmarks),
   pass `--checkpoint "$NEW_CHECKPOINT"` to both `just performance-prepare` and `just performance-release`.
   For an interruption, use the same owner and `just performance-resume --checkpoint "$NEW_CHECKPOINT"`.

4. Back up the new acquisition. In [step 1.4](RELEASING.md#14-review-and-commit-the-candidate), preview and regenerate the README table and CSV.
   Review both against the new report before merging the correction PR.

A corrected merge commit needs its own native and benchmark acceptance.

A series change requires its own measurement declaration, explicit first release and native case inventory.
The first release reports absolute timings with intervals. A compatible successor uses the schema-6 paired schedule. [Benchmark series policy][series]

## Repeat registry visibility

For an independent visibility check from outside the checkout, set `CAPTURED_TARGET` to the original `draft/target.json` from the commit handoff.

```bash
uvx --no-config --isolated --python 3.15 --from research-repo-tools==0.3.7 \
  research-repo-tools release visibility "$TAG" \
  --repository acgetchell/delaunay --registry crates-io --package delaunay \
  --required-asset "delaunay-$TAG-criterion-baseline.tar.gz" \
  --target "$CAPTURED_TARGET" --attempts 7 --interval 10
```

Compare the reported checksum with the signed crate at [step 2.8](RELEASING.md#28-check-the-published-crate).

## Trusted Publishing setup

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
tracker before publication. Recheck live settings before making changes and
preserve newer entries. The optional **Require trusted publishing for all new
versions** setting is separate from publisher registration. See the
[original setup record](archive/tooling_adoption.md#trusted-publishing-setup)
for the initial configuration.

Validate the source with `just check-config`, `just python-check`,
`just test-python`, `just check-docs` and `just doc-check`; PR tests use simulated
providers and never upload crates. Native CI and successful approved publication
remain separate rollout evidence.

[draft-recovery]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.7/docs/PREPARING_DRAFTS.md#retry-and-recovery
[benchmark-recovery]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.7/docs/REUSING_BENCHMARKS.md#recover-a-lost-benchmark-dispatch-response
[benchmark-retries]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.7/docs/REUSING_BENCHMARKS.md#resume-a-terminal-benchmark-fetch-failure
[series]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.7/docs/REUSING_BENCHMARKS.md#starting-a-benchmark-series-after-earlier-releases
