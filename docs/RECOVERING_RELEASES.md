# Recovering an unfinished Delaunay release

Find the last completed [release step](RELEASING.md#contents). Restore the original checkout, `TAG`, acquisition owner and release commit before resuming.
Use the recorded release ID, workflow run and attempt when a remote action may already have succeeded.
For the default owner, return to the same checkout and its sibling `release-handoffs/` directory. For a custom acquisition,
set `RRT_RELEASE_ACQUISITION` to its original absolute path. Run `just release-status` from the release commit to locate the handoff.

- [Preparing the release PR](#preparing-the-release-pr)
- [Publishing after merge](#publishing-after-merge)
- [Correcting a candidate after acquisition](#correct-a-candidate-after-acquisition)
- [Repeating the registry visibility check](#repeat-registry-visibility)

## Preparing the release PR

### 1.1 Prepare the environment

Restore the pinned tools using the [development setup](dev/commands.md#justfile-usage). In a new shell, set `TAG` to the original version.
Check the remote and authenticated account before resuming.

[Return to step 1.1](RELEASING.md#11-prepare-the-environment).

### 1.2 Land dependency maintenance

If `just update` stopped, inspect its completed changes and finish them in the maintenance PR. If it ran during release preparation,
preserve the diff and the original acquisition. Reconcile changed inputs before measuring or reusing results.

[Return to step 1.2](RELEASING.md#12-land-dependency-maintenance).

### 1.3 Create the release branch

If the branch exists, inspect `git --no-pager log -1 "release/$TAG"` and its diff against `origin/main`. Resume the matching
branch after checking its worktree.

[Return to step 1.3](RELEASING.md#13-create-the-release-branch).

### 1.4 Update release metadata

Inspect the diff and any rollback diagnostics. If retrying on a later UTC day, pass `--date YYYY-MM-DD` with the original declared date.
For an intentional date change, regenerate the changelog before acquisition.

[Return to step 1.4](RELEASING.md#14-update-release-metadata).

### 1.5 Generate the changelog

Use `just changelog-preview --tag "$TAG"` to inspect the proposed notes. Correct the metadata or generation inputs, then regenerate the notes and archives.

[Return to step 1.5](RELEASING.md#15-generate-the-changelog).

### 1.6 Check the release version and date

Compare `Cargo.toml`, `CITATION.cff` and the generated heading. Return to [step 1.4](RELEASING.md#14-update-release-metadata)
for a metadata correction or [step 1.5](RELEASING.md#15-generate-the-changelog) to regenerate notes.

[Return to step 1.6](RELEASING.md#16-check-the-release-version-and-date).

### 1.7 Build dependency receipts

Restore the release checkout, interpreter and locked environment. Rebuild receipts after changes to `pyproject.toml`, `uv.lock`
or `dependency-sources.toml`.

[Return to step 1.7](RELEASING.md#17-build-dependency-receipts).

### 1.8 Verify dependency provenance

Refresh stale or missing receipts at [step 1.7](RELEASING.md#17-build-dependency-receipts). Investigate a changed registry
source or digest before using it for measurement.

[Return to step 1.8](RELEASING.md#18-verify-dependency-provenance).

### 1.9 Prepare the benchmark comparison

Check the release history, locally available tags and `target/bench-reports/preparation.json`. If acquisition has begun,
inspect its checkpoint before repeating preparation.

[Return to step 1.9](RELEASING.md#19-prepare-the-benchmark-comparison).

### 1.10 Acquire release benchmarks

Inspect `target/bench-reports/release-checkpoint` on the acquiring machine. Resume a partial acquisition with `just performance-resume`.
If the original payload and envelope are complete but retention stopped, run `just performance-capture`. For an interrupted report promotion,
use `just performance-promote` against the same outputs. See [benchmark corrections](#correct-a-candidate-after-acquisition).

[Return to step 1.10](RELEASING.md#110-acquire-release-benchmarks).

### 1.11 Back up the acquisition

Restore the external acquisition directory from the trusted backup. Compare its preparation, acquisition and publication digests with the records
from the original acquiring machine before using them.

[Return to step 1.11](RELEASING.md#111-back-up-the-acquisition).

### 1.12 Preview the README snapshot

If rows or identities disagree, inspect the retained run, consumer TOML and report. Recover incomplete promotion at
[step 1.10](RELEASING.md#110-acquire-release-benchmarks).

[Return to step 1.12](RELEASING.md#112-preview-the-readme-snapshot).

### 1.13 Publish the README snapshot

Preserve any rollback paths. Recheck the preview and repeat publication against the same owner. If a measured input changed, follow
[benchmark corrections](#correct-a-candidate-after-acquisition).

[Return to step 1.13](RELEASING.md#113-publish-the-readme-snapshot).

### 1.14 Dry-run the Cargo package

Read the Cargo metadata or packaging diagnostic. Fix source or packaged documentation before proceeding and reconcile any post-acquisition change.

[Return to step 1.14](RELEASING.md#114-dry-run-the-cargo-package).

### 1.15 Inspect the candidate files

Compare every path with the intended release outputs. Preserve unrelated work and resolve unexpected paths before staging or sending the diff for review.

[Return to step 1.15](RELEASING.md#115-inspect-the-candidate-files).

### 1.16 Stage the release artifacts

If staging stopped or selected an unintended path, inspect `git --no-pager status --short`. Adjust the index by path,
preserving working files, and repeat the staged review.

[Return to step 1.16](RELEASING.md#116-stage-the-release-artifacts).

### 1.17 Review the staged diff

Correct an omission at [step 1.16](RELEASING.md#116-stage-the-release-artifacts). For a content mismatch, correct the source or
regenerate its output, then stage and inspect the complete diff again.

[Return to step 1.17](RELEASING.md#117-review-the-staged-diff).

### 1.18 Commit the reviewed candidate

If the result is uncertain, use `git --no-pager show --stat HEAD` and `git --no-pager status --short` to determine whether the
reviewed commit already exists.
If it does, continue to preflight. Otherwise recheck the index before committing.

[Return to step 1.18](RELEASING.md#118-commit-the-reviewed-candidate).

### 1.19 Verify benchmark evidence

Restore the original owner and clean commit. Use [benchmark corrections](#correct-a-candidate-after-acquisition) for a source,
harness, workload or receipt mismatch.

[Return to step 1.19](RELEASING.md#119-verify-benchmark-evidence).

### 1.20 Run the security checks

Inspect the failing scanner and report. Fix a confirmed issue, reconcile any measured input change, and refresh all push gates on the final candidate.

[Return to step 1.20](RELEASING.md#120-run-the-security-checks).

### 1.21 Run local CI

Use the failing recipe in [development commands](dev/commands.md) to diagnose the failure. After a correction, repeat the
affected candidate steps and run full CI.

[Return to step 1.21](RELEASING.md#121-run-local-ci).

### 1.22 Review the outgoing changes

If the base is stale, refresh `origin/main` and review the final diff. Resolve unexpected skipped files or valid findings, then refresh the gates.
An incomplete review blocks the push. If CodeRabbit requests paid consent, follow the [local review policy](dev/commands.md#local-coderabbit-review).

[Return to step 1.22](RELEASING.md#122-review-the-outgoing-changes).

### 1.23 Push the release branch

Compare `git --no-pager rev-parse HEAD` with `git --no-pager ls-remote origin "refs/heads/release/$TAG"`.
Continue with the PR if they match. If the remote differs, reconcile it before pushing.

[Return to step 1.23](RELEASING.md#123-push-the-release-branch).

### 1.24 Open the release PR

Use `gh pr list --repo acgetchell/delaunay --state all --head "release/$TAG"` to find an existing PR before creating one.

[Return to step 1.24](RELEASING.md#124-open-the-release-pr).

### 1.25 Merge the release PR

Inspect the existing PR’s state, head and merge commit. Resolve pending checks on the reviewed branch. For a corrected candidate, follow
[benchmark corrections](#correct-a-candidate-after-acquisition).

[Return to step 1.25](RELEASING.md#125-merge-the-release-pr).

## Publishing after merge

### 2.1 Check out the merge commit

If `main` has advanced, confirm the PR merge SHA belongs to `origin/main`, then use `git switch --detach "$RELEASE_COMMIT"` from a clean tree.
Preserve local edits before switching.

[Return to step 2.1](RELEASING.md#21-check-out-the-merge-commit).

### 2.2 Wait for CI on the merge commit

For an incomplete or failed original run, rerun all its jobs within GitHub’s 30-day window. A manual CI dispatch cannot supply main-push evidence.
If no eligible run can be recovered, land a new reviewed commit before tagging. See
[exact-commit validation](dev/ci_validation.md#exact-commit-release-boundary).

[Return to step 2.2](RELEASING.md#22-wait-for-ci-on-the-merge-commit).

### 2.3 Accept the signed evidence

Inspect the original main-push run and signed artifact at [step 2.2](RELEASING.md#22-wait-for-ci-on-the-merge-commit).
Use `just release-status` to locate the commit handoff. Restore the accepted selection if it already exists and repeat `just release-evidence`.
A conflicting selection requires reconciliation with the original signed evidence.

[Return to step 2.3](RELEASING.md#23-accept-the-signed-evidence).

### 2.4 Back up the accepted evidence

Restore the complete commit directory. Check `evidence/selection.json`, its ZIPs and `evidence/acceptance.json` against the original
run and artifact digests. Check the candidate `acceptance.json` in the parent directory against that selection.

[Return to step 2.4](RELEASING.md#24-back-up-the-accepted-evidence).

### 2.5 Create the annotated tag

Inspect `git --no-pager cat-file -t "refs/tags/$TAG"` and `git --no-pager rev-parse "refs/tags/$TAG^{}"`. An existing annotated
tag must resolve to the accepted SHA.
If the metadata preflight fails, apply the fix, including any `CITATION.cff` change, on a correction branch.
Follow [corrections after acquisition](#correct-a-candidate-after-acquisition) before merging the correction PR, then repeat steps 2.1–2.4 for its merge commit.
Use `just tag-preview "$TAG" --commit "$RELEASE_COMMIT"` to verify that commit before creating the tag.
If evidence or the tag conflicts, reconcile it before pushing.

[Return to step 2.5](RELEASING.md#25-create-the-annotated-tag).

### 2.6 Push the annotated tag

Use `git --no-pager ls-remote origin "refs/tags/$TAG" "refs/tags/$TAG^{}"`. Compare both the tag object and peeled commit with the local tag.
If both match, continue to draft preparation. Retry only after a successful lookup confirms absence.

[Return to step 2.6](RELEASING.md#26-push-the-annotated-tag).

### 2.7 Wait for draft preparation

Set `WRITER_RUN_ID` to the original tag-push run from [step 2.7](RELEASING.md#27-wait-for-draft-preparation).
Inspect attempt one and record its job conclusions and artifact IDs before another attempt changes the run history.

```bash
gh run view "$WRITER_RUN_ID" --repo acgetchell/delaunay --attempt 1 --json jobs,url
gh api --paginate "repos/acgetchell/delaunay/actions/runs/$WRITER_RUN_ID/artifacts" \
  --jq '.artifacts[] | [.id, .name, .digest, .expired] | @tsv'
```

If `verify` succeeded and `prepare` stopped before creating a draft or reserving its journal, preserve the
`release-runtime-<run>-1` and `draft-handoff-<run>-1` artifacts and the writer log. Hold staging and give those records,
the tag and commit to the RRT maintainer. RRT v0.3.6 permits fresh draft state only in the original run’s first attempt.

If the writer may have created a draft, preserve the complete `draft-state` journal and inspect the release and provider history independently.
With the original release ID and journal, follow [RRT’s authenticated recovery procedure][draft-recovery].
If there is a pending journal and no matching draft, preserve the pending intent for maintainer reconciliation.

[Return to step 2.7](RELEASING.md#27-wait-for-draft-preparation).

### 2.8 Stage the crate and benchmark assets

Retry `just release-stage` from the same clean checkout and handoff. RRT uses `staging.json` to resume uploads against the original asset IDs.
If the original writer failed after creating the draft, independently confirm its run ID and numeric release ID, then use
`just release-stage --recover-draft "$WRITER_RUN_ID" "$RELEASE_ID"`. Preserve the original draft receipt and journal.
A conflicting digest or release ID needs reconciliation before proceeding. [RRT draft recovery][draft-recovery]

[Return to step 2.8](RELEASING.md#28-stage-the-crate-and-benchmark-assets).

### 2.9 Dispatch benchmark verification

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

[Return to step 2.9](RELEASING.md#29-dispatch-benchmark-verification).

### 2.10 Wait for benchmark verification

Reopen the original run via [step 2.9](RELEASING.md#29-dispatch-benchmark-verification). RRT retries transient asset reads within that attempt,
including during the final `confirm-draft` check.
If the attempt finishes with a failure, hold publication and preserve the draft, asset IDs, `transfer.json`, dispatch receipt and failing job log.
In RRT v0.3.6, `--recover-run` restores a lost dispatch receipt. Approval requires the original run to have succeeded on attempt one.
Keep the acquisition and the dispatch journal intact. Recovery after an infrastructure failure during retrieval or verification
is tracked in [RRT #351](https://github.com/acgetchell/research-repo-tools/issues/351).

[Return to step 2.10](RELEASING.md#210-wait-for-benchmark-verification).

### 2.11 Inspect the staged draft

Check the exact ID from `draft/target.json` against the current inventory.

```bash
gh api --paginate "repos/acgetchell/delaunay/releases/$RELEASE_ID/assets" \
  --jq '.[] | [.id, .name, .state, .size, .digest] | @tsv'
```

Reconcile missing or changed assets against the original [staging journal](#28-stage-the-crate-and-benchmark-assets) and transfer.
Review notes and title against the changelog and original receipt.

[Return to step 2.11](RELEASING.md#211-inspect-the-staged-draft).

### 2.12 Record the draft review

Confirm the original verification at [step 2.10](RELEASING.md#210-wait-for-benchmark-verification). Inspect the live draft and its receipts again
at [step 2.11](RELEASING.md#211-inspect-the-staged-draft). Record the review once the transfer, notes and asset IDs agree.
For a draft recovered at [step 2.8](#28-stage-the-crate-and-benchmark-assets), use
`just release-review "$TAG" --recover-draft "$WRITER_RUN_ID" "$RELEASE_ID"` with the same IDs.

[Return to step 2.12](RELEASING.md#212-record-the-draft-review).

### 2.13 Publish the GitHub release

After a lost publication response, read the original release by numeric ID before issuing another write.

```bash
gh api "repos/acgetchell/delaunay/releases/$RELEASE_ID" \
  --jq '{id, tag_name, name, body, draft, prerelease, immutable, assets: [.assets[] | {id, name, state, size, digest}]}'
```

For a mutable draft, return to [draft inspection](RELEASING.md#211-inspect-the-staged-draft) and reconcile the review before retrying.
If the writer required draft recovery at [step 2.8](#28-stage-the-crate-and-benchmark-assets), pass the same IDs to
`just release-publish "$TAG" --recover-draft "$WRITER_RUN_ID" "$RELEASE_ID"` when retrying a reviewed draft.
For a matching immutable release, continue to [published-event verification](RELEASING.md#214-verify-the-immutable-github-release).
Preserve `transfer.json` and the reviewed digests if the inventory or release ID differs.

[Return to step 2.13](RELEASING.md#213-publish-the-github-release).

### 2.14 Verify the immutable GitHub release

Check the original `verify-release.yml` run and its `published-release-RUN_ID-1` artifact. A missing receipt can be recovered when attempt one failed
during setup, both verification and receipt upload were skipped, and no receipt artifact exists. Preserve the original run ID and logs.
On a host matching the signed package producer, restore the handoff and compare Cargo and verbose rustc versions against `archive.tools`
in `validation.json`. With `PUBLISHED_EVENT_RUN` set to the original run ID, reproduce the crate in an empty target outside the checkout.

```bash
TARGET_DIR=$(mktemp -d) &&
  uv run --locked --no-sync --group dev research-repo-tools toolchain run --tool cargo -- \
    cargo package --locked --no-verify --package delaunay --target-dir "$TARGET_DIR" &&
  just release-recover-event "$TAG" --run-id "$PUBLISHED_EVENT_RUN" --target-dir "$TARGET_DIR"
```

Preserve `recovered-event.json` in the commit handoff.

After successful verification, the job retries a failed upload once in the same attempt using the original name and bytes.
If neither upload reports success, it checks the stored receipt against the verified file. If retention still fails,
inspect the original attempt and its artifacts. Keep the run ID, release ID, tag, commit,
logs and signed handoff. Record the artifact ID and digest if an upload appeared despite the failure.

```bash
gh run view "$PUBLISHED_EVENT_RUN" --repo acgetchell/delaunay --attempt 1
gh api --paginate "repos/acgetchell/delaunay/actions/runs/$PUBLISHED_EVENT_RUN/artifacts" \
  --jq '.artifacts[] | [.id, .name, .digest, .expired] | @tsv'
```

Hold crates.io dispatch if the original attempt verified the release but ended without a usable receipt. Give the RRT maintainer the retained
records. Authenticated recovery for this case is tracked in [RRT #352](https://github.com/acgetchell/research-repo-tools/issues/352).
RRT v0.3.6 accepts a successful first attempt with its original receipt, or a
[setup failure before verification and retention](https://github.com/acgetchell/research-repo-tools/issues/317). A rerun advances the recorded attempt.

[Return to step 2.14](RELEASING.md#214-verify-the-immutable-github-release).

### 2.15 Confirm Trusted Publishing

Compare live settings with the [reviewed account configuration](RELEASING.md#configure-trusted-publishing-before-the-next-release).
Have the crate owner correct a missing or mismatched registration before dispatch.

[Return to step 2.15](RELEASING.md#215-confirm-trusted-publishing).

### 2.16 Dispatch publication to crates.io

After an uncertain response, inspect the original dispatch history for the tag and commit.

```bash
gh run list --repo acgetchell/delaunay --workflow publish-crates.yml --event workflow_dispatch --branch "$TAG" \
  --commit "$RELEASE_COMMIT" --json databaseId,attempt,status,conclusion,url
```

Restore `dispatch.json` and the reviewed transfer from the commit handoff. Run `just release-upload "$TAG"` to reopen the active deployment.
RRT uses the attempt-one `registry-dispatch-<run>-1` input artifact to recover a lost response. If multiple runs or conflicting inputs
prevent a match, reconcile the history before approving.

[Return to step 2.16](RELEASING.md#216-dispatch-publication-to-cratesio).

### 2.17 Verify the deployment request

Inspect the failed `verify` job and restore its prerequisite. If verification failed and `publish` was skipped on every attempt,
`just release-upload "$TAG" "$FAILED_RUN_ID"` checks registry absence and the complete history before dispatching a replacement.
Use the latest failed dispatch ID. Keep the original signed crate, acceptance, handoff and published assets.

If `verify` timed out or was cancelled before the publisher started, inspect the jobs for each attempt of that dispatch.
Set `ATTEMPT` to the attempt number you are inspecting.

```bash
gh api --paginate "repos/acgetchell/delaunay/actions/runs/$FAILED_RUN_ID/attempts/$ATTEMPT/jobs" \
  --jq '.jobs[] | [.name, .conclusion, .html_url] | @tsv'
uv run --locked --no-sync --group dev research-repo-tools release registry "$TAG" --expect absent
```

Record the job URLs and conclusions alongside the original dispatch receipt. If the version is visible, continue to
[step 2.20](RELEASING.md#220-verify-registry-availability). If it is absent and every `publish` job was skipped, hold publication
and give the RRT maintainer the dispatch and attempt IDs for recovery. RRT v0.3.6 requires a `failure` conclusion for replacement dispatch.
Same-run recovery requires a publisher that previously started after successful verification.

[Return to step 2.17](RELEASING.md#217-verify-the-deployment-request).

### 2.18 Approve the crates.io deployment

Use `just release-upload "$TAG"` to reopen a pending deployment. Check the run and attempt before approving.
If approval already started the publisher, continue to [step 2.19](RELEASING.md#219-wait-for-the-crate-upload).

[Return to step 2.18](RELEASING.md#218-approve-the-cratesio-deployment).

### 2.19 Wait for the crate upload

Inspect the original `publish` job and exact crates.io version. If the version is visible,
proceed to [registry verification](RELEASING.md#220-verify-registry-availability).
For a stopped publisher, set `REGISTRY_RUN_ID` to the `databaseId` of the original **Publish to crates.io** run for this tag and commit
from the [step 2.16 dispatch history](#216-dispatch-publication-to-cratesio). Verify the version is absent, then rerun all jobs of that
deployment so verification and approval belong to the same attempt.

```bash
uv run --locked --no-sync --group dev research-repo-tools release registry "$TAG" --expect absent &&
  gh run rerun "$REGISTRY_RUN_ID" --repo acgetchell/delaunay
```

[Return to step 2.19](RELEASING.md#219-wait-for-the-crate-upload).

### 2.20 Verify registry availability

Restore the commit handoff and repeat `just release-verify "$TAG"`. Inspect the [registry visibility](#repeat-registry-visibility)
diagnostics before deciding whether an upload stopped or the registry is still serving an older response.

[Return to step 2.20](RELEASING.md#220-verify-registry-availability).

### 2.21 Compare the crate checksum

Reopen the artifact selected in [step 2.3](RELEASING.md#23-accept-the-signed-evidence) and confirm its run, attempt, crate
version and signature. A genuine checksum mismatch requires investigation
before downstream use. Published crate bytes are immutable.

[Return to step 2.21](RELEASING.md#221-compare-the-crate-checksum).

### 2.22 Check default consumer resolution

Reopen the original consumer directory, restore the shell variables and function, and inspect its manifest and lock. Complete any missing setup once.
Check the registry source, exact version and supported toolchain before retrying the failed Cargo command.

[Return to step 2.22](RELEASING.md#222-check-default-consumer-resolution).

### 2.23 Check consumer features

Inspect the consumer’s declared features and lockfile. Reuse the same registry-resolved crate and rerun the feature check.
Preserve the diagnostic for a supported configuration that fails.

[Return to step 2.23](RELEASING.md#223-check-consumer-features).

### 2.24 Test downstream triangle gluing

Use the tagged test file and the same registry-resolved consumer. Preserve a reproducible failure in the release tracker.
Corrections to a published package require a new version.

[Return to step 2.24](RELEASING.md#224-test-downstream-triangle-gluing).

### 2.25 Verify the Zenodo record

If archiving is pending, return to the concept DOI and wait for the version-specific record. Correct a metadata mismatch and keep the tracker open.

[Return to step 2.25](RELEASING.md#225-verify-the-zenodo-record).

### 2.26 Complete the release tracker

Check the tracker for missing artifacts or results and return to the step that owns them. The v0.8.5 rollout evidence belongs to
[release tracker #696][tracker].

[Return to step 2.26](RELEASING.md#226-complete-the-release-tracker).

### 2.27 Remove the local release branch

If the branch is already absent, continue to remote cleanup. If Git reports unmerged changes, compare the branch with the merged
PR and preserve outstanding work.

[Return to step 2.27](RELEASING.md#227-remove-the-local-release-branch).

### 2.28 Remove the remote release branch

Check `git --no-pager ls-remote origin "refs/heads/release/$TAG"`. An empty successful lookup finishes cleanup.
If a branch still exists, compare its head with the merged PR before deleting it.

[Return to step 2.28](RELEASING.md#228-remove-the-remote-release-branch).

## Correct a candidate after acquisition

A changed measured input, harness, workload, compiler, dependency or host invalidates the comparison. Step 2.3 allows differences from the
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
   Record both in the tracker. At [step 1.9](RELEASING.md#19-prepare-the-benchmark-comparison), run `just performance-prepare --checkpoint "$NEW_CHECKPOINT"`.
   At [step 1.10](RELEASING.md#110-acquire-release-benchmarks), run `just performance-release --checkpoint "$NEW_CHECKPOINT"`.
   For an interruption, use the same owner and `just performance-resume --checkpoint "$NEW_CHECKPOINT"`.

4. Repeat [step 1.12](RELEASING.md#112-preview-the-readme-snapshot) to preview the README snapshot from the new retained run.

5. Repeat [step 1.13](RELEASING.md#113-publish-the-readme-snapshot) to regenerate the README table and CSV from that run.

6. Before merging the correction PR, review its `README.md` benchmark table and `docs/assets/bench/release-performance.csv` against the new run’s report.

A corrected merge commit needs its own native and benchmark acceptance.

A series change requires its own measurement declaration, explicit first release and native case inventory.
The first release reports absolute timings with intervals. A compatible successor uses the schema-6 paired schedule. [Benchmark series policy][series]

## Repeat registry visibility

For an independent visibility check from outside the checkout, set `CAPTURED_TARGET` to the original `draft/target.json` from the commit handoff.

```bash
uvx --no-config --isolated --python 3.15 --from research-repo-tools==0.3.6 \
  research-repo-tools release visibility "$TAG" \
  --repository acgetchell/delaunay --registry crates-io --package delaunay \
  --required-asset "delaunay-$TAG-criterion-baseline.tar.gz" \
  --target "$CAPTURED_TARGET" --attempts 7 --interval 10
```

Compare the reported checksum with the signed crate at [step 2.21](RELEASING.md#221-compare-the-crate-checksum).

[draft-recovery]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.6/docs/PREPARING_DRAFTS.md#retry-and-recovery
[benchmark-recovery]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.6/docs/REUSING_BENCHMARKS.md#recover-a-lost-benchmark-dispatch-response
[series]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.6/docs/REUSING_BENCHMARKS.md#starting-a-benchmark-series-after-earlier-releases
[tracker]: https://github.com/acgetchell/delaunay/issues/696
