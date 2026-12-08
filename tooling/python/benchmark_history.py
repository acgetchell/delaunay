"""Read Delaunay benchmark archives from immutable published GitHub releases."""

import hashlib
import json
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from research_repo_tools.candidate_reuse import acquisition_assertion_digest, parse_candidate_policy, verify_candidate_archive
from research_repo_tools.release_assets import GitHubRelease, ReleaseTarget, download_release_asset, lookup_release, parse_release_target
from research_repo_tools.release_validation import parse_release_json

if TYPE_CHECKING:
    from pathlib import Path

    from research_repo_tools.evidence import Evidence

REPOSITORY = "acgetchell/delaunay"


@dataclass(frozen=True, slots=True)
class _Asset:
    name: str
    sha256: str


@dataclass(frozen=True, slots=True)
class _ArchiveFiles:
    policy: _Asset
    acceptance: _Asset
    archive: _Asset
    acquisition: str | None = None


def _digest(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        msg = "published asset requires a full SHA-256 digest"
        raise ValueError(msg)
    return value


def _indexed_files(index: bytes, release: GitHubRelease, target: ReleaseTarget, archive: str) -> _ArchiveFiles:
    """Authenticate the five original asset roles against the v0.8.5 publication index."""
    record = parse_release_json(index)
    if (
        not isinstance(record, dict)
        or set(record) != {"schema", "target", "acquisition", "publication", "assets"}
        or type(record["schema"]) is not int
        or record["schema"] != 1
    ):
        msg = "invalid published candidate index schema"
        raise ValueError(msg)
    if parse_release_target(json.dumps(record["target"]).encode("utf-8")) != target:
        msg = "published candidate target differs from the requested release"
        raise ValueError(msg)
    roles = record["assets"]
    if not isinstance(roles, dict) or set(roles) != {"policy", "publication", "acceptance", "archive", "attached"}:
        msg = "published candidate index requires all five asset roles"
        raise ValueError(msg)
    inventory = {name: (identifier, digest) for name, identifier, _, digest in release.assets}
    files = {}
    identifiers = set()
    for role, item in roles.items():
        if not isinstance(item, dict) or set(item) != {"name", "id", "sha256"}:
            msg = "invalid published candidate asset assertion"
            raise ValueError(msg)
        name, identifier, digest = item["name"], item["id"], _digest(item["sha256"])
        if not isinstance(name, str) or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,199}", name) is None:
            msg = "published candidate requires safe asset names"
            raise ValueError(msg)
        if type(identifier) is not int or identifier <= 0 or identifier in identifiers or inventory.get(name) not in ((identifier, digest), (identifier, None)):
            msg = "published candidate asset identity differs from its immutable index"
            raise ValueError(msg)
        identifiers.add(identifier)
        files[role] = _Asset(name, digest)
    if files["attached"] != _Asset(archive, files["archive"].sha256) or files["publication"].sha256 != _digest(record["publication"]):
        msg = "published archive or publication receipt differs from its original digest"
        raise ValueError(msg)
    return _ArchiveFiles(files["policy"], files["acceptance"], files["attached"], _digest(record["acquisition"]))


def _staged_files(release: GitHubRelease, archive: str) -> _ArchiveFiles:
    """Select the canonical RRT staged files from the original immutable inventory."""
    assets = {name: (identifier, digest) for name, identifier, _, digest in release.assets}
    expected = {"policy.json", "acceptance.json", archive, f"delaunay-{release.tag.removeprefix('v')}.crate"}
    states = dict(release.asset_states)
    if set(assets) != expected or any(states.get(identifier) != "uploaded" for identifier, _ in assets.values()):
        msg = "published benchmark requires the original four uploaded RRT assets"
        raise ValueError(msg)
    files = {name: _Asset(name, _digest(digest)) for name, (_, digest) in assets.items()}
    return _ArchiveFiles(files["policy.json"], files["acceptance.json"], files[archive])


def _archive_snapshot(release: GitHubRelease) -> GitHubRelease:
    """Normalize editable release notes and asset listing order for comparison."""
    return replace(
        release,
        body=None,
        assets=tuple(sorted(release.assets, key=lambda asset: asset[1])),
        asset_states=tuple(sorted(release.asset_states)),
    )


def read_published_archive(root: Path, tag: str, commit: str, archive: Path, directory: Path) -> Evidence:
    """Check historical measurements against their published policy, acceptance, and release identity."""
    release = lookup_release(root, REPOSITORY, tag)
    if release.draft or release.prerelease or not release.immutable or release.title != tag:
        msg = "benchmark history requires an immutable stable release titled with its tag"
        raise ValueError(msg)
    target = ReleaseTarget(REPOSITORY, tag, release.identifier, commit, tag)
    archive_name = f"delaunay-{tag}-criterion-baseline.tar.gz"
    index = f"delaunay-{tag}-candidate.json"
    if any(name == index for name, *_ in release.assets):
        path = directory / "candidate.json"
        download_release_asset(root, REPOSITORY, tag, index, path)
        files = _indexed_files(path.read_bytes(), release, target, archive_name)
    else:
        files = _staged_files(release, archive_name)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != files.archive.sha256:
            msg = "downloaded benchmark archive differs from the published digest"
            raise ValueError(msg)
    for filename, asset in (("policy.json", files.policy), ("acceptance.json", files.acceptance)):
        download_release_asset(root, REPOSITORY, tag, asset.name, directory / filename, expected_sha256=asset.sha256)
    policy = parse_candidate_policy((directory / "policy.json").read_bytes())
    if files.acquisition is not None and acquisition_assertion_digest(policy) != files.acquisition:
        msg = "published policy differs from the original acquisition assertion"
        raise ValueError(msg)
    evidence = verify_candidate_archive(archive, policy, (directory / "acceptance.json").read_bytes(), target=target)
    current = lookup_release(root, REPOSITORY, tag)
    if _archive_snapshot(current) != _archive_snapshot(release):
        msg = "immutable release changed during archive inspection"
        raise ValueError(msg)
    return evidence
