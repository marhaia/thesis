# History-free handoff and provenance

## Source identity

The clean snapshot was derived only from the clean worktree at upstream commit
`e2c92fe7ec65df66bf18fe2a97d17a4e15b040ee` on
`fix/study-reference-isolation-1380`. Its Git tree is
`c024d5d0de51911db10f79cc90206b48139f403c`. On 19 November 2026 the local
branch was `+0/-0` relative to its upstream branch, and GitHub exposed the same
branch head. GitHub `main` remained at `9220c45597f58075164839b0458966d9b554d204`.

The old repository was inspected read-only and was not merged, retagged,
force-pushed, or otherwise changed. The clean snapshot does not contain its
`.git` directory or any prior commit object.

## Three states that must not be conflated

1. **Historical 1,404 reference:** preserved only as reference-provenance data
   under `stage1/data/results/historical_train1404/`.
2. **Historical validation run:** the 14 October 2026 audit says PASS WITH
   WARNINGS, but records a dirty source patch based on `9220c455...`. The patch
   and untracked-artifact hashes remain useful historical evidence; the report
   is not an audit of this new root commit.
3. **Frozen study snapshot:** upstream commit `e2c92fe...`, currently clean and
   rechecked with strict runtime verification plus targeted tests. This is the
   source boundary for the new repository.

Any future change after the root commit is unverified until its own tests and
provenance are recorded.

## Sanitization

Files retained from upstream are mapped in `source_to_release.tsv`. Each row
contains the upstream Git blob SHA-1, the release SHA-256, and whether the bytes
are identical or were sanitized/updated.

Sanitization is deliberately narrow:

- absolute developer-machine paths were replaced with neutral external-input
  or historical-worktree placeholders;
- the institutional user identifier was removed from documentation;
- the active auxiliary-saliency test uses the small generated `test_hmi.png`
  fixture instead of a proprietary application screenshot;
- checksum files for sanitized score artifacts were regenerated; original
  upstream hashes remain recorded in `release_manifest.json`.

Numerical score rows, reference norms, source code semantics, model/checkpoint
identities, statistical conventions, and the 75-stimulus split were not
recomputed or altered by sanitization.

## Explicitly excluded

- the 3.9 GB `ViCoP_transfer_2026-10-14/` participant/raw-study transfer;
- interview transcripts, consent/demographic/personality files, gaze streams,
  participant notes, and any other participant-level data;
- `Literature/`, `VAS/`, `planning/`, `Audit/`, and `User Study/` legacy or
  thesis-working material;
- large or potentially unlicensed sample screenshots and generated overlays;
- UMSI++, EasyOCR, and other large external model bytes;
- the UEyes image corpus and stimulus ZIP;
- experimental drafts and presentation binaries unrelated to replay.

External artifacts are referenced only by expected identity. They must be
obtained under their own terms and verified before score-bearing inference.

## Publication boundary

The proposed GitHub repository name is `vicop-thesis-final`; privacy-preserving
default visibility is **Private**. No GitHub repository has been created and no
commit has been pushed. Publication requires an explicit owner/name and
visibility decision.
