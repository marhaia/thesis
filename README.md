# Visual Complexity Pipeline (ViCoP) — clean study snapshot

This repository is a history-free, curated snapshot of the Visual Complexity
Pipeline (ViCoP) used in the master's thesis. It contains the final
study-isolated Stage-1 reference, the complete
75-stimulus score export, the source code needed to inspect and replay the
pipeline, tests, locked dependencies, and technical provenance.

## Frozen study state

- Upstream repository: `marhaia/thesis`
- Upstream branch: `fix/study-reference-isolation-1380`
- Upstream commit: `e2c92fe7ec65df66bf18fe2a97d17a4e15b040ee`
- Upstream tree: `c024d5d0de51911db10f79cc90206b48139f403c`
- Reference: 1,380 official UEyes Train images, 460 each for desktop, mobile,
  and web, after excluding the 24 study images that originated in Train
- Study scores: 75 stimuli (72 main, 3 practice), with 19 finite float32
  features and one ViCoP score per stimulus

This snapshot is not a continuation or rewrite of the upstream Git history. It
starts with one new root commit. The upstream repository, branches, tags, and
commits remain unchanged.

## Verification status

The historical 14 October 2026 validation concluded **PASS WITH WARNINGS**. The
main collection reported 641 passed checks and one conditionally skipped
corpus-dependent check. That check passed separately with the required UEyes
files, giving effective coverage of 642 checks across two executions. The same
record reports real UMSI++ and EasyOCR inference, a filesystem-isolated replay,
and a complete 75-stimulus export.
That validation was recorded while the source tree was still an uncommitted
patch based on `9220c455...`; it is retained as historical provenance and must
not be misrepresented as an audit of this new root commit.

On 19 November 2026, the committed upstream state `e2c92fe...` was checked
again before this handoff:

- strict runtime identity: PASS (Python 3.9.6, macOS 26.7.1 arm64, 97 locked
  distributions);
- runtime and reference-pack detached SHA-256 files: PASS;
- score CSV/JSON/manifest SHA-256 verification: PASS on the original upstream
  bytes;
- targeted reference and reproducibility tests: 63 passed, 14 deprecation
  warnings;
- `pip check`: the known `grpcio 1.80.0` platform-metadata warning remains.

See [`provenance/HANDOFF.md`](provenance/HANDOFF.md) for the exact boundary,
sanitization record, excluded material, and relationship to the upstream tree.

## Repository layout

```text
stage1/       screenshot analysis, API, UI, reference norms, score export
saliency/     UMSI++ integration and saliency features
hceye/        HCEye-derived screenshot proxy features and provenance
cognitive/    element detection, OCR identity, and optional diagnostics
stage2/       deterministic, non-score-bearing scenario proxy
scripts/      model download, validation, and smoke-test utilities
tests/        unit, contract, regression, and integrity tests
provenance/   handoff record, source mapping, and release checksums
```

Historical literature drafts, planning files, VAS material, proprietary sample
screenshots, model weights, the UEyes corpus, and all participant or study raw
data are intentionally absent.

## Setup

The frozen study runtime is macOS arm64 with Python 3.9.6. For exact replay,
install the locked environment and verify it before running tests:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r stage1/environment/requirements-macos-arm64-python3.9.lock.txt
STAGE1_RUNTIME_VERIFICATION=strict python -c \
  "from stage1.reproducibility import verify_runtime_environment; print(verify_runtime_environment())"
```

For a portable development environment, `requirements.txt` and
`requirements-ci.txt` are retained. External UMSI++ and EasyOCR artifacts are
not committed. Use the download utilities in `scripts/`. Their required names,
sizes, and SHA-256 identities are pinned in the repository manifests.

```bash
python scripts/download_weights.py
python scripts/download_easyocr_models.py
```

## Run the analyser

Start the local ViCoP analyser from the repository root:

```bash
python stage1/app.py
```

Open <http://localhost:5001>. The standard interface sends the uploaded
screenshot, task label, and time-pressure label to `/api/cognitive-load`.
Optional BFI-2-S domain means remain browser-side export metadata and are not
sent to the score-producing route.

The same score-producing endpoint can be called directly:

```bash
curl -F "image=@/path/to/screenshot.png" \
  http://localhost:5001/api/cognitive-load
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the frozen-runtime boundary,
authorized-input requirements, reference rebuild, and 75-stimulus export.

## Tests

```bash
STAGE1_SOURCE_COMMIT=e2c92fe7ec65df66bf18fe2a97d17a4e15b040ee \
STAGE1_SOURCE_TREE_STATE=exported \
STAGE1_RUNTIME_VERIFICATION=metadata_only \
python -m pytest -q
```

The metadata-only mode is suitable for lightweight CI but is not a substitute
for strict release replay with the exact model bytes. The score-bearing path
fails closed when UMSI++ or EasyOCR identity and processing cannot be verified.

## Scientific boundary

ViCoP constructs an exploratory, project-specific index bounded between 0 and
100. A ViCoP score is the value assigned to an individual screenshot on this
index. The index is not a validated measure of cognitive load, observed user
performance, or participant-level behaviour. Corpus-relative references and
engineering audits support reproducibility and implementation integrity. They
do not establish construct validity.

## License

No license was present in the upstream repository. No reuse license is granted
by this snapshot. Add an explicit license only after the author has reviewed
the rights for the source code, model integrations, and retained artifacts.
