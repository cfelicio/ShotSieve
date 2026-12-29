# Changelog

All notable changes to this project will be documented in this file.

## [0.5.7] - 2026-12-29

### Fixed

- Normalized distribution names when checking frozen learned-IQA sidecar
  installation results so non-1 `pyiqa` pip exit codes surface verbatim and
  `pyiqa` is excluded from secondary optional-dependency warnings.
- Rejected booleans, non-finite floats (`nan`, `inf`, `-inf`), and invalid
  numeric strings with HTTP `400` across optional review/selection filter
  payloads.
- Logged warnings instead of silently ignoring failures during post-scan
  catalog pair reconciliation and companion RAW score mirroring.
- Synchronized multi-RAW companion metadata transitively in
  `reconcile_catalog_pairs` regardless of `files.id` order without queuing
  duplicate primary inserts.

### Performance

- Batched companion `path_key` lookups, `file_pairs` inserts, and metadata
  mirroring in `reconcile_catalog_pairs` to eliminate N+1 SQL round-trips
  after scans.

### Security

- Raised the `[build-system]` `setuptools` floor to `>=84.1.0`
  (`GHSA-xmj3-9gf7-h52w`).
- Added a blocking `dependency-audit` (`pip-audit`) job to `.github/workflows/ci.yml`
  covering installed core/test dependencies and pinned release constraints with
  explicit dated ignores for documented accepted or upstream-blocked
  advisories.

### Changed

- Pruned obsolete `web_routes.py` monkeypatch adapter indirection, unused
  `_scan_runner` aliases, circular lazy imports between `web_route_files.py`
  and `web_route_jobs.py`, and unused `learned_iqa.py` facade re-exports.
- Refactored embedded pip sidecar installation, `export_files` destination and
  pair-target helpers, desktop import diagnostics, and shared path-containment
  checks, and derived the sidecar download `User-Agent` from package version.

## [0.5.6] - 2026-12-24

### Fixed

- Unlinked diverged `file_pairs` rows when a `mode="move"`, `pair_mode="both"`
  export is cancelled mid-pair via `cancel_check` or `progress_callback`, so
  later deletion of the unmoved companion cannot affect the moved file.
- Improved paired-ID ordering in `get_all_paired_file_ids` from O(n²) to
  O(n log n) and batched `file_pairs` queries in `export_files` for `raw_only`
  and `rendered_only` modes.
- Served 0-byte media GET requests without a `Range` header as `200 OK`
  (`Content-Length: 0`) while keeping `416 Requested Range Not Satisfiable`
  when a `Range` header is supplied.
- Included `.raw` and `.hif` extensions in the Settings System Info format
  display.

### Security

- Enforced HTTPS/local-only URI schemes for bootstrap manifests and required
  `https://` for runtime asset, split-part, and GitHub release asset URLs.
- Restricted GitHub bearer token forwarding in `open_url` to HTTPS allowlisted
  GitHub hosts (default port 443, no userinfo), blocked non-HTTPS redirects,
  and stripped `Authorization` on off-allowlist redirects.
- Removed `--trusted-host download.pytorch.org` TLS verification bypasses from
  sidecar installs, Windows build scripts, and CI/release workflows.
- Scoped `contents: write` and `actions: write` permissions in `release.yml`
  solely to the `publish-release` job.

### Changed

- Retired unused synchronous mutation routes (`POST /api/files/delete`,
  `POST /api/files/export`, `POST /api/cache/clear`) in favor of the async
  `/start` routes used by the UI, and removed unused `pair_mode="none"`.
- Pruned orphaned internal helpers, dead compatibility shims, and unused
  `fastapi`/`uvicorn`/`jinja2` entries from `shotsieve.spec`.
- Updated architecture, API, and configuration documentation to match current
  module ownership, companion metadata, and default decode limits.

## [0.5.5] - 2026-12-08

### Changed

- Increased the default safe source decode budget from `64` MP (`64,000,000`
  pixels) to `200` MP (`200,000,000` pixels) so modern 64/108/200 MP smartphone
  originals and high-resolution camera captures score and generate previews
  without hitting the default decode limit (while preserving the adjustable
  `1`–`256` MP setting and automatically upgrading uncustomized `64` MP browser
  UI defaults).

## [0.5.4] - 2026-12-02

### Fixed

- Dropped stale cached `files_total_hint` denominators once streaming discovery
  exceeds the prior cached count in `scan_root`, and guarded
  `scanProgressMessage` so larger scans display `<N> processed` instead of a
  stale `<N>/<old_total> (0%)` readout.

## [0.5.3] - 2026-12-01

### Fixed

- Preserved RAW+JPEG companions when *"Group RAW+JPEG/HEIF pairs"* is disabled
  (`group_pairs=false`) during single/batch review updates and file deletions,
  and deduplicated paired IDs across 500-file bulk delete/export batches.
- Unlinked stale `file_pairs` rows during partial-pair moves (`raw_only`,
  `rendered_only`, `none`) or diverged directory moves so deleting the remaining
  source file cannot affect the moved file.
- Prevented duplicate review rows and dropped RAW companions when one JPEG has
  multiple RAW companions (e.g. `.CR3` + `.DNG`), made the `RAW` format filter
  match paired cards under `group_pairs=true`, and mirrored existing scores and
  review state when late-added pair members are reconciled.
- Filtered unrelated process-wide warnings (such as `ResourceWarning` and
  `DeprecationWarning`) out of `open_image_with_warnings` so healthy photos are
  not falsely marked with `last_error` issues.
- Replaced `os.kill(pid, 0)` with Windows `OpenProcess`/`GetExitCodeProcess`
  liveness probes for sidecar install locks and model preparation recovery.
- Disabled Windows `SO_REUSEADDR` port hijacking on the local HTTP server and
  surfaced an actionable error when another instance already owns the port.
- Rejected insecure `http://` bootstrap manifest URLs and broadened mid-stream
  download error cleanup/local fallback in `bootstrap_assets.py`.
- Fixed `#group-pairs-toggle` duplicate `change` listener stacking, mobile
  `Review` horizontal overflow with long library paths, export dialog
  double-submit/error classification, and added a clear *"Photos scanned, not
  yet analyzed"* Review empty state.
- Enforced strict exit-code propagation on Windows CI/release workflow steps
  and raised the `Pillow` dependency floor to `>=13.0.0`.

## [0.5.2] - 2026-11-14

### Added

- Interactive photo magnification and pan-and-zoom in the review Lightbox modal:
  click to zoom up to 250% centered on cursor or tap to fit, mouse wheel to zoom
  smoothly up to 500%, click-and-drag to pan across details, keyboard shortcuts
  (+/- zoom, 0/f fit, arrows to pan), and a floating glassmorphic toolbar with
  zoom level readout and quick actions.
- Progressive full-resolution lightbox loading: browser-renderable formats (JPEG,
  PNG, WebP) and RAW+companion pairs automatically upgrade from the fast preview
  to full source resolution while preserving zoom and pan positions.
- Automatic RAW+JPEG and RAW+HEIF pair grouping: companion images with identical
  stems and directories are reconciled into `file_pairs` and presented as a
  single card with a pair badge in Review.
- Single-pass scoring optimization: quality scoring runs against the fast
  rendered companion (JPEG/HEIF) and automatically mirrors score records to the
  companion RAW in the catalog database.
- Synchronized pair review workflow: marking keep, reject, export, or delete on
  either companion keeps both files synchronized in catalog review state.
- Configurable export pairing modes: export actions support `both` (default),
  `raw_only`, and `rendered_only` pair scoping in the UI export modal and
  `/api/files/export` payload.
- Deletion synchronization: catalog or on-disk file deletion removes both
  companions and cleans up previews and relational pair links.
- Discovery and export UI controls: added "Group RAW+JPEG pairs" checkbox in
  Discovery options and a pair export scope selector in the Export dialog.

### Fixed

- Resolved export dialog failure where pressing Enter inside the destination field
  silently closed the modal via the form close button instead of initiating the transfer.
- Fixed mode synchronization bug where switching between Move and Copy in the
  export dialog was ignored if the modal was opened via the Move toolbar trigger.
- Added destination folder existence validation with interactive confirmation
  prompt to create missing destination directories automatically.
- Prevented silent dismissal on move confirmation cancellation: cancelling the
  move prompt now leaves the export dialog open with destination and options preserved.
- Added server-side diagnostics for background operation worker exceptions to ensure
  terminal and console sessions receive immediate failure logs.

## [0.5.1] - 2026-10-05

### Changed

- Set the source minimum to Python 3.13 and use Python 3.14 for portable
  release targets and primary dependency/model qualification.
- Promoted AMD's stable ROCm 10.0.0 / PyTorch 2.13.0 / TorchVision 0.28.0
  packages to the sole Windows/Linux AMD runtime and removed the duplicate
  targets and ROCm 7 implementation.
- Advanced the stable core, format-loader, test, build, and learned-IQA
  dependency floors and moved Hugging Face Hub and Transformers to their latest
  stable releases.
- Updated package license metadata to the current SPDX form for the latest
  setuptools build backend.
- Pinned the learned-model runtime to setuptools 81.x because setuptools
  82.0.0 removed `pkg_resources`, which OpenAI CLIP 1.0.1 imports at runtime;
  CLIPIQA failed under setuptools 84 and passed under 81.0.0 in model smoke
  checks. The isolated package build backend uses stable setuptools 84.
- Removed version-compatibility aliases and facades for retired release targets,
  sidecar locations and markers, preview names, learned-model names, and runtime
  helper imports. Fresh downloads now use only the current direct paths.
- Removed proven frontend no-ops: the discarded `addLogEntry` injection, unused
  score-card/status-pill hooks, and the unused score-sort hook. The composed
  Review "Open File" callback remains wired directly.
- Removed legacy `inspect.signature` forwarding for `max_decode_pixels` in
  scanner, preview, scoring, and learned-IQA loading. Current internal
  signatures now receive the decode budget directly.
- Added a `0.5.x` preview-build workflow that runs tests and builds the portable
  target matrix into seven-day Actions artifacts without publishing a GitHub
  Release.

### Fixed

- Moved preview and release runtime smoke data to a short runner temporary
  path so Windows accelerator builds pass the runtime path safety check.
- Allowed the asynchronous scan persistence test more time on shared CI
  runners and included the last job status in timeout diagnostics.
- Preserved accelerator runtime package metadata during learned-IQA repairs
  without copying deeply nested Torch license trees, avoiding Windows path
  failures while retaining the installed runtime's metadata and licenses.
- Added the split ROCm library directories to Linux sidecar loader paths and
  restarted frozen ROCm launchers once after activation so the native loader
  can resolve transitive libraries such as `libroctracer64.so`.
- Added a scoped MIOpen bypass for TOPIQ/CLIPIQA BatchNorm on Windows ROCm
  to avoid HIPRTC missing-header compilation failures while retaining
  accelerated convolutions. Included CLIPIQA's unregistered CLIP backbone and
  protected concurrent forwards from observing the temporary dispatch change.
  Q-ReAlign receives no BatchNorm wrapper; other runtimes retain their dispatch.
- Checked portable runtime path headroom before Torch or learned-IQA
  installation and repair, with a temporary filesystem probe and guidance to
  move deeply extracted folders before any dependency downloads. Unwritable
  runtime locations now report a controlled error without starting installation.
- Rejected Intel XPU devices older than Alchemist, or with missing/unknown
  architecture metadata, using PyTorch's reported SYCL architecture. Auto warns
  and uses CPU; explicit XPU selection reports a controlled error.
- Rejected concrete ROCm GPU architecture mismatches against the installed
  Torch wheel while retaining native validation for generic architecture targets.
- Stopped batch, individual-image, and autocast retries after fatal accelerator
  failures, including unmistakable HIPRTC/MIOpen compiler errors, CUDA/HIP
  kernel incompatibilities and device assertions, and fatal Level Zero runtime
  errors. Ordinary batch failures, out-of-memory errors, and generic
  `miopenStatusUnknownError` retain the existing individual-image fallback.
- Corrected mixed-batch Windows path-key collision reporting so an unrelated
  file before colliding entries is indexed safely while conflicting entries
  remain diagnosed and existing catalog rows are preserved.
- Retained learned-IQA sidecar recovery backups when both staged publication
  and rollback fail, and surfaced the recovery path with both error contexts.
- Advanced library-scope generations from independently tracked activations so
  real input changes cannot apply stale A-to-B-to-A responses or duplicate
  queue loads.
- Prevented Windows Unicode path-key collisions from silently replacing a
  catalog row; conflicting scan entries now remain unindexed with diagnostics,
  including when preview generation already failed for the item.
- Bound explicit review, delete, and export file IDs to their current page
  selection and revision, rejecting stale or cross-library requests before
  mutation.
- Unified synchronous mutation routes and analysis job starts under shutdown
  admission, recorded analysis thread-start failures as terminal jobs, made
  shutdown cancel and wait for every job family, and centralized analysis-job
  lock release through worker completion.
- Preserved the previous runtime install through staged publication rollback
  and restored executable permissions from Unix runtime tar archives after
  child extraction.
- Refused packaged macOS runtime selection on Intel hosts instead of selecting
  the arm64 CPU archive; Intel Macs now receive clear source-install guidance.
- Added rollback for learned-IQA sidecar merges so failed package copies do not
  remove the prior learned runtime or overwrite loaded native runtime entries.
- Refreshed comparison inputs when source fingerprints change, rejected
  non-finite learned scores, and made API JSON serialization strict.
- Prevented frontend job-start races from losing server job identity, guarded
  late review and library-scope responses, and surfaced partial scan failures
  with Analysis Diagnostics guidance. Shared workspace refreshes and stale
  scan/score completions now also preserve the newly selected library scope.
- Fixed `c10_xpu.dll` load failures on direct Windows EXE launches by adding
  sidecar DLL directories to the process `PATH` as well as `AddDllDirectory`.
  Verified the pinned XPU wheel with real CPU tensor and TorchVision native
  operations after reproducing the failure without the path correction.
- Fixed Windows learned-IQA first-run installs after Torch startup by merging
  learned packages into the active sidecar instead of renaming a directory
  whose native Torch/XPU DLLs are still in use.
- Distinguished Torch import failures from an unavailable GPU. An importable
  XPU runtime can run learned models on CPU without repeated repair prompts;
  broken Torch imports no longer trigger an ineffective learned-IQA install.
- Added `--check-runtime` and a frozen Windows XPU first-run check to preview
  and release CI, covering dependency installation, native operations, and
  learned imports beyond the existing launcher help check.
- Replaced deprecated `pkgutil.get_loader` use with the importlib module spec
  lookup when registering frozen pip resource loaders.
- Installed optional runtime sidecars in a short-lived helper process so pip's
  import audit hook cannot affect later ShotSieve imports; this covers Torch
  and learned-IQA installs across CPU, CUDA, XPU, ROCm, and MPS builds.
- Used short sibling staging paths for Torch and learned-IQA installs so deep
  PyTorch header paths stay below Windows' legacy path limit.
- Skipped Python bytecode caches when staging learned-IQA repairs, avoiding
  copy failures when Windows removes transient `.pyc` files during the copy.
- Bundled AMD's ROCm selector wheel with the AMD runtime packs so the frozen
  sidecar installer resolves stable ROCm 10 packages without a source-build
  subprocess.
- Corrected ROCm device detection to accept AMD `gfx` architectures through
  PyTorch's HIP-backed CUDA API, and use PyTorch's device memory properties for
  ROCm VRAM sizing.
- Preserved already-imported Torch modules during sidecar re-probes. Removing
  their Python cache entries cannot unload native libraries and made a later
  re-import unsafe.
- Made schema migrations compatible with standard bare SQLite connections.
- Fixed torchless XPU sidecar installation by resolving the Intel native
  runtime dependencies instead of suppressing all Torch dependencies. The
  launcher now exposes sidecar DLL directories to Windows and repairs older
  incomplete sidecars automatically.
- Preserved the Windows copy-based Hugging Face cache policy with Hub 1.32's
  new shared-blob cache, including when Hub constants were imported earlier.
- Released the analysis operation lock when scan, score, or compare worker
  startup fails before the worker can release it.
- Wired the Review “Open File” action through the composed workflow facade.
- Refreshed the resource-profile detail after a full cache reset.
- Validated runtime-pack launchers in destination-volume staging before
  publication and wrote checksum markers before publication, so a checksum-valid
  archive with an invalid fresh-install layout is not left as a marked install.
- Drained active file mutations during orderly server shutdown, rejected new
  file and model-preparation jobs once shutdown begins, and preserved moved-file
  catalog/media access only while the moved path still matches its recorded path key.
- Bound all release build and publication checkouts to the requested version
  tag's verified commit, and stopped preview workers from outliving a cancelled
  operation or replacing a newer preview.
- Refreshed source fingerprints before standalone rescoring, made preview
  replacement atomic, and prevented failed Compare recovery from replacing
  valid comparison state.
- Hardened local Host and Origin validation, cache-prune error handling, full
  cache-clear commit ordering, and review-selection revision tokens.
- Kept Analyze and recovery messages consistent with score and comparison
  failures.

### Documentation

- Documented portable runtime path checks, Intel XPU compatibility checks,
  fatal-error retry behavior, and the Windows ROCm BatchNorm workaround,
  including its pending native AMD validation and performance measurements.
- Corrected the malformed AMD ROCm Windows prerequisite bullet.
- Updated `audit.md` with dispositions and verification for all 16 findings,
  documented remaining evidence limits, clarified the local-only `--host`
  contract, aligned the learned-IQA source install with tested constraints, and
  corrected the runtime-pack count.
- Documented AMD's stable ROCm 10.0 `gfx1103` packages for both runtime packs,
  updated Python 3.14 installation and native-model checks, and aligned runtime
  constraint drift tests with the current release pins.

## [0.4.10] - 2026-09-18

### Fixed

- Cleared cached host/frozen `tqdm` modules before learned-IQA diagnostics so
  Transformers can load `tqdm.contrib` from the selected runtime sidecar.

## [0.4.9] - 2026-09-18

### Fixed

- Learned-IQA sidecar repairs now retain the already-installed Torch and
  torchvision runtime while rebuilding learned packages, instead of replacing
  the shared target with a tree that omitted torchvision.

## [0.4.8] - 2026-09-18

### Fixed

- Rebuilt learned-IQA repairs in a clean staging directory before atomically
  replacing the sidecar, preventing mixed Transformers versions from breaking
  Q-ReAlign lazy imports.
- Preserved chained dependency and import causes in learned-model
  initialization errors.

## [0.4.7] - 2026-09-18

### Fixed

- Restored the Q-ReAlign-compatible Transformers pin and added a startup probe
  for `AutoModelForImageTextToText`, so stale learned-IQA sidecars are repaired
  before model preparation.
- Added the missing `facexlib` sidecar dependency and a TOPIQ architecture
  import probe, so `topiq_nr` repairs older sidecars instead of failing with a
  misleading `CFANet` registry error.

## [0.4.6] - 2026-09-17

### Changed

- Portable runtime-pack archives are now torchless for every CPU, CUDA, Intel
  XPU, AMD ROCm, and Apple MPS target.  PyTorch, torchvision, torchaudio,
  functorch, and triton are prepared into a target-specific sidecar under
  `data/runtime/site-packages/<target-id>` on first use or when explicitly
  enabled.
- Runtime preparation now uses durable per-target plans, atomic publication,
  install locks, completion markers, retry-safe staging, and retained pip
  logs. XPU and ROCm sidecars use their pinned vendor indexes/wheels rather
  than generic PyPI packages.
- Catalog and Review remain available when runtime installation is declined,
  offline, unavailable, or fails. Model weights remain separate downloads and
  are never bundled in portable archives.

## [0.4.5] - 2026-09-17

### Changed

- Renamed accelerator runtime-pack IDs, archive folders, archives, and
  launchers to identify both vendor and runtime: NVIDIA CUDA, AMD ROCm, Intel
  XPU, and Apple MPS. Legacy target IDs remain accepted for existing manifests,
  cached sidecars, and command-line workflows.

### Fixed

- Fixed the Move action for mapped drives, UNC paths, mounted network shares,
  and cross-volume transfers on Windows, Linux, and macOS. Moves now use an
  exclusive copy-then-delete sequence instead of relying on provider-specific
  hard-link support, while retaining the no-overwrite collision guard.
- Remote filesystems that reject optional metadata copying no longer make a
  completed transfer appear to fail; the operation records a visible warning.
- Destination access and preflight failures now retain the selected file IDs
  and display a structured operation result instead of appearing to do
  nothing.

## [0.4.4] - 2026-09-16

### Changed

- Added an adjustable maximum source decode budget to Settings. It
  defaults to 64 MP, is applied consistently to scans, re-scoring, and model
  comparison, and is bounded to prevent unsafe memory requests.
- Expanded the runtime documentation to state the pinned CUDA, Intel XPU,
  AMD ROCm, Apple MPS, and CPU support boundaries. Packaged local/GitHub
  builds are documented as target-specific dependency bundles, not universal
  GPU certification; unsupported accelerators fall back to CPU in Auto mode.

### Fixed

- Fixed successful offline model preparation records being downgraded to
  `not_checked` on the next options request when a required cache directory
  had not yet been created.
- Hardened native lightbox focus restoration across browser dialog timing
  differences, including repeated open requests.
- Hardened scan-job cancellation so a cancellation that arrives during final
  aggregation cannot be reported as a completed scan.
- CUDA startup now validates the active GPU's compute capability against the
  installed PyTorch kernels. Incompatible cached wheels, such as cu126 on an
  `sm_120` GPU, no longer pass the `cuda.is_available()` check and fail later
  during learned-IQA initialization; they are repaired when consent is given
  or reported with a CPU fallback.
- Fixed the Export dialog's **Browse** action so it resolves the folder
  browser through the completed library workflow bridge instead of an
  undefined early-captured handler.
- Fixed export-operation retries to resolve `runTrackedOperation` through the
  same late-bound workflow bridge.
- Preserved caller selection order during export so cancellation retry IDs
  remain correct across platform-dependent scan insertion orders.
- Preserved caller selection order for delete and cache operations so
  cancellation retries remain correct regardless of database ID ordering.
- Made filesystem discovery and parallel scan persistence deterministic across
  operating systems and worker completion order.
- Fixed release dependency checks on hosted Windows runners by keeping
  `packaging` compatible with the runner's installed pipx tooling.
- Excluded PyTorch's interpreter test fixture from portable bundles so it is
  not mistaken for an application model weight during bundle smoke tests.
- Closed direct SQLite connection contexts after commit or rollback so
  Python 3.13+ does not retain handles that later emit `ResourceWarning`.
- Made frontend startup retry transient local-server failures and report
  unrecoverable bootstrap errors instead of leaving the UI in a blank loading
  state.
- Kept the Linux Intel/XPU and AMD/ROCm runtime packs publishable within
  GitHub's per-asset limit by splitting only oversized archives and having the
  bootstrap launcher reassemble and verify them before extraction.

## [0.4.3] - 2026-09-16

### Added

- Added packaged Windows and Linux Intel XPU and AMD ROCm runtime targets to
  the release matrix and local Windows release script.
- Added Q-ReAlign Mini to the weekly/manual learned-model smoke matrix so its
  CPU availability is checked alongside TOPIQ and CLIPIQA.

### Changed

- Updated the release documentation and landing page to describe the ten-pack
  CPU, CUDA, XPU, ROCm, and Apple MPS artifact matrix.
- Removed the retired legacy Windows GPU adapter from the runtime resolver,
  release tooling, documentation, and regression coverage.
- Windows release builds now enforce each target's declared Python version and
  automatically select the matching Python launcher entry when building all
  targets together.

### Fixed

- Prevented Python 3.14-built CUDA bundles from emitting PyTorch's
  `torch.jit.load` compatibility warning by enforcing the target's Python 3.13
  environment.
- Fixed lightbox focus restoration so closing the native dialog immediately
  returns focus to the photo that opened it.

### Removed

- Removed the redundant Settings AI Support panel and its status/install API.
  Learned-IQA runtime preparation and selected-model preparation remain
  available through the normal startup and model workflows.

## [0.4.2] - 2026-09-15

### Fixed

- Fixed Q-ReAlign Mini preparation on standard Windows accounts by forcing
  Hugging Face Hub to use copy-based caching, avoiding the WinError 1314
  symlink privilege failure. This may use more disk space but does not require
  Developer Mode or administrator privileges.
- Fixed frozen-runtime installation of source-only `openai-clip` with a
  verified direct source-archive fallback, so pip no longer launches the
  packaged ShotSieve executable as a PEP 517 build interpreter.
- Fixed legacy saved `topiq` settings being reported as retired; they now map
  to `TOPIQ (Recommended)`. Retired-model messaging now clearly distinguishes
  old settings from the current recommended model.
- Added regression coverage for Windows Hub cache policy, WinError 1314
  diagnostics, legacy TOPIQ normalization, and frozen `openai-clip` setup.

## [0.4.1] - 2026-09-15

### Fixed

- Fixed first-run Windows CUDA learned-IQA installation so `timm` and
  `accelerate` no longer ask pip to replace the already-loaded PyTorch runtime
  or its locked CUDA DLLs. Their direct runtime dependencies are installed
  explicitly by the sidecar bootstrap.
- Added frozen-runtime pip options for source-only `openai-clip`; the complete
  direct source-archive fallback is included in 0.4.2.
- Added regression coverage for the torch-safe learned-IQA sidecar install
  options.

## [0.4.0] - 2026-09-14

### Changed

- Enforced Q-ReAlign Mini's immutable checkpoint revision during loading and in
  saved score versions; invalidated preparation records made by the unpinned
  loader. The release test workflow now installs its required Chromium browser.
- Made state-reset browser tests use the shared model-options fixture so their
  setup does not depend on the host's optional AI installation.
- Fixed frontend operation-result reconciliation so completed disk-delete
  operations refresh the review queue and clamp pagination after the last page
  is removed.
- Split the frontend workflow domains into injected operation-result/retry,
  export-dialog, library-operation, analysis, and browser modules. The stable
  `ShotSieveWorkflows` API and script load order remain compatible while result
  fields, retry behavior, operation polling, and user-facing messages are
  preserved.
- Consolidated the repeated desktop and sidecar runtime-support delegates behind
  one shared facade while retaining their private module aliases and dynamic
  monkeypatch/test seams.
- Narrowed Python HTTP route boundaries with explicit family dependency views and
  aggregator-supplied callbacks. Handler context/dependency assembly is separate
  from the request class, and route families no longer resolve the aggregator via
  `sys.modules`; existing route payloads, factories, and monkeypatch seams remain
  compatible.
- Extracted multi-root scan job execution into a dedicated runner with an
  immutable request snapshot, explicit per-root attempts, and centralized
  result/diagnostic finalization while preserving pagination, progress,
  cancellation, transaction, and route payload contracts.
- Split selected-model preparation into explicit context, storage, backend,
  generated-image validation, and durable-record phases while preserving the
  public preparation contract, state transitions, atomic writes, diagnostics,
  cancellation behavior, and backend cleanup.
- Staged export, delete, and root-scoped missing-entry cleanup into explicit
  per-operation filesystem, catalog, compensation, and cleanup phases. Private
  row-state objects retain observed-missing, deleted, not-processed, and
  catalog-uncertain progress while preserving the existing result and retry
  contracts.
- Shared bulk delete/export selection parsing, revision validation, consistent
  snapshotting, and frozen-ID materialization while keeping their filesystem and
  result contracts separate. Centralized operation-job lock, progress,
  cancellation, result-retention, failure, and lock-release handling across
  delete, export, cache clear, AI-support installation, and model preparation.
- Shared the frontend scan/score tracked-job lifecycle for start, tracking,
  polling, cleanup, abort, and recovery handling while preserving their
  workflow-specific estimates, payloads, progress phases, and result messages.
- Kept Review list, count, selection-revision, and bulk-selection requests on
  one normalized filter contract, including edge-size filters, so visible
  totals and guarded bulk operations target the same rows.
- Made the frontend workflow facade composition-only: library, export, and
  compare behavior now stays in its owning module while `ShotSieveWorkflows`
  preserves the existing public method names and cross-module operation wiring.
- Refactored scanner discovery, batch flushing, executor setup, and scan-run
  finalization into focused helpers while preserving progress, cancellation,
  preview/cache, partial-commit, diagnostic, and accounting behavior across
  inline and pooled processing paths.
- Centralized HTTP response header/body writing and client-disconnect handling
  across static, JSON, download, and JSON-error responses while preserving each
  endpoint's status and cache/download header policy.
- Refactored single-model scoring and learned-model comparison into focused
  planning, preview-outcome, batch-execution, and result-aggregation helpers
  while preserving scoring APIs, progress phases, summaries, diagnostics,
  comparison payloads, backend release behavior, and injection seams.
- Expanded the opt-in performance baseline to 100,000 rows in one active library plus global-scope coverage, with early/middle/deep Review pages, score/path/date sorts, representative filters, named-machine metadata, and separate timings/query plans for list, count, and selection revision.
- Added one shared, versioned image conversion policy for previews and learned-IQA inputs: EXIF-aware RGBA normalization, white-matte transparency compositing, and high-bit grayscale preservation. Legacy previews and scores are invalidated by conversion version without changing catalog decisions.
- Ordinary scans now preserve cached catalog rows, scores, and review decisions that are outside the current scan coverage.
- Removed the unchecked global “missing files” cache-cleanup action and replaced it with a root-scoped preview and confirmation workflow.
- Added a root-scoped **Review Missing Entries** maintenance flow that previews every candidate and affected review decision before confirmation.
- Scan jobs now retain durable failed/incomplete diagnostics and report per-root outcomes for multi-root jobs; earlier successful roots remain committed when a later root fails.
- Copy, move, and delete operations now return shared per-file outcomes with stages, paths, OS errors, retry safety, partial/unprocessed counts, and separate cleanup warnings.
- Added retained Library operation results with bounded path/stage details, full JSON download, safe retry, and status checking for uncertain jobs; successful IDs are removed while failed/unprocessed IDs remain selected.
- Retry now preserves the original Review scope, refreshes its revision for every chunk, aggregates all file outcomes, and retains pending work when cancellation or a later failure stops the retry.
- Scan, score, comparison, preparation, and file-operation jobs now retain unresolved identity after status loss, block new mutations until recovery, and refresh the workspace after terminal **Check status** recovery.
- Rejected-file deletion now uses the tracked async operation flow, matching selected deletion and export/move behavior.
- Added a read-only, root-scoped **Download decisions CSV** fallback for approved, rejected, or both decisions across the full matching result set.
- Retired the unsupported legacy Windows GPU adapter and release target. Native
  Intel XPU and AMD ROCm tracks now have their own runtime selection and build
  paths.
- Added a source-only Intel XPU track with pinned PyTorch XPU wheels, Windows/Linux installation guidance, native tensor verification, and one-image smoke reports that capture runtime, score, cache, and peak-memory evidence. No packaged XPU target is advertised.
- Added a Linux-first, source-only AMD ROCm track with exact AMD ROCm 7.2.1 PyTorch wheels, HIP-aware runtime resolution, AMD/ROCm smoke evidence, narrow Windows guidance, and no packaged ROCm target.
- Added Q-ReAlign Mini (`qrealign-mini`) as the sole Q-ReAlign catalog entry, including Qwen3.5-VL model metadata, a four-image batch cap, revision-aware readiness fingerprints, sanitized diagnostics, and updated model/license notices. Fresh CUDA/CPU/XPU/ROCm evidence remains open.
- Recorded the W05 exact Windows CPU bundle gate: Python 3.13.14/Torch 2.14.0, frozen launcher and archive checks, isolated scan, and one TOPIQ score passed; Q-ReAlign Mini, remaining targets, accelerator checks, and release/human gates remain open.
- Documented and regression-tested the retained preview/configuration/request compatibility seams, and split the large async-route and scan/schema test files by behavior without changing their coverage.
- Removed the obsolete predecessor integration from the selectable learned-IQA catalog; stored scores are not migrated or relabeled.
- Removed the process-global Torch loader workaround. Runtime discovery now reports empty/unavailable model state when the supported models are not ready, and explicit unavailable accelerators fail with actionable guidance while Auto reports CPU fallback reasons.
- Added selected-model preparation with runtime-specific validation, atomic readiness records, cache-path/version invalidation, sanitized failure diagnostics, and retained cancellation state.
- Made optional AI runtime acquisition explicit: ordinary noninteractive launches no longer install or repair learned-IQA/CUDA sidecars automatically; Settings now provides one job-backed Install / Repair AI support action with target/cache paths, diagnostics, retry, and restart guidance. The existing `SHOTSIEVE_BOOTSTRAP_AUTO_INSTALL_*` environment variables remain available for deliberate startup automation.
- Reused sanitized model diagnostics across preparation, scoring, and comparison jobs, including model/runtime/cache-volume context, offline and recovery classification, orphaned-preparation recovery, and retained API reports when readiness persistence fails.
- Added the optional `--model-cache-dir` startup setting; explicit Hugging Face/Torch cache environment settings remain authoritative.
- Aligned model smoke, release-target, and sidecar installs on the tested learned-IQA dependency stack, with release-time `pip check` validation.
- Model smoke now records resolved dependency versions and retains sanitized JSON failure reports without uploading caches, weights, or generated images.
- CI now runs on direct `main` pushes, adds a Python 3.14 core suite, smoke-tests an installed wheel outside the checkout, and fails browser coverage when Chromium cannot launch in CI while preserving local skips.
- Pinned the optional learned-IQA integration to `pyiqa==0.1.16` and documented separate package, checkpoint, cache, and Q-ReAlign/Qwen3.5-VL base-model licensing boundaries.
- Added offline pull-request CI and a separate weekly/manual CPU smoke workflow for TOPIQ and CLIPIQA; accelerator-specific Q-ReAlign Mini smoke remains a target-host release gate and never publishes weights or photos.
- Added a fixed 40-million-pixel decode budget for exceptional preview and direct learned-IQA source fallbacks, with per-file resource-limit diagnostics and file-attributed header warnings. Ready previews and usable RAW embedded thumbnails remain preferred, and corrupt RAW thumbnails can still fall back to bounded demosaicing.

### Fixed

- Runtime bootstrap archives now require a valid SHA-256 digest before download reuse, extraction, or launch; stale unchecked cache markers and digest mismatches are rejected, and releases publish a manifest generated from the exact archive files.
- Media preview and source responses now require private revalidation so regenerated files cannot remain stale under the same catalog-ID URL; byte-range delivery is unchanged.
- File discovery now reports unavailable roots and child-directory enumeration errors with the affected path instead of silently returning an empty scan.
- Added regression coverage for empty/unavailable scan behavior and rejected the removed cleanup scope at both cache-clear entry points.
- Missing-entry apply rechecks root accessibility, source absence, scope, review state, and the preview token; stale or unavailable previews return without mutating the catalog.
- Managed previews are removed only for the explicitly confirmed catalog rows, while original files remain untouched.
- Cancellation preserves the existing partial-work behavior while recording truthful failed scan diagnostics and processed counts.
- Completed file mutations remain committed across cancellation or later failures, while operation jobs retain failed/cancelled summaries through their existing status and result endpoints.
- Transfer and delete failures now distinguish missing files from unknown filesystem state, retain both paths and observation errors after uncertain mutations, reconcile catalog failures before move compensation, and preserve every unprocessed ID in the failing batch.
- The folder picker can still choose the explicitly typed local or UNC path when directory listing is unavailable; the later scan reports any access failure with its path.

## [0.3.2] - 2026-07-26

### Fixed

- Fixed Github builds failing due to build test changes

## [0.3.1] - 2026-07-26

### Fixed

- Fixed Github builds failing due to build test changes

## [0.3.0] - 2026-07-25

### Added

- Added support for configuring multiple non-overlapping directory paths as sources in the active library workspace.
- Added a custom directory ignore rules editor supporting exact folder names, relative globs, and wildcards.
- Added an asynchronous, cancellable library preflight check executing lightweight asset counting, source size estimation, and directory/file access permission audits.
- Added metadata-led filters for format groups (JPEG, PNG, TIFF, HEIF, RAW, Other), decimal Megapixel limits, file sizes (in MB), and metadata completeness (valid/unknown).
- Added new Review sorting orders: Resolution (ascending/descending), File Size (ascending/descending), Format Name, Width, and Height.
- Added a visual tag strip in the photo details toolbar displaying format, pixel dimensions, megapixels, computed aspect ratio, and formatted byte size.
- Added opt-in performance diagnostics for catalog overview, Review, and score-row query timing, plus a 60,000-row SQLite baseline and query-plan test that remain disabled during normal test runs.
- Added developer guidance for separating synthetic catalog-query measurements from local real-photo scan, preview, and learned-IQA measurements.

### Changed

- Improved large-catalog Review responsiveness by adding score-order indexes for the default AI-score and score-descending sorts. The Review queue remains paged, and single-photo keep/reject/reset actions now update the visible page without reloading the queue.
- Optimised file scanning traversal by pruning ignored directory names directly from `os.walk` list before descending.
- Made the selected Library folder the persisted default Review scope while retaining one shared catalog for preview and score reuse.
- Displayed separate **This library** and **All cached libraries** totals for discovered, scored, rejected, and selected photos, with a clear global Review scope indicator.
- Scoped rejected-file move and deletion shortcuts to the active library and named that library in destructive deletion confirmations.
- Refactored and modularized all active Python modules, JavaScript components, CSS stylesheets

### Fixed

- Fixed review-state and review-browser bulk delete/move requests so they require an explicit active-library root and cannot widen to the full catalog when the root is missing.
- Fixed direct file_ids delete and export/move operations by requiring page-level selection revision tokens to guard against stale selections after navigation or catalog updates.
- Fixed the Review rejected-actions bar so it stays consistent after repeated reject, move, and delete cycles.
- Fixed RAW image metadata extraction to record full RAW sensor dimensions and megapixels instead of embedded JPEG thumbnail dimensions.
- Resolved all linter warnings, missing type hints (`Sequence`, `Iterable`), and test mock signatures across `src/` and `tests/`.

## [0.2.3] - 2026-05-01

### Added

- Fixed exclude_file_ids must not be empty error on review pane.

## [0.2.2] - 2026-04-26

### Fixed

- Disabled RAW auto-brightening in the full demosaic fallback so monochrome and high-key RAW previews no longer render overexposed and drag learned-IQA scores down.
- Fixed 16-bit grayscale TIFF preview generation so scanned black-and-white images are rescaled to 8-bit tones before JPEG preview export instead of clipping nearly everything to white.
- Reset the review browser back to page 1 after a fresh Analyze run so returning to Review always starts from the beginning of the new result set.
- Clamped review pagination after delete and move operations so counts, page position, and current selection stay in sync when the result set shrinks.
- Switched delete, export/move, and cache-clear actions to async operation jobs with progress reporting and cancellation support in the busy overlay.
- Shortened RAW preview quality option labels so the Auto description fits cleanly inside the selector on tighter layouts.

## [0.2.0] - 2026-04-25

### Added

- Initial release of ShotSieve.
- Local-first desktop workflow for scanning photo folders, scoring images, and reviewing keep/reject decisions on your own machine.
- Runtime-pack and source-install documentation for Windows, Linux, and macOS workflows.
