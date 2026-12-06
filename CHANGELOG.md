# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.5] - 2026-12-06

### Added
- Messages in ShareGPT form (`from`/`value`, with `human`/`user`, `gpt`/`assistant` and `system`) are read as `role`/`content`. `role`/`content` wins when both are present; other `from` values still exit with code 2.

## [0.1.4] - 2026-11-23

### Changed
- CI is a single job on Python 3.13 that installs the pinned `requirements-ci.txt` with pip and runs the offline tests; the scheduled run, the Python matrix, the uv setup and the diagnostic steps were removed.

### Added
- `requirements-ci.txt` (exported from `uv.lock`) and `tests/test_ci_workflow.py`, which checks the workflow shape and that the pins match the lock file.

## [0.1.3] - 2026-11-23

### Changed
- CI prints the runner environment and every test outcome (`pytest -rA -v --tb=long`), and lists installed packages when a step fails.

## [0.1.2] - 2026-11-23

### Fixed
- Tests no longer depend on the terminal width, color settings or locale of the shell that runs them (the `--help` check failed when `COLUMNS` was narrow).
- CI uses only GitHub-maintained actions on Node 24 (`actions/checkout@v6`, `actions/setup-python@v6`), a pinned uv (`0.13.6`) and `HF_HUB_OFFLINE=1` for every step.

## [0.1.1] - 2026-11-23

### Fixed
- CI workflow: pinned the Python matrix and the uv setup step.

## [0.1.0] - 2026-11-23

### Added
- `masklens show`: one example with the trained tokens highlighted (`[[...]]` or ANSI color).
- `masklens check`: dataset-wide rules (`no_generation_tag`, `empty_mask`, `prompt_leak`, `render_mismatch`, `parts_not_found`, `response_truncated`, `untrained_turn`, `eos_not_trained`, plus the informational `content_not_found`), summary table, `--json` report and exit codes.
- Two mask methods: `--mode generation` and `--mode parts` (Unsloth-style marker strings).
- Own truncation with `--max-length` and `--truncation keep_start|keep_end`.
- English and Korean screens (`--lang`, `MASKLENS_LANG`, locale variables).
- Practice tokenizer, training template and sample data under `examples/`.
