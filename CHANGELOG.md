# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [2.0.0] - 2026-12-20

### Added

- Browser playground (Vite + TypeScript, `web/`): train on any gate, watch the decision boundary,
  loss and weights live; shareable URL state; light and dark themes; deployed to GitHub Pages.
- Vitest suite that replays reference runs exported from Python and checks the port number for number.
- `logicgates` CLI (`train`, `plot`, `fixtures`).
- Typed package (`mypy --strict`), uv with a committed `uv.lock`, Hypothesis gradient checks.
- Learning notes with flashcards (`docs/LEARNING.md`).
- Dependabot, contributing guide, security policy, editorconfig.

### Fixed

- Backprop climbed the loss (wrong sign) and divided only the prediction by n (precedence).
- The "evolved" training stop test compared booleans with a float, so it never stopped early.
- `main()` passed the inputs into the activation parameter; an unknown gate crashed.

### Changed

- 2 → 4 → 1 network with one bias per neuron (was 2 → 2 → 1 → 2 with one shared bias per layer).
- `lib/` and `src/main.py` replaced by the `src/logicgates/` package.

## [1.0.0] - 2020-01

- Original numpy perceptron and network for logic gates.
