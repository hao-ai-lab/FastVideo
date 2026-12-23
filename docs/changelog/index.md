# Changelog

Release notes for FastVideo, one page per minor version. Each item links the pull request that made the change, so
you can read the diff and the discussion behind it.

The most recent release has a page of its own; older releases are kept short. Announcements, blogs, and model
releases live in [News](../news.md).

| Release | Date | Page |
| --- | --- | --- |
| 0.3.0 | Unreleased | [0.3.0 draft](0-3.md) |
| 0.2.1 | 2026-08-28 | [0.2.x](0-2.md) |
| 0.2.0 | 2026-06-04 | [0.2.x](0-2.md) |
| 0.1.7 | 2026-01-05 | [0.1.x](0-1.md) |
| 0.1.6 | 2025-08-29 | [0.1.x](0-1.md) |
| 0.1.5 | 2025-08-06 | [0.1.x](0-1.md) |
| 0.1.4 | 2025-07-30 | [0.1.x](0-1.md) |
| 0.1.3 | 2025-07-16 | [0.1.x](0-1.md) |
| 0.1.2 | 2025-07-15 | [0.1.x](0-1.md) |
| 0.1.1 | 2025-07-01 | [0.1.x](0-1.md) |
| 0.1.0 | 2025-05-12 | [0.1.x](0-1.md) |
| 0.0.5 | 2025-05-11 | [0.0.x](0-0.md) |
| 0.0.1–0.0.4 | 2025-02-14 to 2025-05-07 | [0.0.x](0-0.md) |

Dates are the day the release was published, either as a GitHub Release or, for versions that were only uploaded to
PyPI, the wheel upload date. A few versions were published without a git tag; those entries name the commit whose
version bump they match.

## What a page contains

Pages use the same sections in this order:

- **Highlights**: what a reader should know first.
- **New models**: models and checkpoints added in the release.
- **Performance**: measured speed or memory changes. Each number names the hardware it was measured on.
- **Training**: fine-tuning, distillation, and quantization-aware training changes.
- **Serving and API**: the OpenAI-compatible server, streaming, and the Python API.
- **Fixes**: the user-visible bug fixes. The full list is in the linked pull requests.
- **Breaking changes and removals**: what stops working and what to do instead.
- **Contributors**: everyone whose pull requests are in the release.

## How entries are written

An entry is written from the merged pull request, not from its title alone: the diff, plus the test results the
author reported. Numbers are attributed to the hardware and workload they were measured on. A claim that could not be
checked against a diff is left out rather than softened.
