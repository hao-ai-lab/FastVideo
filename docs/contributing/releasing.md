# Releasing FastVideo

FastVideo aims for a minor release every two weeks, with patch releases in
between when a serious bug needs one. Pushing a version tag publishes to PyPI,
the Comfy registry and GitHub Releases.

## Before you start

- You need write access to the repository.
- Check that the latest scheduled Full Suite on `main` passed.
- If `fastvideo-kernel/` changed since the last release, release the kernel first.
  Raise its version in `fastvideo-kernel/pyproject.toml`, merge, and wait for
  the wheels on PyPI. Then update the `fastvideo-kernel==` pin in the root
  `pyproject.toml`.

## Make a release

This example releases 0.3.0.

1. Open a PR that sets the version and finishes the changelog entry:

   ```bash
   python scripts/release/release.py bump 0.3.0
   ```

   Each release has a page in `docs/changelog/` and a row in its index. Lead with
   what users gain, give every number with its hardware and pull request, say what
   breaks and what to do instead, then list every change and contributor.

   The PR builds the package and checks that it installs. Importing needs a GPU, so the release candidate covers that.

2. After it merges, tag a release candidate on `main`. The version in the
   repository stays `0.3.0`; the build adds `rc1`.

   ```bash
   git fetch origin && git tag v0.3.0rc1 origin/main && git push origin v0.3.0rc1
   ```

3. Test the candidate on real GPUs. Install it in a new environment, generate a
   video with one fast model and one other model, and start the server once.

   ```bash
   UV_TORCH_BACKEND=cu126 uv pip install fastvideo==0.3.0rc1
   ```

4. If something is broken, fix it on `main` and tag `v0.3.0rc2`. When a candidate
   passes, tag the same commit as final:

   ```bash
   git tag v0.3.0 'v0.3.0rc1^{commit}' && git push origin v0.3.0
   ```

5. Read the GitHub Release. Put the highlights and breaking changes at the top,
   above the generated list, and link to the changelog.

## When something goes wrong

- **A publish step failed.** Use **Re-run failed jobs** on that run. It uploads
  the same files again and skips any that are already on PyPI.
- **The tag is wrong and nothing was published.** Delete the tag, fix the
  problem and tag again.
- **A bad version is on PyPI.** PyPI never accepts the same version twice. Yank it
  on PyPI so new installs skip it, then release a patch such as 0.3.1.

To test the build for an existing tag without publishing, run the
**Publish FastVideo** workflow by hand and enter the tag.

## Patch releases

Tags must point to a commit on `main`. For a patch, merge the fix, set the version
to `0.3.1` and follow the same steps. Anything else merged since 0.3.0 ships with
it, so check that list first.

## Settings this depends on

- PyPI trusts this repository's `publish-fastvideo.yml` and `publish-kernel.yml`.
  Renaming either file or moving the repository breaks publishing until the
  trusted publisher is updated on PyPI.
- The `pypi` environment should require a maintainer's approval, so that a pushed
  tag alone cannot publish.
- A tag rule should limit who can create `v*` tags.
- `REGISTRY_ACCESS_TOKEN` publishes the ComfyUI node.
