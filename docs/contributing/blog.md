# Write a blog post

Posts live in `docs/blog/` and are published with the docs when they reach `main`.
The site lists them on the blog, the home page and the RSS feed for you.

## Start and preview

After the [one-time docs setup](documentation.md#build-and-check):

```bash
npm run post --prefix docs-site -- "How we made it faster"
npm run write --prefix docs-site
```

The first command makes `docs/blog/how-we-made-it-faster/index.mdx`. The second opens a
preview that rebuilds the post on every save. Keep images, clips and the cover in the
post's folder, and link to them as `./name.png`.

A new post is a draft: the preview shows it, the published site does not. To publish it,
delete `draft: true` and merge the pull request.

## Settings

```yaml
title: How we made it faster
description: Shown on the blog index and in link previews. 220 characters at most.
date: 2026-12-22
authors: [aryan, will]
cover: cover.png
cite: true
```

`authors`, `cover` and `cite` are optional. Author names come from
`docs/blog/authors.yml`; without any, the post is by the FastVideo Team. The title sits on
the lower half of the cover, so keep words out of it. Without a cover, the site draws one. `cite: true`
ends the post with a BibTeX entry.

The build stops with a list of what to fix if a post has no title, description or date,
an image has no description, or a file is over 3 MB. Host longer clips elsewhere and
link to them.

## Beyond Markdown

- **Clips side by side.** They start together.

  ```jsx
  <Compare labels={["50 steps", "8 steps"]} caption="Same prompt and seed.">
    <video src="./base.mp4" />
    <video src="./fast.mp4" />
  </Compare>
  ```

- **A bar chart.** The first bar is highlighted.

  ```jsx
  <Bars unit="s" values={{ FastVideo: 3.1, Baseline: 5.2 }} caption="Lower is better." />
  ```

- **Maths** goes between `$$` and `$$`, in a sentence or on lines of its own.
- **Diagrams** go in a `mermaid` code block.
- **Notes** start with `:::note` and end with `:::`.
- **Captions:** wrap an image in `<Frame caption="...">`.

State the hardware, resolution, step count and software version beside every measured time.
