# Write a blog post

Posts live in `docs/blog/` and are published with the docs when they reach `main`.
The site lists them on the blog, the home page and the RSS feed for you.

The best reference is the sample post,
[`docs/blog/example/index.mdx`](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/blog/example/index.mdx).
It uses every tool below, and you can copy from it. It is a draft, so only the preview shows it.

Working with a coding agent? Ask it to use the `write-blog-post` skill in `.agents/skills/`.

## Start and preview

After the [one-time docs setup](documentation.md#build-and-check):

```bash
npm run post --prefix docs-site -- "How we made it faster"
npm run write --prefix docs-site
npm run post:check --prefix docs-site -- how-we-made-it-faster
```

1. `post` makes `docs/blog/how-we-made-it-faster/index.mdx`. Keep images, clips and the
   cover in the same folder and link to them as `./name.png`.
2. `write` opens a preview that rebuilds the post on every save.
3. `post:check` lists everything to fix. The site build runs the same check and stops on a problem.

A new post is a draft: the preview shows it, the published site does not. To publish it,
delete `draft: true` and merge the pull request.

## Settings

```yaml
title: How we made it faster
description: Shown on the blog index and in link previews. 220 characters at most.
date: 2026-12-22
kind: Engineering
authors: [aryan, will]
cover: cover.png
cite: true
references:
  dmd2:
    authors: Yin et al.
    title: Improved Distribution Matching Distillation for Fast Image Synthesis
    year: 2024
    url: https://arxiv.org/abs/2405.14867
```

| Setting | What it does |
| --- | --- |
| `title`, `description`, `date` | Required. |
| `kind` | `Release`, `Research`, `Engineering` or `Guide`. |
| `authors` | Keys from `docs/blog/authors.yml`, or full names. Without any, the post is by the FastVideo Team. |
| `cover` | A picture in the post's folder. The post opens beside it, and on the blog index the title sits on its lower half, so keep words out of it. Without a cover, the site draws one. |
| `references` | Sources you cite in the text with `[@dmd2]`. The post ends with the list. |
| `cite` | `true` ends the post with a BibTeX entry for the post itself. |

## Structure

A reader should know the result after the first paragraph and be able to run it by the end.

1. **Open with the result:** what is faster, better or newly possible, and on which GPU.
2. **Show it.** Put a clip or a chart before the first long explanation.
3. **Explain how it works,** one idea per section.
4. **Give the results,** including where it does worse.
5. **End with how to run it:** the shortest command that works, the weights and the recipe.

Sections start with `##`, and `###` divides them. Both appear in the contents of the post,
so keep headings to a few words.

## Tools

| To show | Write |
| --- | --- |
| Two to four headline numbers | `<Stats values={[["1.8 s", "for a 5-second clip on one RTX 5090"]]} />` |
| Clips or images side by side | `<Compare labels={["50 steps", "8 steps"]} caption="Same prompt and seed.">` around them |
| One clip, image or diagram | `<Figure caption="...">` around it |
| A clip with sound | `<Figure sound caption="...">` around it |
| A table with a caption | `<Figure table caption="...">` around it |
| A few values | `<Bars unit="s" values={{ FastVideo: 1.8, Baseline: 6.1 }} caption="Lower is better." />` |
| A trend | `<Lines x="Steps" y="Seconds" values={{ FastVideo: [[4, 1.2], [8, 2.1]] }} caption="..." />` |
| An aside most readers can skip | `<Note>` around it |
| Something a reader must not miss | `:::note` and `:::` around it |
| Maths | `$$` and `$$` around it, in a sentence or on lines of its own |
| A diagram | A `mermaid` code block |

- Figures and tables number themselves. Give one an `id` to link to it: `[Figure 2](#latency)`.
- The first entry in `Bars` and `Lines` is drawn in orange. Put FastVideo there.
- Clips play silently, start together and loop while they are on screen.
- Leave a blank line between a tag and any Markdown inside it.

Compress a clip to under 3 MB before adding it, or host it elsewhere and link to it:

```bash
ffmpeg -i in.mp4 -an -vf scale=960:-2 -c:v libx264 -crf 28 -preset slow -pix_fmt yuv420p -movflags +faststart out.mp4
```

Drop `-an` to keep the sound.

## Style

[DESIGN.md](https://github.com/hao-ai-lab/FastVideo/blob/main/DESIGN.md) has the full rules. For a post:

- **Give every measured number its conditions** beside it: GPU, resolution, clip length, step
  count and FastVideo version. Link to the script or log that produced it.
- **Compare like with like.** Use the same GPU, prompt and seed, and say so in the caption.
- **Show real output.** Name the model that made each clip. No stock photos.
- **Write plainly.** Short sentences, the field's usual terms, no jokes and no hype.
- **Leave the look alone.** Use the tools above, not your own colours, fonts or HTML layout.
- **Credit the work you build on** with `references`.
