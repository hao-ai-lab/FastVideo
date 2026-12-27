---
name: write-blog-post
description: Write, edit or review a post for the FastVideo blog in docs/blog/, such as a model release, a speed result, a research note or an engineering write-up. Use when asked to draft a post or turn a PR, benchmark or paper into one.
---

# Write a FastVideo blog post

Read these two before writing. They hold the rules; this file only says how to work.

- `docs/contributing/blog.md`: commands, settings, structure, tools and style.
- `docs/blog/example/index.mdx`: a sample that uses every tool. Copy from it.

## Steps

1. **Collect the evidence first.** For every number, find the log, script, PR or paper it came
   from, with its GPU, resolution, clip length, step count and version. Ask the author for what is
   missing. Never estimate a number, and never fill a gap with a plausible one.
2. **Agree on one sentence** that states the result. It becomes the first line and the description.
3. **Create the post** with `npm run post --prefix docs-site -- "Title"`.
4. **Draft it** in the order the guide gives. Pick the tool that shows each result best: `Compare`
   for quality, `Bars` for a few values, `Lines` for a trend, a table for exact settings.
5. **Check it** with `npm run post:check --prefix docs-site -- <slug>` until it says "nothing to fix".
6. **Look at it.** Run `npm run write --prefix docs-site` and take screenshots at 1440 and 390 pixels
   wide, light and dark. Read them. Fix cut-off labels, unreadable charts and clips that do not play.
7. **Hand it over as a draft.** List each number with its source, and anything you could not
   confirm. The author removes `draft: true`.

## Gotchas

- Do not run the commands in "Try it" from memory: copy them from a recipe or guide, and say
  whether you ran them.
- A single `$` is a dollar sign. Maths needs `$$` on both sides, even in a sentence.
- In MDX, `{` and `<` start code. Write them inside backticks in prose.
- Markdown inside a tag needs a blank line before and after it.
- `authors` are people. Do not add yourself or invent a name.
- The check catches a few hype words, not the habit. Replace any adjective with the measurement behind it.
- Edit the post, not the site. If a post needs a new tool, propose it in a separate pull request.
