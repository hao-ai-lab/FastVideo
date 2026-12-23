/** Start a post: npm run post -- "How we made it faster" */
import { existsSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { stringify } from "yaml";

import { blog, kinds, slugOf } from "./blog.mjs";

const title = process.argv.slice(2).join(" ").trim();
const slug = slugOf(title);
if (!slug) {
  console.error('Give the post a title: npm run post -- "How we made it faster"');
  process.exit(1);
}
const folder = join(blog, slug);
if (existsSync(folder)) {
  console.error(`docs/blog/${slug} already exists.`);
  process.exit(1);
}
const now = new Date();
const date = [now.getFullYear(), now.getMonth() + 1, now.getDate()]
  .map((part) => String(part).padStart(2, "0"))
  .join("-");
await mkdir(folder, { recursive: true });
await writeFile(
  join(folder, "index.mdx"),
  `---
${stringify({ title, description: "One or two sentences on what is new and why it matters." })}date: ${date}
kind: Release # or ${kinds.filter((kind) => kind !== "Release").join(", ")}
authors: [] # keys from docs/blog/authors.yml, or full names
draft: true
---

Start with the result: what is faster, better or newly possible, on which hardware.

## What is new

## How it works

## Results

Give every time its GPU, resolution, step count and FastVideo version.

## Try it

The shortest command that works, and links to the weights and the recipe.
`,
);
console.log(`Write in docs/blog/${slug}/index.mdx and keep its images beside it.
Preview it with: npm run write
It will be at:   http://localhost:4321/FastVideo/blog/${slug}
Remove "draft: true" to publish it.`);
