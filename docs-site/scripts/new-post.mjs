/** Start a post: npm run post -- "How we made it faster" */
import { existsSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { stringify } from "yaml";

import { blog, slugOf } from "./blog.mjs";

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
draft: true
---

Start with the result.
`,
);
console.log(`Write in docs/blog/${slug}/index.mdx and keep its images beside it.
Preview it with: npm run write
It will be at:   http://localhost:4321/FastVideo/blog/${slug}
Remove "draft: true" to publish it.`);
