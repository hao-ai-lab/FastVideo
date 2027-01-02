/** Check posts without building the site: npm run post:check, or npm run post:check -- how-we-made-it-faster */
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { parse } from "yaml";

import { blog, problems } from "./blog.mjs";

const only = process.argv[2];
const posts = readdirSync(blog, { recursive: true }).filter(
  (file) => /\.mdx?$/.test(file) && (!only || file.replace(/(\/index)?\.mdx?$/, "") === only),
);
if (only && !posts.length) {
  console.error(`docs/blog/${only} does not exist.`);
  process.exit(1);
}
for (const file of posts) {
  const [, settings, body] = readFileSync(join(blog, file), "utf8").match(/^---\n([\s\S]*?)\n---\n([\s\S]*)$/) ?? [];
  const found = settings
    ? problems(parse(settings), body, /index\.mdx?$/.test(file) ? join(blog, dirname(file)) : blog)
    : ["start the file with settings between --- lines"];
  if (found.length) process.exitCode = 1;
  console.log(
    `docs/blog/${file}: ${found.length ? found.map((problem) => `\n  - ${problem}`).join("") : "nothing to fix"}`,
  );
}
