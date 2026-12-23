import assert from "node:assert/strict";
import { mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { preparePost, problems, slugOf } from "../scripts/blog.mjs";

const post = { title: "A post", description: "What is new.", date: "2026-12-22", slug: "blog/a-post" };

test("a post with nothing missing passes, and an incomplete one lists every problem", async () => {
  const folder = await mkdtemp(join(tmpdir(), "post-"));
  assert.deepEqual(problems(post, "![A chart](./chart.png)", folder), []);

  await writeFile(join(folder, "clip.mp4"), Buffer.alloc(3_000_001));
  const found = problems({ cover: "cover.png" }, "![](./chart.png)", folder).join("\n");
  for (const word of ["title", "description", "date", "cover.png", "image", "clip.mp4"])
    assert.match(found, new RegExp(word));
});

test("a post gets its type, authors, byline and citation", async () => {
  const data = { ...post, authors: ["aryan", "Someone <b>Else</b>"], cite: true };
  const body = await preparePost(data, "Text.", "blog/a-post.mdx");
  assert.equal(data.type, "blog");
  assert.equal(data.authors[0].name, "Aryan Kumar");
  assert.ok(!("cite" in data));
  assert.match(body, /<time datetime="2026-12-22">Dec 22, 2026<\/time>/);
  assert.ok(!body.split("</div>")[0].includes("<b>"));
  assert.match(body, /@misc\{a_post2026,/);
});

test("titles become plain slugs", () => {
  assert.equal(slugOf("Café: 7× faster, in 4-bit!"), "cafe-7-faster-in-4-bit");
});
