import assert from "node:assert/strict";
import { mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { ticks } from "../lib/ticks.ts";
import { blog, preparePost, problems, slugOf } from "../scripts/blog.mjs";

const post = { title: "A post", description: "What is new.", date: "2026-12-22", slug: "blog/a-post" };

test("a post with nothing missing passes, and an incomplete one lists every problem", async () => {
  const folder = await mkdtemp(join(tmpdir(), "post-"));
  assert.deepEqual(problems(post, "![A chart](./chart.png)", folder), []);

  await writeFile(join(folder, "clip.mp4"), Buffer.alloc(3_000_001));
  const found = problems({ cover: "cover.png" }, "![](./chart.png)", folder).join("\n");
  for (const word of ["title", "description", "date", "cover.png", "image", "clip.mp4"])
    assert.match(found, new RegExp(word));
});

test("the check catches hype, a second title and an unknown kind, but leaves code alone", () => {
  const found = (data, body) => problems({ ...post, ...data }, body, blog).join("\n");
  assert.match(found({}, "A blazing fast, seamless model."), /blazing, seamless/);
  assert.match(found({}, "# Results"), /##/);
  assert.match(found({ kind: "News" }, "Text."), /kind/);
  assert.equal(found({ kind: "Release" }, "```bash\n# seamless\necho [@nobody]\n```"), "");
});

test("a citation links to its reference, and every reference is complete and cited", async () => {
  const dmd2 = { authors: "Yin et al.", title: "DMD2", year: 2024, url: "https://arxiv.org/abs/2405.14867" };
  const body = await preparePost(
    { ...post, references: { dmd2 } },
    "Distilled [@dmd2], not `[@dmd2]`.",
    "blog/a-post.mdx",
  );
  assert.ok(body.startsWith("Distilled ([Yin et al., 2024](#ref-dmd2)), not `[@dmd2]`."));
  assert.match(body, /## References[\s\S]*id="ref-dmd2"[\s\S]*arxiv\.org/);

  const found = problems({ ...post, references: { dmd2: { title: "DMD2" } } }, "See [@sta].", blog).join("\n");
  for (const problem of [/add sta to references/, /cite the reference dmd2/, /give the reference dmd2/])
    assert.match(found, problem);
});

test("a citation inside double backticks stays as it is", async () => {
  const body = "Write ``[@dmd2]`` or `` `[@dmd2]` `` to cite.";
  assert.deepEqual(problems(post, body, blog), []);
  assert.equal(await preparePost({ ...post }, body, "blog/a-post.mdx"), body);
});

test("a post gets its type, authors, reading time and citation", async () => {
  const data = { ...post, authors: ["aryan", "Someone <b>Else</b>"], cite: true };
  const body = await preparePost(data, "Text.", "blog/a-post.mdx");
  assert.equal(data.type, "blog");
  assert.equal(data.authors[0].name, "Aryan Kumar");
  assert.ok(!("cite" in data));
  assert.equal(data.minutes, 1);
  assert.match(body, /@misc\{a_post2026,/);
});

test("titles become plain slugs", () => {
  assert.equal(slugOf("Café: 7× faster, in 4-bit!"), "cafe-7-faster-in-4-bit");
});

test("chart ticks cover the values, and a flat line still gets a range", () => {
  assert.deepEqual(ticks([3, 50]), [0, 20, 40, 60]);
  assert.deepEqual(ticks([2, 2]), [1.5, 2, 2.5]);
  assert.ok(ticks([0, 0]).length > 1);
});
