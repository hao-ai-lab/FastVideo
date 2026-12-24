import assert from "node:assert/strict";
import { readdir, readFile, access } from "node:fs/promises";
import { test } from "node:test";

const site = new URL("../", import.meta.url);
const routes = JSON.parse(await readFile(new URL(".generated/routes.json", site), "utf8"));
const old = JSON.parse(await readFile(new URL("migration-anchors.json", site), "utf8"));

test("every migrated route and heading anchor survives the cutover", async () => {
  const failures = [];
  for (const [path, headings] of Object.entries(old)) {
    const route = path === "." ? "/" : `/${path}`;
    if (!routes.includes(route)) {
      failures.push(`Missing route: ${route}`);
      continue;
    }
    const html = await readFile(new URL(`dist/${path === "." ? "" : `${path}/`}index.html`, site), "utf8");
    for (const heading of headings) {
      const escaped = heading.id.replaceAll("&", "&amp;").replaceAll('"', "&quot;");
      if (!html.includes(`id="${escaped}"`) && !html.includes(`id='${escaped}'`))
        failures.push(`${route}#${heading.id}`);
    }
  }
  assert.deepEqual(failures, []);
});

test("converted guides render admonitions, preserve content, and publish local images", async () => {
  const quickStart = await readFile(new URL("dist/getting_started/quick_start/index.html", site), "utf8");
  assert.ok(quickStart.includes("Need more control?"));
  assert.ok(!quickStart.includes("!!! tip"));
  const home = await readFile(new URL("dist/index.html", site), "utf8");
  assert.ok(home.includes("The unified engine for video models"));
  const overview = await readFile(new URL("dist/overview/index.html", site), "utf8");
  assert.ok(overview.includes("FastVideo is an inference and post-training framework for video diffusion models."));
  await readFile(new URL("dist/assets/logos/logo.svg", site));
});

test("Python API and generated examples contain the actual rendered source documentation", async () => {
  const api = await readFile(new URL("dist/api/fastvideo/configs/pipelines/base/index.html", site), "utf8");
  assert.ok(api.includes('id="fastvideo.configs.pipelines.base.PipelineConfig"'));
  assert.ok(api.includes("from_pretrained"));
  assert.ok(api.includes("python-reference"));
  const examples = routes.filter((route) => route.startsWith("/inference/examples/"));
  assert.ok(examples.length > 5);
  const example = await readFile(new URL("dist/inference/examples/basic/index.html", site), "utf8");
  assert.ok(example.includes("VideoGenerator"));
});

test("generated examples show their page title only once", async () => {
  const failures = [];
  for (const route of routes.filter((item) => item.includes("/examples/") || item.startsWith("/examples/"))) {
    const html = await readFile(new URL(`dist${route}/index.html`, site), "utf8");
    const headings = [...html.matchAll(/<h([1-6])\b[^>]*>([\s\S]*?)<\/h\1>/g)].map((match) => ({
      level: Number(match[1]),
      text: match[2]
        .replace(/<[^>]+>/g, "")
        .replace(/[^\p{L}\p{N}]/gu, "")
        .toLowerCase(),
    }));
    const title = headings.find((heading) => heading.level === 1)?.text;
    if (!title || headings.filter((heading) => heading.text === title).length !== 1) failures.push(route);
  }
  assert.deepEqual(failures, []);
});

test("the deployment artifact contains no retired site scripts or styles", async () => {
  for (const name of ["custom.js", "custom.css", "copy-page.js", "cookbook.js", "cookbook-runbooks.css"]) {
    await assert.rejects(access(new URL(`dist/assets/${name}`, site)));
  }
  const family = await readFile(new URL("dist/cookbook/wan/index.html", site), "utf8");
  assert.ok(!family.includes("legacy-cookbook"));
  assert.ok(family.includes("recipe-card"));
});

test("the changelog publishes one page per release series and links them from the index", async () => {
  for (const route of ["/changelog", "/changelog/0-2-5", "/changelog/0-2", "/changelog/0-1", "/changelog/0-0"]) {
    assert.ok(routes.includes(route), `Missing route: ${route}`);
  }
  const index = await readFile(new URL("dist/changelog/index.html", site), "utf8");
  for (const page of ["0-2-5", "0-2", "0-1", "0-0"]) assert.ok(index.includes(`/FastVideo/changelog/${page}`));
  const latest = await readFile(new URL("dist/changelog/0-2-5/index.html", site), "utf8");
  assert.ok(latest.includes("All changes"));
  assert.ok(latest.includes("Breaking changes and removals"));
  assert.ok(latest.includes("/FastVideo/pull/1926"));
});

test("every post in docs/blog is on the blog index and in the RSS feed", async () => {
  const folder = new URL("../docs/blog/", site);
  const posts = [];
  const drafts = [];
  for (const file of await readdir(folder, { recursive: true })) {
    if (!/\.mdx?$/.test(file)) continue;
    const draft = /^draft: true$/m.test(await readFile(new URL(file, folder), "utf8"));
    (draft ? drafts : posts).push(`/blog/${file.replace(/(\/index)?\.mdx?$/, "")}`);
  }
  const index = await readFile(new URL("dist/blog/index.html", site), "utf8");
  const feed = await readFile(new URL("dist/blog/rss.xml", site), "utf8").catch(() => "");
  for (const draft of drafts) {
    assert.ok(!index.includes(`"/FastVideo${draft}"`) && !feed.includes(`${draft}<`), `${draft} is a draft`);
    await assert.rejects(readFile(new URL(`dist${draft}/index.html`, site)), `${draft} was published`);
  }
  for (const post of posts) {
    assert.ok(index.includes(`href="/FastVideo${post}"`), `${post} is missing from the index`);
    assert.ok(feed.includes(`/FastVideo${post}</link>`), `${post} is missing from the feed`);
  }
});
