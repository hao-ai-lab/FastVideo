/** What a post in docs/blog/ gets on top of an ordinary page. Writing guide: docs/contributing/blog.md. */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { cp, mkdir, readdir, rm } from "node:fs/promises";
import { dirname, extname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parse } from "yaml";

export const blog = fileURLToPath(new URL("../../docs/blog/", import.meta.url));
const site = fileURLToPath(new URL("../", import.meta.url));
const maxBytes = 3_000_000;
const dayOf = (date) => new Date(date).toISOString().slice(0, 10);
const escape = (text) => text.replace(/[&<>"{}]/g, (character) => `&#${character.charCodeAt(0)};`);

export const kinds = ["Release", "Research", "Engineering", "Guide"];
const hype = /\b(blazing(?:ly)?|seamless(?:ly)?|revolutionary|game.chang\w+|cutting.edge|unleash\w*|supercharg\w+)\b/gi;
/** Code, which no rule below may touch, or a citation: [@dmd2] or [@dmd2; @sta]. */
const codeOrCitation =
  /(`{3,}|~{3,})[\s\S]*?\n\s*\1|(?<!`)(`+)(?!`)[^\n]*?(?<!`)\2(?!`)|\[(@[\w-]+(?:;\s*@[\w-]+)*)\]/g;
const prose = (body) => body.replace(codeOrCitation, (all, _fence, _ticks, keys) => (keys ? all : ""));
const cited = (body) => [
  ...new Set([...body.matchAll(codeOrCitation)].flatMap(([, , , keys]) => keys?.match(/[\w-]+/g) ?? [])),
];

/** Everything wrong with a post, so its writer can fix it in one pass. */
export function problems(data, body, folder) {
  const found = [];
  if (!data.title) found.push("add a title");
  if (!data.description) found.push("add a description: one or two sentences for the blog index and link previews");
  else if (data.description.length > 220) found.push("shorten the description to 220 characters");
  if (Number.isNaN(Date.parse(data.date))) found.push("add a date, as YYYY-MM-DD");
  if (data.cover && !existsSync(join(folder, data.cover)))
    found.push(`the cover ${data.cover} is not in the post's folder`);
  if (data.kind && !kinds.includes(data.kind)) found.push(`set kind to one of ${kinds.join(", ")}`);
  const text = prose(body);
  if (/^# /m.test(text)) found.push("start sections with ##: the title is the only #");
  const words = new Set([data.title, data.description, text].join(" ").match(hype));
  if (words.size) found.push(`replace ${[...words].join(", ")} with what you measured`);
  const references = data.references ?? {};
  for (const key of cited(body)) if (!references[key]) found.push(`add ${key} to references, or remove [@${key}]`);
  for (const [key, { authors, title, year, url } = {}] of Object.entries(references)) {
    if (!cited(body).includes(key)) found.push(`cite the reference ${key} with [@${key}], or remove it`);
    if (!authors || !title || !year || !url) found.push(`give the reference ${key} its authors, title, year and url`);
  }
  if (/!\[\s*\]\(/.test(body)) found.push("describe every image between the brackets of ![...]");
  const files = folder === blog ? [] : readdirSync(folder, { recursive: true });
  for (const file of files) {
    if (statSync(join(folder, file)).size > maxBytes)
      found.push(`${file} is over ${maxBytes / 1e6} MB: compress it, or link to a copy hosted elsewhere`);
  }
  return found;
}

/** Names in `authors` can be keys of docs/blog/authors.yml. */
function authorsOf(data) {
  const file = join(blog, "authors.yml");
  const known = existsSync(file) ? parse(readFileSync(file, "utf8")) : {};
  const names = [data.authors ?? []].flat();
  return (names.length ? names : ["FastVideo Team"]).map((author) => {
    if (typeof author === "object") return author;
    return known[author] ?? { name: author };
  });
}

/** Turn [@dmd2] into (Yin et al., 2024), linked to a list of references at the end. */
function withReferences(body, references = {}) {
  const keys = cited(body);
  if (!keys.length) return body;
  const linked = body.replace(codeOrCitation, (all, _fence, _ticks, group) => {
    if (!group) return all;
    const links = group.match(/[\w-]+/g).map((key) => {
      const { authors, year } = references[key];
      return `[${escape(authors)}, ${year}](#ref-${key})`;
    });
    return `(${links.join("; ")})`;
  });
  const list = keys.map((key) => {
    const { authors, title, year, url } = references[key];
    return `<li id="ref-${key}">${escape(authors)} (${year}). <a href="${escape(url)}">${escape(title)}</a>.</li>`;
  });
  return `${linked}\n\n## References\n\n<ol class="references not-prose">${list.join("")}</ol>\n`;
}

function citation(data, authors, slug) {
  const key = slug.replaceAll("-", "_") + dayOf(data.date).slice(0, 4);
  return `

## Citation

\`\`\`bibtex
@misc{${key},
  title  = {${data.title}},
  author = {${authors.map((author) => author.name).join(" and ")}},
  year   = {${dayOf(data.date).slice(0, 4)}},
  url    = {https://haoailab.com/FastVideo/blog/${slug}/}
}
\`\`\`
`;
}

/** Check a post, fill in what its writer need not type, and return the finished body. */
export async function preparePost(data, body, rel) {
  const slug = data.slug.split("/").at(-1);
  const bundled = /\/index\.mdx?$/.test(rel);
  const folder = bundled ? join(blog, dirname(rel).replace(/^blog\/?/, "")) : blog;
  const found = problems(data, body, folder);
  if (found.length) throw new Error(`Fix docs/${rel.replace(/\/index\.mdx$/, "")}:\n  - ${found.join("\n  - ")}`);

  data.type = "blog";
  // Our own layout, components/blog/Post.astro, draws everything around the text.
  data.mode = "custom";
  data.minutes = Math.max(1, Math.round(prose(body).split(/\s+/).length / 220));
  body = withReferences(body, data.references);
  delete data.references;
  const authors = authorsOf(data);
  data.authors = authors;
  const places = [join(site, ".generated/covers"), join(site, "public/assets/blog")];
  for (const place of places) {
    await mkdir(place, { recursive: true });
    for (const old of await readdir(place)) if (old.slice(0, -extname(old).length) === slug) await rm(join(place, old));
  }
  if (data.cover) {
    const file = slug + extname(data.cover);
    for (const place of places) await cp(join(folder, data.cover), join(place, file));
    data.seo = { image: `/assets/blog/${file}`, ...data.seo };
  }
  const cite = data.cite ? citation(data, authors, slug) : "";
  delete data.cover;
  delete data.cite;

  return body + cite;
}

export const slugOf = (title) =>
  title
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
