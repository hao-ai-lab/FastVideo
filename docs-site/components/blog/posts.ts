import { getCollection } from "astro:content";
import data from "blume:data";
import { getBlumeCollection } from "blume/runtime";
import { labPosts, type Post } from "../../lib/posts.ts";

/** Every post, newest first: pages under docs/blog/ with `type: blog`, then the ones on the lab blog. */
export async function allPosts(): Promise<Post[]> {
  const routes = new Map(getBlumeCollection(data).map((route) => [route.entryId, route.path]));
  const entries = await getCollection("docs");
  const local = entries.flatMap((entry) => {
    const path = routes.get(entry.id);
    if (entry.data.type !== "blog" || !path) return [];
    return {
      slug: path.split("/").at(-1)!,
      title: entry.data.title,
      date: new Date(entry.data.date).toISOString().slice(0, 10),
      summary: entry.data.description ?? "",
      href: `${import.meta.env.BASE_URL.replace(/\/$/, "")}${path}`,
    };
  });
  return [...local, ...labPosts].sort((a, b) => b.date.localeCompare(a.date));
}

const covers = import.meta.glob<{ default: ImageMetadata }>(
  ["./covers/*.webp", "../../.generated/covers/*.{avif,gif,jpeg,jpg,png,webp}"],
  { eager: true, exhaustive: true },
);

/** The `cover` of a post in docs/blog/, or covers/<slug>.webp for one on the lab blog. Covers are decorative. */
export const coverFor = (slug: string) =>
  Object.entries(covers).find(
    ([path]) =>
      path
        .split("/")
        .at(-1)!
        .replace(/\.\w+$/, "") === slug,
  )?.[1].default;
