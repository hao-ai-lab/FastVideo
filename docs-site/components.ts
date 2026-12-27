import { defineComponents } from "blume";
import Math from "blume/components/content/Math.astro";

/** Tags any page or post can use, on top of Blume's own. */
export default defineComponents({
  layout: { Layout: "./components/blog/PageShell.astro" },
  mdx: {
    Bars: "./components/blog/Bars.astro",
    Compare: "./components/blog/Compare.astro",
    Figure: "./components/blog/Figure.astro",
    Lines: "./components/blog/Lines.astro",
    Note: "./components/blog/Note.astro",
    Stats: "./components/blog/Stats.astro",
    // Blume adds this by itself only when it finds maths outside dot folders, and our pages are in .generated/.
    Math,
  },
});
