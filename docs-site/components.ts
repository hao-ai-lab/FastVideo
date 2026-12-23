import { defineComponents } from "blume";
import Math from "blume/components/content/Math.astro";

/** Tags any page or post can use, on top of Blume's own. */
export default defineComponents({
  mdx: {
    Bars: "./components/blog/Bars.astro",
    Compare: "./components/blog/Compare.astro",
    // Blume adds this by itself only when it finds maths outside dot folders, and our pages are in .generated/.
    Math,
  },
});
