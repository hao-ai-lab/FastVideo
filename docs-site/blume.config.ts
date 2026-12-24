import { defineConfig } from "blume";
import { readFileSync } from "node:fs";

/** scripts/blog.mjs checks these two before Blume sees them. */
const checked = {
  "~standard": { version: 1 as const, vendor: "fastvideo", validate: (value: unknown) => ({ value }) },
};

export default defineConfig({
  title: "FastVideo",
  description: "A unified inference and post-training framework for accelerated video generation.",
  content: { root: ".generated/content", types: { blog: { frontmatter: { kind: checked, minutes: checked } } } },
  logo: { image: "/mark.svg", text: "FastVideo" },
  theme: {
    accent: { light: "#a84a00", dark: "#ffb23e" },
    background: { light: "#fafafa", dark: "#0c0d0f" },
    fonts: { display: "geist", body: "geist", mono: "geist-mono" },
    mode: "system",
  },
  search: {
    popular: [
      { label: "Quick start", href: "/getting_started/quick_start", icon: "rocket" },
      { label: "Fast Models", href: "/fast-models", icon: "boxes" },
      { label: "Installation", href: "/getting_started/installation", icon: "download" },
      { label: "Supported models", href: "/inference/support_matrix", icon: "video" },
      { label: "Python API", href: "/api", icon: "code" },
    ],
  },
  navigation: {
    actions: [
      { label: "About", href: "/about" },
      { label: "Hugging Face", href: "https://huggingface.co/FastVideo" },
      { label: "GitHub", href: "https://github.com/hao-ai-lab/FastVideo" },
    ],
    tabs: [
      { label: "Docs", path: "/", href: "/overview" },
      { label: "Cookbook", path: "/cookbook" },
      { label: "Blog", path: "/blog" },
    ],
    sidebar: { items: JSON.parse(readFileSync(new URL("./.generated/navigation.json", import.meta.url), "utf8")) },
  },
  footer: {
    links: [
      { label: "Docs", href: "/overview" },
      { label: "Blog", href: "/blog" },
      { label: "Contributing", href: "/contributing/overview" },
      { label: "Built on FastVideo", href: "/used-by" },
      { label: "Impact", href: "/impact" },
      { label: "About", href: "/about" },
      { label: "Brand guide", href: "/design" },
      { label: "Hugging Face", href: "https://huggingface.co/FastVideo" },
      { label: "Hao AI Lab", href: "https://haoailab.com/" },
    ],
    socials: {
      x: "https://x.com/haoailab",
      github: "https://github.com/hao-ai-lab/FastVideo",
      slack: "https://join.slack.com/t/fastvideo/shared_invite/zt-4heayzk81-lOkgpvJRoceuZjNP7pXxJA",
    },
  },
  // Blume's own pair has an orange and a grey that are too pale to read. theme.css darkens one more grey.
  markdown: { code: { theme: { light: "github-light-default", dark: "github-dark-default" } } },
  // Keep the production prefix in local builds so asset-path regressions are visible.
  deployment: { site: "https://haoailab.com", base: "/FastVideo" },
  seo: { robots: true, sitemap: true, og: { enabled: false } },
});
