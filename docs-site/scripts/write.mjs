/** Preview the site and rebuild posts on every save, drafts included: npm run write */
import { spawn } from "node:child_process";
import { mkdirSync, watch } from "node:fs";

import { blog } from "./blog.mjs";
import { transferBlog } from "./transfer-docs.mjs";

mkdirSync(blog, { recursive: true });
const server = spawn("npx", ["blume", "dev", ...process.argv.slice(2)], { stdio: "inherit" });
server.on("exit", (code) => process.exit(code ?? 0));

let timer;
let last = Promise.resolve();
const rebuild = () => {
  last = last.then(transferBlog).catch((error) => console.error(`\n${error.message}\n`));
};
watch(blog, { recursive: true }, () => {
  clearTimeout(timer);
  timer = setTimeout(rebuild, 100);
});
