/** What the engine can load, counted from the table in docs/inference/support_matrix.md. */
import matrix from "../../docs/inference/support_matrix.md?raw";

const rows = matrix.split("\n").flatMap((line) => {
  const [, family, ids] = line.match(/^\| ([a-z0-9_]+) \| (`[^|]+)\|/) ?? [];
  // The MMAudio weights are not on Hugging Face yet, so that family counts but its models do not.
  return family ? [{ family, models: ids.match(/`[^`]+`/g)!.filter((id) => !id.includes("MMAudio")) }] : [];
});
if (!rows.length) throw new Error("No models found in docs/inference/support_matrix.md. Has its table changed?");

export const familyCount = new Set(rows.map((row) => row.family)).size;
/** Some models are listed under two spellings of one name, such as LTX2.3 and LTX-2.3. */
export const modelCount = new Set(rows.flatMap((row) => row.models.map((id) => id.replaceAll("-", "")))).size;
