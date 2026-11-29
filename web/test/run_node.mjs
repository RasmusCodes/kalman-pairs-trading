// Node runner for the browser-engine parity check (used in CI): node web/test/run_node.mjs
import { readFileSync } from "node:fs";
import { runParity } from "./parity.mjs";

const data = JSON.parse(readFileSync(new URL("./parity.json", import.meta.url), "utf-8"));
const res = runParity(data);
const bad = res.filter((r) => !r.ok);
console.log(`${res.length - bad.length}/${res.length} parity checks pass`);
if (bad.length) {
  console.log(JSON.stringify(bad, null, 1));
  process.exit(1);
}
