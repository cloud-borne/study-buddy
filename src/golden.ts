import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";

mkdirSync("data", { recursive: true });

type Golden = { question: string; answer: string; source: string };
const golden: Golden[] = [];
const re = /<details>\s*<summary>([\s\S]*?)<\/summary>([\s\S]*?)<\/details>/g;

for (const file of readdirSync("corpus").filter((f) => f.endsWith(".md"))) {
  const md = readFileSync(`corpus/${file}`, "utf8");
  for (const m of md.matchAll(re)) {
    const question = m[1].trim();
    const answer = m[2].trim();
    if (question.endsWith("?")) golden.push({ question, answer, source: file });
  }
}

writeFileSync("data/golden.json", JSON.stringify(golden, null, 2));
console.log(`${golden.length} golden questions written to data/golden.json`);
const bySource = golden.reduce<Record<string, number>>((acc, g) => {
  acc[g.source] = (acc[g.source] ?? 0) + 1;
  return acc;
}, {});
console.table(bySource);
