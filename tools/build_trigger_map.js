const fs = require("fs");
const path = require("path");

const sourcePath = process.argv[2];
const outputPaths = process.argv.slice(3);

if (!sourcePath || outputPaths.length === 0) {
  throw new Error(
    "Usage: node build_trigger_map.js <file-list.txt> <output.json> [more outputs]",
  );
}

const lines = fs
  .readFileSync(sourcePath, "utf8")
  .split(/\r?\n/)
  .map((line) => line.trim())
  .filter((line) => /\.safetensors$/i.test(line));

const seen = new Set();
const loras = [];
for (const filename of lines) {
  const key = filename.replaceAll("\\", "/").toLocaleLowerCase("en-US");
  if (!seen.has(key)) {
    seen.add(key);
    loras.push(filename.replaceAll("\\", "/"));
  }
}

loras.sort((left, right) =>
  left.localeCompare(right, "en-US", {
    sensitivity: "base",
    numeric: true,
  }),
);

const mapping = {
  _instructions:
    "Paste each LoRA's activation phrase into its blank value. Use an array when a LoRA needs multiple trigger phrases.",
};
for (const filename of loras) {
  mapping[filename] = "";
}

const json = `${JSON.stringify(mapping, null, 2)}\n`;
for (const outputPath of outputPaths) {
  fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true });
  fs.writeFileSync(outputPath, json, "utf8");
}

console.log(
  JSON.stringify({
    sourceLines: lines.length,
    uniqueLoras: loras.length,
    outputs: outputPaths.map((item) => path.resolve(item)),
  }),
);
