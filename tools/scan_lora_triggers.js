const fs = require("fs");
const path = require("path");

const loraRoot = process.argv[2];
const mappingPath = process.argv[3];
const reportPath = process.argv[4];

if (!loraRoot || !mappingPath || !reportPath) {
  throw new Error(
    "Usage: node scan_lora_triggers.js <lora-folder> <mapping.json> <report.json>",
  );
}

const TRIGGER_KEYS = [
  "triggerwords",
  "triggerword",
  "trainedwords",
  "trainedword",
  "activationtext",
  "activationtag",
  "triggerphrase",
  "modelspectriggerwords",
  "modelspectriggerphrase",
];

function normalizedKey(value) {
  return String(value).toLowerCase().replace(/[^a-z0-9]/g, "");
}

function triggerText(value) {
  if (value == null) return "";
  if (typeof value === "string") {
    const text = value.trim();
    if (text.startsWith("[") || text.startsWith("{")) {
      try {
        return triggerText(JSON.parse(text));
      } catch {
        return text;
      }
    }
    return text;
  }
  if (Array.isArray(value)) {
    return value.map(triggerText).filter(Boolean).join(", ");
  }
  return "";
}

function findByNormalizedKey(value, wanted, currentPath = "") {
  if (!value || typeof value !== "object") return null;
  if (Array.isArray(value)) {
    for (let index = 0; index < value.length; index += 1) {
      const found = findByNormalizedKey(
        value[index],
        wanted,
        `${currentPath}[${index}]`,
      );
      if (found) return found;
    }
    return null;
  }

  for (const [key, item] of Object.entries(value)) {
    if (normalizedKey(key) === wanted) {
      const text = triggerText(item);
      if (text) {
        return {
          text,
          keyPath: currentPath ? `${currentPath}.${key}` : key,
        };
      }
    }
  }

  for (const [key, item] of Object.entries(value)) {
    const found = findByNormalizedKey(
      item,
      wanted,
      currentPath ? `${currentPath}.${key}` : key,
    );
    if (found) return found;
  }
  return null;
}

function findExplicitTrigger(value) {
  for (const key of TRIGGER_KEYS) {
    const found = findByNormalizedKey(value, key);
    if (found) return found;
  }
  return null;
}

function readSafeTensorMetadata(filePath) {
  const file = fs.openSync(filePath, "r");
  try {
    const lengthBuffer = Buffer.alloc(8);
    const bytesRead = fs.readSync(file, lengthBuffer, 0, 8, 0);
    if (bytesRead !== 8) throw new Error("File is shorter than 8 bytes.");
    const headerLength = Number(lengthBuffer.readBigUInt64LE());
    if (
      !Number.isSafeInteger(headerLength) ||
      headerLength <= 0 ||
      headerLength > 128 * 1024 * 1024
    ) {
      throw new Error(`Invalid SafeTensors header length: ${headerLength}`);
    }
    const headerBuffer = Buffer.alloc(headerLength);
    const headerBytes = fs.readSync(file, headerBuffer, 0, headerLength, 8);
    if (headerBytes !== headerLength) {
      throw new Error("SafeTensors header is truncated.");
    }
    const header = JSON.parse(headerBuffer.toString("utf8").trim());
    return header.__metadata__ || {};
  } finally {
    fs.closeSync(file);
  }
}

function readJson(filePath) {
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8").replace(/^\uFEFF/, ""));
  } catch {
    return null;
  }
}

function sidecarCandidates(filePath) {
  const extension = path.extname(filePath);
  const base = filePath.slice(0, -extension.length);
  return [
    `${base}.metadata.json`,
    `${filePath}.metadata.json`,
    `${base}.civitai.info`,
    `${base}.json`,
    `${base}.info`,
    `${base}.trigger.txt`,
  ];
}

function findSidecarTrigger(filePath) {
  for (const candidate of sidecarCandidates(filePath)) {
    if (!fs.existsSync(candidate) || !fs.statSync(candidate).isFile()) continue;
    if (candidate.toLowerCase().endsWith(".trigger.txt")) {
      const text = fs.readFileSync(candidate, "utf8").replace(/^\uFEFF/, "").trim();
      if (text) {
        return {
          text,
          source: `sidecar: ${path.basename(candidate)}`,
          keyPath: "text file",
        };
      }
      continue;
    }
    const data = readJson(candidate);
    const found = findExplicitTrigger(data);
    if (found) {
      return {
        ...found,
        source: `sidecar: ${path.basename(candidate)}`,
      };
    }
  }
  return null;
}

function parseMaybeJson(value) {
  if (typeof value !== "string") return value;
  try {
    return JSON.parse(value);
  } catch {
    return null;
  }
}

function frequencyCandidates(metadata, limit = 5) {
  const raw =
    metadata.ss_tag_frequency ??
    metadata["ss_tag_frequency"] ??
    metadata.tag_frequency;
  const value = parseMaybeJson(raw) ?? raw;
  const totals = new Map();

  function collect(item) {
    if (Array.isArray(item)) {
      for (const child of item) collect(child);
      return;
    }
    if (!item || typeof item !== "object") return;
    for (const [key, child] of Object.entries(item)) {
      if (typeof child === "number" && Number.isFinite(child)) {
        const tag = key.trim();
        if (tag) totals.set(tag, (totals.get(tag) || 0) + child);
      } else {
        collect(child);
      }
    }
  }

  collect(value);
  return [...totals.entries()]
    .sort((left, right) => right[1] - left[1])
    .slice(0, limit)
    .map(([tag, frequency]) => ({ tag, frequency }));
}

function enumerateLoras(folder) {
  const output = [];
  for (const entry of fs.readdirSync(folder, { withFileTypes: true })) {
    const fullPath = path.join(folder, entry.name);
    if (entry.isDirectory()) {
      output.push(...enumerateLoras(fullPath));
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith(".safetensors")) {
      output.push(fullPath);
    }
  }
  return output;
}

const files = enumerateLoras(loraRoot).sort((left, right) =>
  left.localeCompare(right, "en-US", { sensitivity: "base", numeric: true }),
);

const mapping = {
  _instructions:
    "Triggers were auto-filled only from explicit SafeTensors or sidecar metadata. Blank entries need manual review.",
};
const entries = [];

for (const filePath of files) {
  const relativePath = path
    .relative(loraRoot, filePath)
    .split(path.sep)
    .join("/");
  const entry = {
    lora: relativePath,
    triggerWords: "",
    source: "not found",
    keyPath: "",
    frequencyCandidates: [],
    metadataKeys: [],
    error: "",
  };

  try {
    const metadata = readSafeTensorMetadata(filePath);
    entry.metadataKeys = Object.keys(metadata).sort();

    const sidecar = findSidecarTrigger(filePath);
    const embedded = findExplicitTrigger(metadata);
    const resolved = sidecar || (embedded && {
      ...embedded,
      source: "embedded SafeTensors metadata",
    });

    if (resolved) {
      entry.triggerWords = resolved.text;
      entry.source = resolved.source;
      entry.keyPath = resolved.keyPath;
    } else {
      entry.frequencyCandidates = frequencyCandidates(metadata);
      if (entry.frequencyCandidates.length === 1) {
        entry.triggerWords = entry.frequencyCandidates[0].tag;
        entry.source = "embedded ss_tag_frequency (single training tag)";
        entry.keyPath = "ss_tag_frequency";
      }
    }
  } catch (error) {
    entry.error = error instanceof Error ? error.message : String(error);
  }

  mapping[relativePath] = entry.triggerWords;
  entries.push(entry);
}

const summary = {
  scanned: entries.length,
  explicitMetadataTriggers: entries.filter(
    (entry) => entry.triggerWords && !entry.source.includes("ss_tag_frequency"),
  ).length,
  singleTrainingTagTriggers: entries.filter((entry) =>
    entry.source.includes("ss_tag_frequency"),
  ).length,
  totalTriggersFilled: entries.filter((entry) => entry.triggerWords).length,
  unresolved: entries.filter((entry) => !entry.triggerWords && !entry.error).length,
  filesWithFrequencyCandidates: entries.filter(
    (entry) => entry.frequencyCandidates.length,
  ).length,
  errors: entries.filter((entry) => entry.error).length,
};

fs.writeFileSync(mappingPath, `${JSON.stringify(mapping, null, 2)}\n`, "utf8");
fs.writeFileSync(
  reportPath,
  `${JSON.stringify({ summary, entries }, null, 2)}\n`,
  "utf8",
);
console.log(JSON.stringify(summary));
