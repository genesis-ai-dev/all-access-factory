import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  registerAppResource,
  registerAppTool,
  RESOURCE_MIME_TYPE,
} from "@modelcontextprotocol/ext-apps/server";
import { z } from "zod";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = path.resolve(__dirname, "..");

const FACTORY_ROOT =
  process.env.ROSETTA_FACTORY_ROOT ||
  "/Users/ryderwishart/frontierrnd/all-access-factory";
const HUB_API_BASE =
  process.env.ROSETTA_API_BASE || "https://ai.frontierrnd.com";
const LAUNCH_SCRIPT = path.join(FACTORY_ROOT, "scripts", "launch_language.py");
const MOONSHOT_PATH = path.join(FACTORY_ROOT, "panels", "moonshot_10.json");
const SCORED_PATH = path.join(
  FACTORY_ROOT,
  "data",
  "catalogs",
  "aag_scored_candidates.json",
);
const GLOTTOLOG_PATH = path.join(
  FACTORY_ROOT,
  "data",
  "catalogs",
  "glottolog_languages.csv",
);
const JP_PATH = path.join(
  FACTORY_ROOT,
  "data",
  "catalogs",
  "jp_all_languages.csv",
);

const APP_URI = "ui://project-rosetta/launcher.html";

const PANE_META = {
  ui: { resourceUri: APP_URI },
  "com.google.antigravity/ui": {
    entrypoints: [
      { type: "aux_pane", title: "Project Rosetta" },
      { type: "global", title: "Project Rosetta" },
    ],
  },
};

const MODEL_AND_APP_META = {
  ui: { visibility: ["model" as const, "app" as const] },
};

function parseDataDir(): string {
  for (const arg of process.argv.slice(2)) {
    if (arg.startsWith("--data-dir=")) return arg.slice("--data-dir=".length);
    if (arg.startsWith("--data_dir=")) return arg.slice("--data_dir=".length);
  }
  if (process.env.PLUGIN_DATA) return process.env.PLUGIN_DATA;
  return path.join(PLUGIN_ROOT, ".data");
}

const DATA_DIR = parseDataDir();
const JOBS_DIR = path.join(DATA_DIR, "jobs");

function ensureJobsDir(): void {
  fs.mkdirSync(JOBS_DIR, { recursive: true });
}

interface CandidateRow {
  iso3: string;
  name: string;
  tier: number;
  tier_label: string;
  country: string;
  region: string;
  population: number;
  opsec_tier: string;
  score: number | null;
  ebible_ot: number;
  ebible_nt: number;
  bb_filesets: number;
  in_opus: boolean;
  in_door43: boolean;
  in_moonshot: boolean;
  has_local_seed: boolean;
  hub_status: string | null;
  hub_stage: string | null;
  green_pct: number | null;
  pilot_role: string | null;
}

interface JobRecord {
  job_id: string;
  iso3: string;
  name: string;
  mode: string;
  pid: number | null;
  status: string;
  stage: string;
  progress_pct: number;
  started_at: string;
  updated_at: string;
  log_path: string;
  job_file: string;
  hub_synced: boolean;
  error: string | null;
  steps?: Array<{ name: string; status: string; detail?: string; at?: string }>;
  counts?: Record<string, number>;
}

interface PipelineStage {
  key: "harvest" | "prep" | "qlora" | "draft" | "qa" | "aquilla";
  label: string;
  status: "done" | "active" | "blocked" | "pending";
  metric: string;
  detail: string;
}

interface SampleSentence {
  ref: string;
  target: string;
  sourceEn: string;
  origin: string;
  kind: "ai_draft" | "human_scripture" | "parallel";
  dialect?: string;
  modality?: string;
}

interface HarvestSourceRecord {
  id: string;
  title: string;
  channel: string;
  license: string;
  status:
    | "verified_open"
    | "transcribing"
    | "queued"
    | "quarantined_license"
    | "quarantined_dialect";
  dialect?: string;
  script?: string;
  modality?: string;
  records?: number;
  url?: string;
  notes?: string;
}

interface HarvestEvent {
  at: string;
  step: string;
  status: "ok" | "running" | "warn" | "quarantined" | "error";
  message: string;
  delta?: string;
  agent?: string;
}

interface ShuntSummary {
  meanWin3Iso: number;
  meanTermConsistency: number;
  meanFastNat: number;
  remaskTargets: number;
  totalAiVerses: number;
  remaskPct: number;
  epistemicGapVerses: number;
  cloningViolations: number;
  worstBooks: Array<{ book: string; win3Iso: number; remaskCount: number }>;
  briefText: string | null;
}

interface ActiveLanguagePipeline {
  iso3: string;
  name: string;
  country: string;
  tier: number;
  population: number;
  opsec_tier: string;
  overallStatus:
    | "needs_corpus"
    | "in_progress"
    | "drafted"
    | "aquilla_live"
    | "running"
    | "failed";
  stageLabel: string;
  progressPct: number;
  orchestrator: {
    mode: "neon_running" | "script_running" | "idle";
    label: string;
    detail: string;
    conversationId?: string;
  };
  counts: {
    scriptureVerses: number;
    aiDraftedVerses: number;
    targetVerses: number;
    parallelPairs: number;
    opusPairs: number;
    monoLines: number;
    lexiconEntries: number;
    audioFilesets: number;
    greenPct: number | null;
    heldoutChrf: number | null;
    captchaPassPct: number | null;
    captchaRejectPct: number | null;
  };
  stages: PipelineStage[];
  diagnosis: string;
  nextAction: string;
  samples: SampleSentence[];
  sources: HarvestSourceRecord[];
  harvestFeed: HarvestEvent[];
  creativeHarvestActive: boolean;
  aquillaUrl: string | null;
  latestJob: {
    jobId: string;
    mode: string;
    status: string;
    stage: string;
    updatedAt: string;
  } | null;
  shuntSummary?: ShuntSummary | null;
}

interface NeonConversation {
  id: string;
  title: string;
  runState: string;
  tags: string[];
  updateTime: string;
}

function isPidAlive(pid: number | null): boolean {
  if (!pid || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

function listJobs(): JobRecord[] {
  ensureJobsDir();
  const files = fs
    .readdirSync(JOBS_DIR)
    .filter((f) => f.endsWith(".json"))
    .sort()
    .reverse();

  const out: JobRecord[] = [];
  for (const f of files.slice(0, 30)) {
    const full = path.join(JOBS_DIR, f);
    try {
      const parsed = JSON.parse(fs.readFileSync(full, "utf8")) as JobRecord;
      if (parsed.status === "running" && parsed.pid && !isPidAlive(parsed.pid)) {
        parsed.status = parsed.progress_pct >= 100 ? "completed" : "exited";
      }
      out.push(parsed);
    } catch {
      // ignore malformed job file
    }
  }
  out.sort((a, b) => (b.started_at || "").localeCompare(a.started_at || ""));
  return out;
}

function tailLog(logPath: string, maxLines = 80): string {
  if (!logPath || !fs.existsSync(logPath)) return "";
  try {
    const raw = fs.readFileSync(logPath, "utf8");
    const lines = raw.split(/\r?\n/);
    return lines.slice(-maxLines).join("\n");
  } catch {
    return "";
  }
}

function readJsonSafe(filePath: string): Record<string, unknown> | null {
  if (!fs.existsSync(filePath)) return null;
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8")) as Record<string, unknown>;
  } catch {
    return null;
  }
}

function readFirstLines(
  filePath: string,
  maxBytes = 131072,
  maxLines = 400,
  startOffset = 0,
): string[] {
  if (!fs.existsSync(filePath)) return [];
  let fd: number | null = null;
  try {
    const stat = fs.statSync(filePath);
    if (stat.size <= 0 || startOffset >= stat.size) return [];
    const bytesToRead = Math.min(maxBytes, stat.size - startOffset);
    const buf = Buffer.allocUnsafe(bytesToRead);
    fd = fs.openSync(filePath, "r");
    const readBytes = fs.readSync(fd, buf, 0, bytesToRead, startOffset);
    let text = buf.subarray(0, readBytes).toString("utf8");
    if (startOffset > 0) {
      const nl = text.indexOf("\n");
      text = nl >= 0 ? text.slice(nl + 1) : "";
    }
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    return lines.slice(0, maxLines);
  } catch {
    return [];
  } finally {
    if (fd !== null) {
      try {
        fs.closeSync(fd);
      } catch {
        // ignore close error
      }
    }
  }
}

function isObsStubOnly(langDir: string): boolean {
  const monoPath = path.join(langDir, "seed_monolingual.txt");
  if (!fs.existsSync(monoPath)) return false;
  const lines = readFirstLines(monoPath, 8192, 20);
  if (lines.length === 0) return false;
  const joined = lines.join(" ").toLowerCase();
  return (
    joined.includes("this version of obs is video only") ||
    joined.includes("this version of obs is audio only")
  ) && lines.length <= 5;
}

function extractSampleSentences(
  iso3: string,
  langDir: string,
  runDir: string,
): SampleSentence[] {
  const aiSamples: SampleSentence[] = [];
  const humanFallback: SampleSentence[] = [];

  for (const fname of [
    "whole_bible_v2_bt.jsonl",
    "whole_bible_v1.jsonl",
    "draft_ot_ckpt.jsonl",
  ]) {
    const fp = path.join(runDir, fname);
    if (!fs.existsSync(fp)) continue;
    let statSize = 0;
    try {
      statSize = fs.statSync(fp).size;
    } catch {
      continue;
    }
    const offsets =
      statSize > 262144
        ? [Math.floor(statSize * 0.25), Math.floor(statSize * 0.5), 0]
        : [0];
    for (const off of offsets) {
      const lines = readFirstLines(fp, 131072, 250, off);
      for (const line of lines) {
        try {
          const row = JSON.parse(line) as Record<string, unknown>;
          const target = String(
            row[iso3] || row.target || row.draft || "",
          ).trim();
          if (!target) continue;
          const ref = String(row.vref || "").trim();
          const sourceEn = String(row.source_en || "").trim();
          const prov = String(row.provenance || fname).trim();
          const isHuman = prov === "human_open_ebible";
          const item: SampleSentence = {
            ref,
            target,
            sourceEn,
            origin: prov,
            kind: isHuman ? "human_scripture" : "ai_draft",
          };
          if (!isHuman && aiSamples.length < 3) {
            if (!aiSamples.some((s) => s.ref === ref && s.target === target)) {
              aiSamples.push(item);
            }
          } else if (isHuman && humanFallback.length < 3) {
            if (!humanFallback.some((s) => s.ref === ref && s.target === target)) {
              humanFallback.push(item);
            }
          }
          if (aiSamples.length >= 3) return aiSamples;
        } catch {
          // skip truncated line
        }
      }
    }
  }
  if (aiSamples.length > 0) return aiSamples;
  if (humanFallback.length > 0) return humanFallback;

  const scripturePath = path.join(langDir, "seed_scripture.jsonl");
  for (const line of readFirstLines(scripturePath, 65536, 40)) {
    try {
      const row = JSON.parse(line) as Record<string, unknown>;
      const target = String(row.target || "").trim();
      if (!target) continue;
      humanFallback.push({
        ref: String(row.vref || "").trim(),
        target,
        sourceEn: String(row.source_en || "").trim(),
        origin: String(row.origin || "scripture").trim(),
        kind: "human_scripture",
      });
      if (humanFallback.length >= 3) return humanFallback;
    } catch {
      // skip
    }
  }

  const parallelPath = path.join(langDir, "seed_parallel.jsonl");
  const parallelSamples: SampleSentence[] = [];
  for (const line of readFirstLines(parallelPath, 65536, 40)) {
    try {
      const row = JSON.parse(line) as Record<string, unknown>;
      const target = String(row.target || "").trim();
      if (!target) continue;
      parallelSamples.push({
        ref: String(row.vref || row.ref || row.origin || "parallel").trim(),
        target,
        sourceEn: String(row.source_en || "").trim(),
        origin: String(row.origin || "parallel").trim(),
        kind: "parallel",
        dialect: row.dialect ? String(row.dialect) : undefined,
        modality: row.modality ? String(row.modality) : undefined,
      });
      if (parallelSamples.length >= 3) return parallelSamples;
    } catch {
      // skip
    }
  }
  return parallelSamples;
}

function loadSourcesInventory(langDir: string): HarvestSourceRecord[] {
  const fp = path.join(langDir, "sources_inventory.json");
  if (!fs.existsSync(fp)) return [];
  try {
    const raw = JSON.parse(fs.readFileSync(fp, "utf8")) as
      | HarvestSourceRecord[]
      | { sources?: HarvestSourceRecord[] };
    if (Array.isArray(raw)) return raw;
    if (Array.isArray(raw?.sources)) return raw.sources;
    return [];
  } catch {
    return [];
  }
}

function loadHarvestFeed(langDir: string, limit = 12): HarvestEvent[] {
  const fp = path.join(langDir, "harvest_ledger.jsonl");
  if (!fs.existsSync(fp)) return [];
  try {
    const raw = fs.readFileSync(fp, "utf8");
    const lines = raw.split(/\r?\n/).filter((l) => l.trim().length > 0);
    const tail = lines.slice(-limit).reverse();
    const events: HarvestEvent[] = [];
    for (const line of tail) {
      try {
        events.push(JSON.parse(line) as HarvestEvent);
      } catch {
        // skip malformed line
      }
    }
    return events;
  } catch {
    return [];
  }
}

async function listNeonConversations(): Promise<NeonConversation[]> {
  const lsAddr = process.env.ANTIGRAVITY_LS_ADDRESS;
  const csrf = process.env.ANTIGRAVITY_CSRF_TOKEN;
  if (!lsAddr || !csrf) return [];
  try {
    const res = await fetch(
      `http://${lsAddr}/product.v1.ConversationService/ListConversations`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Connect-Protocol-Version": "1",
          "x-antigravity-csrf-token": csrf,
        },
        body: JSON.stringify({ pageSize: 30, tags: ["project-rosetta"] }),
        signal: AbortSignal.timeout(1500),
      },
    );
    if (!res.ok) return [];
    const data = (await res.json()) as {
      conversations?: Array<Record<string, unknown>>;
    };
    return (data.conversations || []).map((c) => {
      const meta = (c.metadata || {}) as Record<string, unknown>;
      const ann = (c.annotations || {}) as Record<string, unknown>;
      const st = (c.state || {}) as Record<string, unknown>;
      const tags = [
        ...((Array.isArray(meta.tags) ? meta.tags : []) as string[]),
        ...((Array.isArray(ann.tags) ? ann.tags : []) as string[]),
      ];
      return {
        id: String(c.id || ""),
        title: String(ann.title || st.summary || ""),
        runState: String(st.runState || "RUN_STATE_IDLE"),
        tags,
        updateTime: String(st.updateTime || ""),
      };
    });
  } catch {
    return [];
  }
}

function fmtCompact(n: number): string {
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

export function readShuntSummary(runDir: string): ShuntSummary | null {
  const plan = readJsonSafe(path.join(runDir, "shunt_plan.json"));
  const briefPath = path.join(runDir, "shunt_brief.md");
  let briefText: string | null = null;
  if (fs.existsSync(briefPath)) {
    try {
      const txt = fs.readFileSync(briefPath, "utf8").trim();
      if (txt) briefText = txt;
    } catch {
      briefText = null;
    }
  }
  const agg = (plan?.aggregate || null) as Record<string, unknown> | null;
  if (!agg && !briefText) return null;
  const rawBooks = Array.isArray(plan?.books)
    ? (plan.books as Array<Record<string, unknown>>)
    : [];
  const worstBooks = [...rawBooks]
    .sort((a, b) => {
      const ma = (a.metrics || {}) as Record<string, unknown>;
      const mb = (b.metrics || {}) as Record<string, unknown>;
      return Number(ma.mean_win3_iso || 0) - Number(mb.mean_win3_iso || 0);
    })
    .slice(0, 5)
    .map((b) => {
      const m = (b.metrics || {}) as Record<string, unknown>;
      return {
        book: String(b.book || ""),
        win3Iso: Number(m.mean_win3_iso || 0),
        remaskCount: Number(m.remask_target_count || 0),
      };
    });
  return {
    meanWin3Iso: Number(agg?.mean_win3_iso || 0),
    meanTermConsistency: Number(agg?.mean_term_consistency || 0),
    meanFastNat: Number(agg?.mean_fastnat || 0),
    remaskTargets: Number(agg?.total_remask_targets || 0),
    totalAiVerses: Number(agg?.total_ai_verses || 0),
    remaskPct: Number(agg?.remask_pct || 0),
    epistemicGapVerses: Number(agg?.total_epistemic_gap_verses || 0),
    cloningViolations: Number(agg?.total_cloning_violations || 0),
    worstBooks,
    briefText,
  };
}

function buildActivePipelines(
  hubLangs: Map<string, Record<string, unknown>>,
  jobs: JobRecord[],
  neonConvs: NeonConversation[],
): ActiveLanguagePipeline[] {
  const catalog = loadBaseCatalog();
  const catalogByIso = new Map(catalog.map((c) => [c.iso3, c]));
  const activeIsos = new Set<string>();

  for (const [iso, row] of hubLangs.entries()) {
    const st = String(row.status || "");
    if (st && st !== "queued") activeIsos.add(iso);
  }
  const langsRoot = path.join(FACTORY_ROOT, "data", "languages");
  if (fs.existsSync(langsRoot)) {
    for (const entry of fs.readdirSync(langsRoot, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const iso = entry.name.toLowerCase();
      if (fs.existsSync(path.join(langsRoot, iso, "seed_manifest.json"))) {
        activeIsos.add(iso);
      }
    }
  }
  for (const j of jobs) {
    if (j.iso3) activeIsos.add(j.iso3.toLowerCase());
  }

  const out: ActiveLanguagePipeline[] = [];
  for (const iso of activeIsos) {
    const cat = catalogByIso.get(iso);
    const hub = hubLangs.get(iso);
    const langJobs = jobs.filter((j) => j.iso3.toLowerCase() === iso);
    const latestJob = langJobs[0] || null;
    const runningJob = langJobs.find(
      (j) => j.status === "running" || j.status === "starting",
    );

    const langDir = path.join(FACTORY_ROOT, "data", "languages", iso);
    const runDir = path.join(FACTORY_ROOT, "runs", `${iso}_pilot`);
    const manifest = readJsonSafe(path.join(langDir, "seed_manifest.json"));
    const mCounts = ((manifest?.counts || {}) as Record<string, unknown>);
    const qaSummary = readJsonSafe(path.join(runDir, "qa_audit_v2_summary.json"));
    const captchaReport = readJsonSafe(path.join(runDir, "rosetta_captcha_report.json"));
    const shuntSummary = readShuntSummary(runDir);

    const obsStub = isObsStubOnly(langDir);
    const sources = loadSourcesInventory(langDir);
    const harvestFeed = loadHarvestFeed(langDir, 12);
    const latestEvent = harvestFeed[0];
    const creativeHarvestActive = Boolean(
      latestEvent &&
        latestEvent.status === "running" &&
        latestEvent.at &&
        Date.now() - Date.parse(latestEvent.at) < 10 * 60 * 1000,
    );

    const scriptureVerses = Math.max(
      Number(mCounts.scripture_verses || 0),
      Number(hub?.verses_human_spine || 0),
    );
    const parallelPairs = Number(mCounts.total_parallel_pairs || 0);
    const opusPairs = Number(mCounts.opus_pairs || 0);
    const rawMonoLines = Number(mCounts.total_monolingual_lines || 0);
    const monoLines = obsStub && rawMonoLines <= 2 ? 0 : rawMonoLines;
    const lexiconEntries = Number(mCounts.pmi_lexicon_entries || 0);
    const openMediaSources = sources.filter(
      (src) =>
        (src.status === "verified_open" || src.status === "transcribing") &&
        /(audio|video)/i.test(src.modality || ""),
    ).length;
    const audioFilesets =
      Number(mCounts.bible_brain_audio_filesets || 0) + openMediaSources;

    const qaAi = (qaSummary?.ai_ot_verses || {}) as Record<string, unknown>;
    const qaWhole = (qaSummary?.whole_bible || {}) as Record<string, unknown>;
    const aiDraftedVerses = Math.max(
      Number(hub?.verses_ai_drafted || 0),
      Number(qaAi.n || 0),
    );
    const targetVerses = Number(hub?.verses_total_target || 31102);

    const greenPct =
      typeof hub?.green_pct === "number"
        ? hub.green_pct
        : typeof qaWhole.green_pct === "number"
          ? qaWhole.green_pct
          : null;
    const heldoutChrf =
      typeof hub?.heldout_chrf === "number" ? hub.heldout_chrf : null;
    const capGreen = (captchaReport?.ai_ot_v2_green_only || {}) as Record<string, unknown>;
    const capAnti = (captchaReport?.anti_cheat_proof || {}) as Record<string, unknown>;
    const captchaPassPct =
      typeof hub?.captcha_pass_pct === "number"
        ? hub.captcha_pass_pct
        : typeof capGreen.all_3_captchas_pass_pct === "number"
          ? capGreen.all_3_captchas_pass_pct
          : null;
    const captchaRejectPct =
      typeof hub?.captcha_reject_pct === "number"
        ? hub.captcha_reject_pct
        : typeof capAnti.captcha2_rejection_rate_pct === "number"
          ? capAnti.captcha2_rejection_rate_pct
          : null;

    const aquillaUrl = hub?.aquilla_url ? String(hub.aquilla_url) : null;
    const dmmKitExists = fs.existsSync(
      path.join(runDir, `dmm_dbs_kit_${iso}.md`),
    );
    const splitsDir = path.join(langDir, "splits");
    const hasSplits =
      fs.existsSync(splitsDir) && fs.readdirSync(splitsDir).length > 0;
    const hasOno = fs.existsSync(path.join(langDir, "onomasticon_profile.json"));
    const hasEvalTest = fs.existsSync(path.join(runDir, "eval_test_1028.jsonl"));
    const hasDraftFile =
      fs.existsSync(path.join(runDir, "whole_bible_v2_bt.jsonl")) ||
      fs.existsSync(path.join(runDir, "whole_bible_v1.jsonl")) ||
      fs.existsSync(path.join(runDir, "draft_ot_ckpt.jsonl"));

    const usableCorpus =
      scriptureVerses > 0 || parallelPairs > 0 || monoLines >= 20;
    const harvestBlocked =
      Boolean(manifest) && !usableCorpus && !runningJob && !creativeHarvestActive;

    const harvestStage: PipelineStage = {
      key: "harvest",
      label: "1. Harvest",
      status:
        creativeHarvestActive ||
        (runningJob && ["init", "harvest"].includes(runningJob.stage))
          ? "active"
          : harvestBlocked
            ? "blocked"
            : manifest
              ? "done"
              : "pending",
      metric:
        scriptureVerses > 0 || parallelPairs > 0
          ? `${fmtCompact(scriptureVerses)}v · ${fmtCompact(parallelPairs)}p`
          : obsStub
            ? "0v · OBS stub"
            : manifest
              ? "0v · 0p"
              : "Pending",
      detail: harvestBlocked
        ? "0 scripture verses, 0 OPUS pairs, 0 audio filesets"
        : `${scriptureVerses.toLocaleString()} scripture, ${parallelPairs.toLocaleString()} parallel, ${audioFilesets} audio`,
    };

    const prepStage: PipelineStage = {
      key: "prep",
      label: "2. Split & Grammar",
      status:
        runningJob && ["split", "public_docs", "onomasticon"].includes(runningJob.stage)
          ? "active"
          : hasSplits || hasOno
            ? "done"
            : harvestBlocked
              ? "blocked"
              : "pending",
      metric:
        hasSplits && hasOno
          ? "Splits + Ono"
          : hasSplits
            ? "Splits Ready"
            : harvestBlocked
              ? "Skipped (0 text)"
              : "Pending",
      detail: hasSplits
        ? `Zero-leakage splits built${hasOno ? " + onomasticon" : ""}`
        : "Waiting for usable parallel/scripture seed",
    };

    const qloraDone =
      heldoutChrf !== null || aiDraftedVerses > 0 || hasEvalTest;
    const mtobReport = readJsonSafe(
      path.join(FACTORY_ROOT, "runs", `${iso}_mtob`, "mtob_readiness_report.json"),
    );
    const mtobMetrics = (mtobReport?.test_metrics || {}) as Record<string, unknown>;
    const qloraStage: PipelineStage = {
      key: "qlora",
      label: "3. Dual QLoRA",
      status: qloraDone ? "done" : mtobReport ? "active" : "pending",
      metric:
        heldoutChrf !== null
          ? `${heldoutChrf} chrF++`
          : qloraDone
            ? "Trained"
            : mtobReport
              ? `MTOB (${Number(mtobReport.train_count || 0)}p)`
              : "Not started",
      detail: qloraDone
        ? "Forward + blind reverse QLoRA adapters trained on hermes-linux"
        : mtobReport
          ? `MTOB diagnostics ready (sim=${mtobMetrics.mean_retrieval_top1_sim ?? "—"}, IBM1 recall=${mtobMetrics.mean_ibm1_src_recall ?? "—"}); need ${Number(mtobReport.pairs_needed_for_qlora ?? 500)} more pairs for QLoRA (500+)`
          : "Not run yet (launcher runs Phase 1 only; training needs hermes-linux)",
    };

    const wholeCount = aiDraftedVerses + scriptureVerses;
    const draftDone = aiDraftedVerses > 0 && wholeCount >= targetVerses * 0.9;
    const draftStage: PipelineStage = {
      key: "draft",
      label: "4. Whole-Bible Draft",
      status: draftDone
        ? "done"
        : aiDraftedVerses > 0 || hasDraftFile
          ? "active"
          : "pending",
      metric:
        aiDraftedVerses > 0
          ? `${fmtCompact(aiDraftedVerses)} AI v`
          : "0 verses",
      detail:
        aiDraftedVerses > 0
          ? `${aiDraftedVerses.toLocaleString()} AI verses drafted (${wholeCount.toLocaleString()} / ${targetVerses.toLocaleString()} whole Bible)`
          : "No drafted verses generated yet",
    };

    const qaDone = greenPct !== null || Boolean(qaSummary);
    const qaStage: PipelineStage = {
      key: "qa",
      label: "5. 7-Layer QA",
      status: qaDone ? "done" : "pending",
      metric: greenPct !== null ? `${greenPct}% GREEN` : "Pending",
      detail:
        greenPct !== null
          ? `7-layer QA + repair complete${captchaRejectPct !== null ? ` · ${captchaRejectPct}% CAPTCHA reject` : ""}`
          : "Awaiting draft verses",
    };

    const aquillaStage: PipelineStage = {
      key: "aquilla",
      label: "6. Aquilla & DMM",
      status: aquillaUrl && dmmKitExists ? "done" : aquillaUrl ? "active" : "pending",
      metric: aquillaUrl ? "BSB Live" : "Not imported",
      detail: aquillaUrl
        ? "Project live in Aquilla with BSB virtual source cells"
        : "Pending Aquilla MCP import & 30-story DBS kit",
    };

    const matchingNeon = neonConvs.find(
      (c) =>
        c.tags.includes(`iso:${iso}`) ||
        c.title.toLowerCase().includes(`(${iso})`),
    );
    const orchestrator: ActiveLanguagePipeline["orchestrator"] =
      matchingNeon && matchingNeon.runState === "RUN_STATE_RUNNING"
        ? {
            mode: "neon_running",
            label: "Neon Orchestrating",
            detail: `Active Gemini 4 Neon conversation: ${matchingNeon.title || matchingNeon.id}`,
            conversationId: matchingNeon.id,
          }
        : creativeHarvestActive && /neon/i.test(latestEvent?.agent || "")
          ? {
              mode: "neon_running",
              label: "Neon Orchestrating",
              detail: latestEvent?.message || "Creative multi-channel harvest active",
            }
          : creativeHarvestActive
            ? {
                mode: "script_running",
                label: "Creative Harvest Running",
                detail: latestEvent?.message || "Creative multi-channel harvest active",
              }
            : runningJob
              ? {
                  mode: "script_running",
                  label: "Script Running (No Neon)",
                  detail: `Deterministic script (${runningJob.mode}) at ${runningJob.stage} (${runningJob.progress_pct}%)`,
                }
              : {
                  mode: "idle",
                  label: "Idle · No Neon Agent",
                  detail: latestJob
                    ? `Last script job (${latestJob.mode}) finished ${latestJob.status}; no Neon loop active`
                    : "No Neon agent or script currently running",
                };

    let overallStatus: ActiveLanguagePipeline["overallStatus"] = "in_progress";
    let stageLabel = String(hub?.stage || "seed_pack_ready");
    let progressPct = Number(hub?.progress_pct || 35);

    if (creativeHarvestActive) {
      overallStatus = "running";
      stageLabel = latestEvent?.step || "creative_harvest";
      progressPct = Math.max(progressPct, 20);
    } else if (runningJob) {
      overallStatus = "running";
      stageLabel = runningJob.stage;
      progressPct = runningJob.progress_pct;
    } else if (latestJob?.status === "failed") {
      overallStatus = "failed";
      stageLabel = "failed";
    } else if (aquillaUrl) {
      overallStatus = "aquilla_live";
      stageLabel = "aquilla_live";
      progressPct = Math.max(progressPct, 90);
    } else if (aiDraftedVerses > 0) {
      overallStatus = "drafted";
      stageLabel = qaDone ? "qa_verified" : "drafting";
      progressPct = Math.max(progressPct, qaDone ? 80 : 70);
    } else if (harvestBlocked) {
      overallStatus = "needs_corpus";
      stageLabel = "needs_corpus";
      progressPct = 12;
    }

    const name = String(hub?.name || cat?.name || latestJob?.name || iso.toUpperCase());
    let diagnosis = "";
    let nextAction = "";

    if (runningJob) {
      diagnosis = `Background script (${runningJob.mode}) is currently running stage "${runningJob.stage}".`;
      nextAction = "Wait for Phase 1 script to finish, or launch Neon to orchestrate next phases.";
    } else if (harvestBlocked) {
      diagnosis = obsStub
        ? `No sentences yet: automated harvest found 0 eBible verses, 0 OPUS pairs, 0 Wikipedia articles, 0 Bible Brain audio, and 0 UN UDHR editions. Door43 repo (OBS-OBS4All/${iso}_obs) only contains a 2-line "Video only" placeholder stub, so split & QLoRA were skipped.`
        : `No sentences yet: automated sources yielded 0 scripture verses and 0 parallel pairs. Phase 1 script stops here and never runs QLoRA drafting.`;
      nextAction =
        "Click 🚀 Orchestrate with Neon to hunt GRN oral audio, Bloom Library, SIL/OLAC archives, and sister-language pivots (or drop local files into data/languages/" +
        iso +
        "/).";
    } else if (aquillaUrl) {
      diagnosis = `Whole-Bible draft & 7-layer QA complete (${aiDraftedVerses.toLocaleString()} AI verses, ${greenPct ?? "—"}% GREEN). Aquilla project is live.`;
      nextAction =
        "Push remaining GREEN/AMBER verses into Aquilla and hand off to local DMM reviewers.";
    } else if (aiDraftedVerses > 0) {
      diagnosis = `${aiDraftedVerses.toLocaleString()} AI verses drafted${greenPct !== null ? ` (${greenPct}% GREEN)` : ""}.`;
      nextAction = "Complete 7-layer QA/CAPTCHA proof and import into Aquilla.";
    } else {
      diagnosis = `Seed pack ready (${scriptureVerses.toLocaleString()} scripture verses, ${parallelPairs.toLocaleString()} parallel pairs, ${lexiconEntries.toLocaleString()} lexicon entries). Deterministic launcher stops after Phase 1.`;
      nextAction =
        "Launch Gemini 4 Neon to run FastNat dialect audit and Dual QLoRA training + drafting on hermes-linux.";
    }

    const samples = extractSampleSentences(iso, langDir, runDir);

    out.push({
      iso3: iso,
      name,
      country: String(hub?.primary_country || cat?.country || "Unknown"),
      tier: Number(hub?.tier || cat?.tier || 2),
      population: Number(hub?.population || cat?.population || 0),
      opsec_tier: String(hub?.opsec_tier || cat?.opsec_tier || "OPEN"),
      overallStatus,
      stageLabel,
      progressPct,
      orchestrator,
      counts: {
        scriptureVerses,
        aiDraftedVerses,
        targetVerses,
        parallelPairs,
        opusPairs,
        monoLines,
        lexiconEntries,
        audioFilesets,
        greenPct,
        heldoutChrf,
        captchaPassPct,
        captchaRejectPct,
      },
      stages: [
        harvestStage,
        prepStage,
        qloraStage,
        draftStage,
        qaStage,
        aquillaStage,
      ],
      diagnosis,
      nextAction,
      samples,
      sources,
      harvestFeed,
      creativeHarvestActive,
      aquillaUrl,
      latestJob: latestJob
        ? {
            jobId: latestJob.job_id,
            mode: latestJob.mode,
            status: latestJob.status,
            stage: latestJob.stage,
            updatedAt: latestJob.updated_at,
          }
        : null,
      shuntSummary,
    });
  }

  const priorityRank = (p: ActiveLanguagePipeline): number => {
    if (p.orchestrator.mode === "neon_running") return 0;
    if (p.orchestrator.mode === "script_running") return 1;
    if (p.overallStatus === "needs_corpus") return 2;
    if (p.overallStatus === "in_progress") return 3;
    if (p.overallStatus === "drafted") return 4;
    return 5;
  };
  out.sort((a, b) => {
    const r = priorityRank(a) - priorityRank(b);
    if (r !== 0) return r;
    return (b.latestJob?.updatedAt || "").localeCompare(
      a.latestJob?.updatedAt || "",
    );
  });
  return out;
}

export function buildNeonOrchestrationPrompt(
  iso3: string,
  pipeline?: ActiveLanguagePipeline,
): string {
  const cleanIso = iso3.trim().toLowerCase();
  const label = pipeline ? `${pipeline.name} (${cleanIso})` : cleanIso;
  if (pipeline?.overallStatus === "needs_corpus") {
    return `Use the rosetta-strategy and rosetta-observability skills to orchestrate corpus discovery and pipeline kickoff for ${label}:
1. Current state: Phase 1 automated harvest found 0 scripture verses, 0 OPUS pairs, and 0 usable monolingual lines (any Door43 OBS repo was a video-only stub). Do NOT attempt QLoRA yet.
2. Hunt non-standard open linguistic & oral sources for ${label}:
   - Global Recordings Network (https://globalrecordings.net/en/iso/${cleanIso}) oral Scripture audio & scripts (evaluate Whisper/ASR or partner transcripts).
   - Bloom Library (https://bloomlibrary.org/language:${cleanIso}), SIL OLAC archives, Glottolog (${cleanIso}), Wiktionary/Wikimedia dumps, HuggingFace datasets, and academic grammars/wordlists.
   - Check closest Indo-Aryan/regional sister pivots (e.g., Hindi, Urdu, Punjabi, Rajasthani/Marwari) and build an explicit bilingual seed glossary + orthography profile.
3. Package any verified clean records into \`data/languages/${cleanIso}/\`, re-run \`build_benchmark_split.py\` & \`rosetta_onomasticon.py\`, and keep \`https://ai.frontierrnd.com/mcp\` updated with \`rosetta_upsert_language\`, \`rosetta_publish_resource\`, \`rosetta_publish_grammar\`, and \`rosetta_log_trace\`.`;
  }

  const shunt =
    pipeline?.shuntSummary ??
    readShuntSummary(path.join(FACTORY_ROOT, "runs", `${cleanIso}_pilot`));
  let shuntSection = "";
  if (shunt) {
    const worstStr = shunt.worstBooks
      .map((b) => `${b.book}(Win3=${b.win3Iso.toFixed(2)}, remask=${b.remaskCount})`)
      .join(", ");
    const diagLines = [
      `- Metrics: Win3=${shunt.meanWin3Iso.toFixed(3)}, TermCons=${shunt.meanTermConsistency.toFixed(3)}, FastNat=${shunt.meanFastNat.toFixed(3)}, Flagged=${shunt.remaskTargets}/${shunt.totalAiVerses} (${shunt.remaskPct.toFixed(1)}%), EpistemicGaps=${shunt.epistemicGapVerses}, CloningViolations=${shunt.cloningViolations}`,
      worstStr ? `- Worst books: ${worstStr}` : "",
      shunt.briefText ? `\n${shunt.briefText}` : "",
    ]
      .filter(Boolean)
      .join("\n");
    shuntSection = `\n\nLIVE MACRO SHUNT DIAGNOSTICS & FLAGGED PROBLEMS:\n${diagLines}`;
  }

  return `Use the rosetta-strategy and rosetta-observability skills to orchestrate a full Project Rosetta autonomous run for ${label}:
1. Inspect live state via \`rosetta_get_overview\`, \`data/languages/${cleanIso}/seed_manifest.json\`, and (when present) \`runs/${cleanIso}_pilot/shunt_brief.md\`; run \`launch_language_pipeline({ iso3: "${cleanIso}", mode: "harvest_and_prove" })\` if the seed pack is missing or stale.
2. Audit OPUS/Door43 slices with FastNat for dialect contamination (quarantine dirty slices via \`rosetta_publish_resource\`), refine living grammar + \`rosetta_onomasticon.py\`, address ungrounded epistemic-gap terms surfaced by Macro Shunting, and verify \`splits/test.jsonl\` has zero leakage.
3. Coordinate Dual QLoRA training, whole-Bible drafting, 7-layer QA (\`autonomous_qa_engine.py\`), default Macro Shunt audit/repair (\`rosetta_shunt_controller.py --mode audit-shunt\` / \`--mode shunt-repair\`), monotonic repair, and blind CAPTCHA proof on \`hermes-linux\`.
4. Stream all progress, grammars, resources, and traces to https://ai.frontierrnd.com/mcp via \`rosetta_upsert_language\`, \`rosetta_publish_grammar\`, and \`rosetta_log_trace\`.${shuntSection}`;
}

async function fetchHubState(): Promise<{
  summary: Record<string, unknown> | null;
  languagesByIso: Map<string, Record<string, unknown>>;
}> {
  const languagesByIso = new Map<string, Record<string, unknown>>();
  let summary: Record<string, unknown> | null = null;
  try {
    const [sRes, lRes] = await Promise.all([
      fetch(`${HUB_API_BASE}/api/rosetta/summary`, {
        signal: AbortSignal.timeout(3500),
      }),
      fetch(`${HUB_API_BASE}/api/rosetta/languages`, {
        signal: AbortSignal.timeout(3500),
      }),
    ]);
    if (sRes.ok) summary = (await sRes.json()) as Record<string, unknown>;
    if (lRes.ok) {
      const ld = (await lRes.json()) as {
        languages?: Array<Record<string, unknown>>;
      };
      for (const row of ld.languages || []) {
        const iso = String(row.iso3 || "").toLowerCase();
        if (iso) languagesByIso.set(iso, row);
      }
    }
  } catch {
    // Graceful offline fallback
  }
  return { summary, languagesByIso };
}

let cachedCatalog: CandidateRow[] | null = null;

function loadBaseCatalog(): CandidateRow[] {
  if (cachedCatalog) return cachedCatalog;
  const byIso = new Map<string, CandidateRow>();

  if (fs.existsSync(MOONSHOT_PATH)) {
    const panel = JSON.parse(fs.readFileSync(MOONSHOT_PATH, "utf8")) as {
      languages?: Array<Record<string, unknown>>;
    };
    for (const l of panel.languages || []) {
      const iso3 = String(l.iso3 || "").toLowerCase();
      if (!iso3) continue;
      byIso.set(iso3, {
        iso3,
        name: String(l.name || iso3.toUpperCase()),
        tier: Number(l.tier || 1),
        tier_label: String(l.tier_label || `Tier ${l.tier || 1}`),
        country: String(l.primary_country || "Unknown"),
        region: String(l.region || "Global"),
        population: Number(l.population || 0),
        opsec_tier: String(l.opsec_tier || "OPEN"),
        score: null,
        ebible_ot: 0,
        ebible_nt: 0,
        bb_filesets: 0,
        in_opus: false,
        in_door43: false,
        in_moonshot: true,
        has_local_seed: false,
        hub_status: null,
        hub_stage: null,
        green_pct: null,
        pilot_role: l.pilot_role ? String(l.pilot_role) : null,
      });
    }
  }

  if (fs.existsSync(SCORED_PATH)) {
    const scored = JSON.parse(fs.readFileSync(SCORED_PATH, "utf8")) as Record<
      string,
      Array<Record<string, unknown>>
    >;
    for (const [tierKey, tierNum] of [
      ["top_tier1", 1],
      ["top_tier2", 2],
      ["top_tier3", 3],
    ] as const) {
      for (const item of scored[tierKey] || []) {
        const iso3 = String(item.iso3 || "").toLowerCase();
        if (!iso3) continue;
        const prev = byIso.get(iso3);
        byIso.set(iso3, {
          iso3,
          name: prev?.name || String(item.name || iso3.toUpperCase()),
          tier: prev?.tier || tierNum,
          tier_label:
            prev?.tier_label || String(item.tier || `Tier ${tierNum}`),
          country:
            prev?.country || String(item.primary_country || "Unknown"),
          region: prev?.region || String(item.macroarea || "Global"),
          population: prev?.population || Number(item.total_pop || 0),
          opsec_tier: prev?.opsec_tier || String(item.opsec_tier || "OPEN"),
          score: Number(item.score || 0),
          ebible_ot: Number(item.ebible_ot_verses || 0),
          ebible_nt: Number(item.ebible_nt_verses || 0),
          bb_filesets: Number(item.bb_filesets || 0),
          in_opus: Boolean(item.in_opus),
          in_door43: Boolean(item.in_door43),
          in_moonshot: Boolean(prev?.in_moonshot),
          has_local_seed: false,
          hub_status: null,
          hub_stage: null,
          green_pct: null,
          pilot_role: prev?.pilot_role || null,
        });
      }
    }
  }

  // Also index Glottolog + JP unmet/general ISO codes for instant lookup of all ~7k codes
  if (fs.existsSync(GLOTTOLOG_PATH)) {
    const raw = fs.readFileSync(GLOTTOLOG_PATH, "utf8");
    const lines = raw.split(/\r?\n/);
    for (let i = 1; i < lines.length; i++) {
      const line = lines[i];
      if (!line) continue;
      // Fast CSV parse for standard non-quoted leading cols: ID,Name,Macroarea,Lat,Lon,Glottocode,ISO639P3code,Level,Countries
      const cols = line.split(",");
      if (cols.length < 7) continue;
      const iso3 = (cols[6] || "").trim().toLowerCase();
      if (!iso3 || iso3.length !== 3 || byIso.has(iso3)) continue;
      const level = (cols[7] || "").trim();
      if (level && level !== "language") continue;
      byIso.set(iso3, {
        iso3,
        name: (cols[1] || iso3.toUpperCase()).replaceAll('"', ""),
        tier: 2,
        tier_label: "Global Catalog",
        country: (cols[8] || "Unknown").replaceAll('"', "").split(";")[0] || "Unknown",
        region: (cols[2] || "Global").replaceAll('"', "") || "Global",
        population: 0,
        opsec_tier: "OPEN",
        score: null,
        ebible_ot: 0,
        ebible_nt: 0,
        bb_filesets: 0,
        in_opus: false,
        in_door43: false,
        in_moonshot: false,
        has_local_seed: false,
        hub_status: null,
        hub_stage: null,
        green_pct: null,
        pilot_role: null,
      });
    }
  }

  cachedCatalog = Array.from(byIso.values());
  return cachedCatalog;
}

function queryCandidates(
  opts: {
    query?: string;
    tier?: number;
    moonshotOnly?: boolean;
    opsec?: string;
    limit?: number;
  },
  hubLangs: Map<string, Record<string, unknown>>,
): CandidateRow[] {
  const base = loadBaseCatalog();
  const q = (opts.query || "").trim().toLowerCase();
  const limit = Math.min(120, Math.max(1, opts.limit ?? 45));

  const enriched = base
    .filter((c) => {
      if (opts.moonshotOnly && !c.in_moonshot) return false;
      if (opts.tier && c.tier !== opts.tier) return false;
      if (opts.opsec && c.opsec_tier.toUpperCase() !== opts.opsec.toUpperCase()) {
        return false;
      }
      if (q) {
        const hay = `${c.iso3} ${c.name} ${c.country} ${c.region}`.toLowerCase();
        if (!hay.includes(q)) return false;
      } else if (!opts.moonshotOnly && c.score === null && !c.in_moonshot && !hubLangs.has(c.iso3)) {
        // Without a search query, prioritize Moonshot 10 + Top 75 scored AAG + live hub languages
        return false;
      }
      return true;
    })
    .map((c) => {
      const hub = hubLangs.get(c.iso3);
      const manifestPath = path.join(
        FACTORY_ROOT,
        "data",
        "languages",
        c.iso3,
        "seed_manifest.json",
      );
      return {
        ...c,
        has_local_seed: fs.existsSync(manifestPath),
        hub_status: hub ? String(hub.status || "") : null,
        hub_stage: hub ? String(hub.stage || "") : null,
        green_pct:
          hub && typeof hub.green_pct === "number" ? hub.green_pct : null,
      };
    });

  enriched.sort((a, b) => {
    if (a.in_moonshot !== b.in_moonshot) return a.in_moonshot ? -1 : 1;
    const aLive = a.hub_status && a.hub_status !== "queued" ? 1 : 0;
    const bLive = b.hub_status && b.hub_status !== "queued" ? 1 : 0;
    if (aLive !== bLive) return bLive - aLive;
    const sA = a.score ?? 0;
    const sB = b.score ?? 0;
    if (sA !== sB) return sB - sA;
    return b.population - a.population;
  });

  return enriched.slice(0, limit);
}

async function buildLauncherState(opts: {
  query?: string;
  tier?: number;
  moonshotOnly?: boolean;
  iso3?: string;
} = {}) {
  const [{ summary, languagesByIso }, neonConvs] = await Promise.all([
    fetchHubState(),
    listNeonConversations(),
  ]);
  const candidates = queryCandidates(
    {
      query: opts.query,
      tier: opts.tier,
      moonshotOnly: opts.moonshotOnly,
      limit: 60,
    },
    languagesByIso,
  );
  const jobs = listJobs();
  const activePipelines = buildActivePipelines(languagesByIso, jobs, neonConvs);
  const activeJob = jobs.find((j) => j.status === "running") || jobs[0] || null;
  const activeLogTail = activeJob ? tailLog(activeJob.log_path, 70) : "";

  return {
    hubBase: HUB_API_BASE,
    factoryRoot: FACTORY_ROOT,
    summary,
    candidates,
    activePipelines,
    jobs,
    activeJobId: activeJob?.job_id || null,
    activeLogTail,
    focusedIso: opts.iso3?.toLowerCase() || null,
    canServerLaunchNeon: Boolean(
      process.env.ANTIGRAVITY_LS_ADDRESS && process.env.ANTIGRAVITY_CSRF_TOKEN,
    ),
    refreshedAt: new Date().toISOString(),
  };
}

function readAppHtml(): string {
  const htmlPath =
    process.env.ROSETTA_LAUNCHER_APP_HTML ||
    path.join(PLUGIN_ROOT, "dist", "app.html");
  if (!fs.existsSync(htmlPath)) {
    return `<!doctype html><html><body style="font-family:system-ui;padding:24px;"><h2>Project Rosetta Launcher bundle missing</h2><p>Run <code>pnpm build</code> in ${PLUGIN_ROOT}.</p></body></html>`;
  }
  return fs.readFileSync(htmlPath, "utf8");
}

function spawnLaunchJob(opts: {
  iso3: string;
  mode: "harvest_and_prove" | "creative_harvest" | "sync_only" | "dry_run";
  maxOpusPairs: number;
  maxWikiArticles: number;
  name?: string;
  country?: string;
  tier?: number;
  noSync?: boolean;
}): JobRecord {
  ensureJobsDir();
  const iso = opts.iso3.trim().toLowerCase();
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const jobId = `job_${iso}_${stamp}`;
  const jobFile = path.join(JOBS_DIR, `${jobId}.json`);
  const logPath = path.join(JOBS_DIR, `${jobId}.log`);

  const catalog = loadBaseCatalog();
  const match = catalog.find((c) => c.iso3 === iso);
  const initialJob: JobRecord = {
    job_id: jobId,
    iso3: iso,
    name: opts.name || match?.name || iso.toUpperCase(),
    mode: opts.mode,
    pid: null,
    status: "starting",
    stage: "init",
    progress_pct: 2,
    started_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    log_path: logPath,
    job_file: jobFile,
    hub_synced: false,
    error: null,
  };
  fs.writeFileSync(jobFile, JSON.stringify(initialJob, null, 2), "utf8");

  const args = [
    LAUNCH_SCRIPT,
    "--iso",
    iso,
    "--mode",
    opts.mode,
    "--max-opus-pairs",
    String(opts.maxOpusPairs),
    "--max-wiki-articles",
    String(opts.maxWikiArticles),
    "--job-file",
    jobFile,
    "--api-base",
    HUB_API_BASE,
  ];
  if (opts.name) args.push("--name", opts.name);
  if (opts.country) args.push("--country", opts.country);
  if (opts.tier) args.push("--tier", String(opts.tier));
  if (opts.noSync) args.push("--no-sync");

  const outFd = fs.openSync(logPath, "a");
  const child = spawn("python3", args, {
    cwd: FACTORY_ROOT,
    detached: true,
    stdio: ["ignore", outFd, outFd],
    env: { ...process.env, PYTHONUNBUFFERED: "1" },
  });
  fs.closeSync(outFd);
  child.unref();

  initialJob.pid = child.pid ?? null;
  initialJob.status = "running";
  fs.writeFileSync(jobFile, JSON.stringify(initialJob, null, 2), "utf8");
  return initialJob;
}

const server = new McpServer(
  {
    name: "rosetta-launcher",
    version: "1.0.0",
  },
  {
    capabilities: {
      tools: {},
      resources: {},
    },
  },
);

registerAppResource(
  server,
  "Project Rosetta Launcher UI",
  APP_URI,
  {
    description:
      "Interactive mission-control launcher to fire off new Project Rosetta languages and monitor live harvests & hub syncs.",
    mimeType: RESOURCE_MIME_TYPE,
    _meta: { ui: { prefersBorder: false } },
  },
  async () => ({
    contents: [
      {
        uri: APP_URI,
        mimeType: RESOURCE_MIME_TYPE,
        text: readAppHtml(),
        _meta: { ui: { prefersBorder: false } },
      },
    ],
  }),
);

registerAppTool(
  server,
  "open_rosetta_launcher",
  {
    title: "Project Rosetta",
    description:
      "Open the Project Rosetta Launcher side-pane / sidebar dashboard to browse unmet 2033 ETEN All-Access languages, fire off new language pipelines, and monitor live jobs. All arguments are optional.",
    inputSchema: {
      query: z.string().optional().describe("Optional initial filter query"),
      tier: z.number().int().min(1).max(3).optional(),
      iso3: z.string().optional().describe("Optional ISO 639-3 code to highlight"),
    },
    _meta: PANE_META,
  },
  async (args) => {
    const payload = await buildLauncherState({
      query: args?.query,
      tier: args?.tier,
      iso3: args?.iso3,
    });
    const activeCount = payload.jobs.filter((j) => j.status === "running").length;
    const hubActive = payload.summary?.languages_in_progress ?? "?";
    const hubTotal = payload.summary?.languages_total ?? "?";
    return {
      content: [
        {
          type: "text",
          text: `Project Rosetta Launcher opened (${hubActive}/${hubTotal} languages active on ai.frontierrnd.com; ${payload.candidates.length} candidates loaded; ${activeCount} local job(s) running).`,
        },
      ],
      structuredContent: payload,
    };
  },
);

registerAppTool(
  server,
  "list_aag_candidates",
  {
    title: "List Unmet AAG Candidates",
    description:
      "Search the Moonshot 10 portfolio, Top 75 scored unmet-AAG languages, and full Glottolog/Joshua Project ISO-639-3 catalog.",
    inputSchema: {
      query: z.string().optional(),
      tier: z.number().int().min(1).max(3).optional(),
      moonshotOnly: z.boolean().optional(),
      opsec: z.enum(["OPEN", "SENSITIVE", "RESTRICTED"]).optional(),
      limit: z.number().int().min(1).max(120).optional(),
    },
    _meta: MODEL_AND_APP_META,
  },
  async (args) => {
    const { languagesByIso } = await fetchHubState();
    const candidates = queryCandidates(
      {
        query: args?.query,
        tier: args?.tier,
        moonshotOnly: args?.moonshotOnly,
        opsec: args?.opsec,
        limit: args?.limit ?? 30,
      },
      languagesByIso,
    );
    return {
      content: [
        {
          type: "text",
          text: `Found ${candidates.length} language candidates:\n` +
            candidates
              .slice(0, 15)
              .map(
                (c) =>
                  `- ${c.iso3} (${c.name}, ${c.country}, Tier ${c.tier}, pop=${c.population.toLocaleString()}, seed=${c.has_local_seed ? "ready" : "none"}, hub=${c.hub_status || "unregistered"})`,
              )
              .join("\n"),
        },
      ],
      structuredContent: { candidates },
    };
  },
);

registerAppTool(
  server,
  "launch_language_pipeline",
  {
    title: "Launch Project Rosetta Language Pipeline",
    description:
      "Fire off a new language in the background: harvests the 12-source World Rosetta seed pack, builds zero-leakage splits, scans UN UDHR docs, classifies biblical proper nouns, and streams live status & living grammar to https://ai.frontierrnd.com.",
    inputSchema: {
      iso3: z.string().min(2).max(4).describe("ISO 639-3 code (e.g. kde, mai, taj, fuv, ruf)"),
      mode: z
        .enum(["harvest_and_prove", "creative_harvest", "sync_only", "dry_run"])
        .optional()
        .default("harvest_and_prove"),
      maxOpusPairs: z.number().int().min(0).max(200000).optional().default(25000),
      maxWikiArticles: z.number().int().min(0).max(2000).optional().default(300),
      name: z.string().optional(),
      country: z.string().optional(),
      tier: z.number().int().min(1).max(3).optional(),
      noSync: z.boolean().optional(),
    },
    _meta: MODEL_AND_APP_META,
  },
  async (args) => {
    const job = spawnLaunchJob({
      iso3: args.iso3,
      mode: args.mode ?? "harvest_and_prove",
      maxOpusPairs: args.maxOpusPairs ?? 25000,
      maxWikiArticles: args.maxWikiArticles ?? 300,
      name: args.name,
      country: args.country,
      tier: args.tier,
      noSync: args.noSync,
    });
    const jobs = listJobs();
    return {
      content: [
        {
          type: "text",
          text: `Launched ${job.name} (${job.iso3}) in background [${job.job_id}, pid=${job.pid}, mode=${job.mode}]. Tracking log: ${job.log_path}`,
        },
      ],
      structuredContent: {
        job,
        jobs,
        activeJobId: job.job_id,
        activeLogTail: tailLog(job.log_path, 70),
      },
    };
  },
);

registerAppTool(
  server,
  "get_launch_job_status",
  {
    title: "Get Launch Job Status",
    description:
      "Fetch live status of active and recent Project Rosetta language launch jobs plus the latest log lines.",
    inputSchema: {
      jobId: z.string().optional(),
      maxLines: z.number().int().min(10).max(300).optional().default(80),
    },
    _meta: MODEL_AND_APP_META,
  },
  async (args) => {
    const jobs = listJobs();
    const target =
      (args?.jobId && jobs.find((j) => j.job_id === args.jobId)) ||
      jobs.find((j) => j.status === "running") ||
      jobs[0] ||
      null;
    const logTail = target ? tailLog(target.log_path, args?.maxLines ?? 80) : "";
    const [{ summary, languagesByIso }, neonConvs] = await Promise.all([
      fetchHubState(),
      listNeonConversations(),
    ]);
    const activePipelines = buildActivePipelines(languagesByIso, jobs, neonConvs);
    return {
      content: [
        {
          type: "text",
          text: target
            ? `Job ${target.job_id} (${target.iso3}): status=${target.status}, stage=${target.stage}, progress=${target.progress_pct}%`
            : "No launch jobs recorded yet.",
        },
      ],
      structuredContent: {
        summary,
        activePipelines,
        jobs,
        activeJobId: target?.job_id || null,
        activeLogTail: logTail,
      },
    };
  },
);

registerAppTool(
  server,
  "launch_neon_orchestrator",
  {
    title: "Orchestrate Language with Gemini 4 Neon",
    description:
      "Spawn a real Gemini 4 Neon agent conversation via Antigravity ConversationService to orchestrate corpus discovery, QLoRA training, QA, and hub telemetry for an ISO-639-3 language.",
    inputSchema: {
      iso3: z.string().min(2).max(4).describe("ISO 639-3 code (e.g. gju, bjn, mgh)"),
      name: z.string().optional(),
    },
    _meta: MODEL_AND_APP_META,
  },
  async (args) => {
    const iso = args.iso3.trim().toLowerCase();
    const [{ languagesByIso }, neonConvs] = await Promise.all([
      fetchHubState(),
      listNeonConversations(),
    ]);
    const jobs = listJobs();
    const activePipelines = buildActivePipelines(languagesByIso, jobs, neonConvs);
    const pipeline = activePipelines.find((p) => p.iso3 === iso);
    const displayName = args.name || pipeline?.name || iso.toUpperCase();
    const prompt = buildNeonOrchestrationPrompt(iso, pipeline);

    const lsAddr = process.env.ANTIGRAVITY_LS_ADDRESS;
    const csrf = process.env.ANTIGRAVITY_CSRF_TOKEN;
    const projectId = process.env.ANTIGRAVITY_PROJECT_ID;

    if (lsAddr && csrf) {
      try {
        const body: Record<string, unknown> = {
          title: `Rosetta: ${displayName} (${iso})`,
          model: "pro",
          tags: ["project-rosetta", `iso:${iso}`],
          prompt: [{ text: prompt }],
        };
        if (projectId) body.projectId = projectId;
        const res = await fetch(
          `http://${lsAddr}/product.v1.ConversationService/CreateConversation`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "Connect-Protocol-Version": "1",
              "x-antigravity-csrf-token": csrf,
            },
            body: JSON.stringify(body),
            signal: AbortSignal.timeout(4000),
          },
        );
        if (res.ok) {
          const data = (await res.json()) as {
            conversation?: { id?: string };
          };
          const convId = data.conversation?.id || null;
          return {
            content: [
              {
                type: "text",
                text: `Spawned Gemini 4 Neon orchestrator for ${displayName} (${iso})${convId ? ` [conversation ${convId}]` : ""}.`,
              },
            ],
            structuredContent: {
              launched: true,
              mode: "conversation_service",
              conversationId: convId,
              prompt,
            },
          };
        }
      } catch {
        // Fall through to client fallback
      }
    }

    return {
      content: [
        {
          type: "text",
          text: `Prepared Gemini 4 Neon orchestration prompt for ${displayName} (${iso}) (ConversationService unavailable from MCP process; use client fallback).`,
        },
      ],
      structuredContent: {
        launched: false,
        mode: "fallback",
        prompt,
      },
    };
  },
);

registerAppTool(
  server,
  "stop_launch_job",
  {
    title: "Stop Launch Job",
    description: "Terminate a running background language launch job by job_id.",
    inputSchema: {
      jobId: z.string(),
    },
    _meta: MODEL_AND_APP_META,
  },
  async (args) => {
    const jobs = listJobs();
    const target = jobs.find((j) => j.job_id === args.jobId);
    if (!target) {
      return {
        content: [{ type: "text", text: `Job not found: ${args.jobId}` }],
        isError: true,
      };
    }
    if (target.pid && isPidAlive(target.pid)) {
      try {
        process.kill(-target.pid, "SIGTERM");
      } catch {
        try {
          process.kill(target.pid, "SIGTERM");
        } catch {
          // ignore
        }
      }
    }
    target.status = "stopped";
    target.updated_at = new Date().toISOString();
    fs.writeFileSync(target.job_file, JSON.stringify(target, null, 2), "utf8");
    return {
      content: [{ type: "text", text: `Stopped job ${target.job_id}` }],
      structuredContent: { jobs: listJobs(), activeJobId: target.job_id },
    };
  },
);

registerAppTool(
  server,
  "sync_language_to_hub",
  {
    title: "Sync Local Seed Pack to ai.frontierrnd.com",
    description:
      "Push an already-harvested local language seed pack + grammar dossier to https://ai.frontierrnd.com/mcp.",
    inputSchema: {
      iso3: z.string().min(2).max(4),
    },
    _meta: MODEL_AND_APP_META,
  },
  async (args) => {
    const job = spawnLaunchJob({
      iso3: args.iso3,
      mode: "sync_only",
      maxOpusPairs: 0,
      maxWikiArticles: 0,
    });
    return {
      content: [
        {
          type: "text",
          text: `Started hub sync for ${job.iso3} (${job.job_id}).`,
        },
      ],
      structuredContent: {
        job,
        jobs: listJobs(),
        activeJobId: job.job_id,
      },
    };
  },
);

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

if (!process.env.ROSETTA_NO_AUTOSTART) {
  main().catch((err) => {
    console.error("rosetta-launcher MCP server fatal error:", err);
    process.exit(1);
  });
}
