import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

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
  hub_synced: boolean;
  error: string | null;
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
}

interface LauncherPayload {
  hubBase?: string;
  summary?: Record<string, unknown> | null;
  candidates?: CandidateRow[];
  activePipelines?: ActiveLanguagePipeline[];
  jobs?: JobRecord[];
  activeJobId?: string | null;
  activeLogTail?: string;
  focusedIso?: string | null;
  canServerLaunchNeon?: boolean;
}

const app = new App({ name: "Project Rosetta", version: "1.0.0" }, {});

let state: LauncherPayload = {
  hubBase: "https://ai.frontierrnd.com",
  summary: null,
  candidates: [],
  activePipelines: [],
  jobs: [],
  activeJobId: null,
  activeLogTail: "",
  focusedIso: null,
  canServerLaunchNeon: false,
};

let filterQuery = "";
let filterTier: "all" | "moonshot" | "1" | "2" | "3" = "all";
let openOnly = true;
let toastMsg = "";
let pollTimer: number | null = null;
let canSendMessage = false;

function esc(v: unknown): string {
  return String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtPop(n: number): string {
  if (!n) return "—";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${Math.round(n / 1_000)}k`;
  return String(n);
}

function badgeClass(status: string | null): string {
  if (!status) return "badge";
  if (["completed", "aquilla_live", "ok", "drafted", "qa_verified"].includes(status)) {
    return "badge badge--good";
  }
  if (["running", "starting", "in_progress"].includes(status)) return "badge badge--info";
  if (["failed", "error"].includes(status)) return "badge badge--bad";
  return "badge badge--warn";
}

function overallBadgeLabel(p: ActiveLanguagePipeline): string {
  if (p.overallStatus === "needs_corpus") return "Needs Corpus";
  if (p.overallStatus === "aquilla_live") return "Aquilla Live";
  if (p.overallStatus === "drafted") return "Drafted";
  if (p.overallStatus === "running") return "Running";
  if (p.overallStatus === "failed") return "Failed";
  return p.stageLabel.replaceAll("_", " ");
}

function orchPillClass(mode: ActiveLanguagePipeline["orchestrator"]["mode"]): string {
  if (mode === "neon_running") return "orch-pill orch-pill--neon";
  if (mode === "script_running") return "orch-pill orch-pill--script";
  return "orch-pill orch-pill--idle";
}

function stageIcon(status: PipelineStage["status"]): string {
  if (status === "done") return "✓";
  if (status === "active") return "●";
  if (status === "blocked") return "!";
  return "○";
}

function sourceStatusBadge(status: HarvestSourceRecord["status"]): {
  cls: string;
  label: string;
} {
  if (status === "verified_open") return { cls: "badge--good", label: "Verified Open" };
  if (status === "transcribing") return { cls: "badge--info", label: "Transcribing" };
  if (status === "quarantined_license") {
    return { cls: "badge--warn", label: "License Quarantined" };
  }
  if (status === "quarantined_dialect") {
    return { cls: "badge--bad", label: "Dialect Quarantined" };
  }
  return { cls: "", label: "Queued" };
}

function fmtEventTime(iso: string): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(11, 19);
  return d.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

function setToast(msg: string) {
  toastMsg = msg;
  render();
  if (msg) {
    window.setTimeout(() => {
      if (toastMsg === msg) {
        toastMsg = "";
        render();
      }
    }, 4500);
  }
}

function schedulePollingIfRunning() {
  const hasRunningJob = (state.jobs || []).some(
    (j) => j.status === "running" || j.status === "starting",
  );
  const hasRunningNeon = (state.activePipelines || []).some(
    (p) => p.orchestrator.mode === "neon_running",
  );
  const hasCreativeHarvestActive = (state.activePipelines || []).some(
    (p) => p.creativeHarvestActive,
  );
  const hasRunning =
    hasRunningJob || hasRunningNeon || hasCreativeHarvestActive;
  if (hasRunning && pollTimer === null) {
    pollTimer = window.setInterval(async () => {
      await refreshJobs();
    }, 3000);
  } else if (!hasRunning && pollTimer !== null) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
}

async function refreshAll() {
  try {
    const res = await app.callServerTool({
      name: "open_rosetta_launcher",
      arguments: {
        query: filterQuery || undefined,
        tier: ["1", "2", "3"].includes(filterTier) ? Number(filterTier) : undefined,
      },
    });
    if (res?.structuredContent) {
      state = { ...state, ...(res.structuredContent as LauncherPayload) };
      schedulePollingIfRunning();
      render();
    }
  } catch (err) {
    setToast(`Refresh failed: ${String(err)}`);
  }
}

async function searchCandidates() {
  try {
    const res = await app.callServerTool({
      name: "list_aag_candidates",
      arguments: {
        query: filterQuery || undefined,
        tier: ["1", "2", "3"].includes(filterTier) ? Number(filterTier) : undefined,
        moonshotOnly: filterTier === "moonshot" ? true : undefined,
        opsec: openOnly ? "OPEN" : undefined,
        limit: 60,
      },
    });
    const sc = res?.structuredContent as { candidates?: CandidateRow[] } | undefined;
    if (sc?.candidates) {
      state.candidates = sc.candidates;
      render();
    }
  } catch (err) {
    setToast(`Search failed: ${String(err)}`);
  }
}

async function refreshJobs() {
  try {
    const res = await app.callServerTool({
      name: "get_launch_job_status",
      arguments: {
        jobId: state.activeJobId || undefined,
        maxLines: 80,
      },
    });
    const sc = res?.structuredContent as LauncherPayload | undefined;
    if (sc) {
      state.jobs = sc.jobs || state.jobs;
      state.activePipelines = sc.activePipelines || state.activePipelines;
      state.activeJobId = sc.activeJobId ?? state.activeJobId;
      state.activeLogTail = sc.activeLogTail ?? state.activeLogTail;
      if (sc.summary) state.summary = sc.summary;
      schedulePollingIfRunning();
      render();
    }
  } catch {
    // ignore background poll error
  }
}

async function firePipeline(
  iso3: string,
  maxOpusPairs = 25000,
  mode: "harvest_and_prove" | "creative_harvest" | "sync_only" = "harvest_and_prove",
) {
  const cleanIso = iso3.trim().toLowerCase();
  if (!cleanIso) {
    setToast("Enter an ISO 639-3 code (e.g. kde, mai, taj).");
    return;
  }
  try {
    setToast(`Firing ${cleanIso} (${mode})...`);
    const res = await app.callServerTool({
      name: "launch_language_pipeline",
      arguments: {
        iso3: cleanIso,
        mode,
        maxOpusPairs,
      },
    });
    const sc = res?.structuredContent as LauncherPayload | undefined;
    if (sc) {
      state.jobs = sc.jobs || state.jobs;
      state.activeJobId = sc.activeJobId ?? state.activeJobId;
      state.activeLogTail = sc.activeLogTail ?? state.activeLogTail;
      schedulePollingIfRunning();
      render();
      setToast(`Launched ${cleanIso} in background!`);
    }
  } catch (err) {
    setToast(`Launch failed: ${String(err)}`);
  }
}

async function fireAutonomousRun(iso3: string, name?: string) {
  const cleanIso = iso3.trim().toLowerCase();
  if (!cleanIso) {
    setToast("Enter an ISO 639-3 code first.");
    return;
  }
  const label = name ? `${name} (${cleanIso})` : cleanIso;
  setToast(`Launching Gemini 4 Neon orchestrator for ${label}...`);
  try {
    const res = await app.callServerTool({
      name: "launch_neon_orchestrator",
      arguments: {
        iso3: cleanIso,
        name,
      },
    });
    const sc = (res?.structuredContent || {}) as {
      launched?: boolean;
      mode?: string;
      conversationId?: string | null;
      prompt?: string;
    };
    if (sc.launched) {
      setToast(`Spawned Gemini 4 Neon orchestrator for ${label}!`);
      await refreshJobs();
      return;
    }

    const prompt =
      sc.prompt ||
      `Use rosetta-strategy and rosetta-observability to orchestrate ${label} (${cleanIso}).`;
    if (canSendMessage) {
      await app.sendMessage({
        role: "user",
        content: [{ type: "text", text: prompt }],
        _meta: { "com.google.antigravity/message": { target: "new" } },
      } as Parameters<App["sendMessage"]>[0]);
      setToast(`Spawned new Gemini 4 Neon chat for ${label}!`);
      return;
    }

    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(prompt);
      setToast(
        `Copied Neon prompt for ${label} to clipboard — paste in a Gemini 4 Neon chat or open Project Rosetta in a chat side pane.`,
      );
    } else {
      setToast(
        `Open Project Rosetta in a chat side pane to spawn a Gemini 4 Neon run for ${label}.`,
      );
    }
  } catch (err) {
    setToast(`Could not spawn Neon orchestrator: ${String(err)}`);
  }
}

async function stopJob(jobId: string) {
  try {
    const res = await app.callServerTool({
      name: "stop_launch_job",
      arguments: { jobId },
    });
    const sc = res?.structuredContent as LauncherPayload | undefined;
    if (sc?.jobs) {
      state.jobs = sc.jobs;
      schedulePollingIfRunning();
      render();
    }
    setToast(`Stopped ${jobId}`);
  } catch (err) {
    setToast(`Stop failed: ${String(err)}`);
  }
}

function renderPipelineCard(p: ActiveLanguagePipeline): string {
  const isFocused = state.focusedIso && state.focusedIso === p.iso3;
  const hasAiSamples = p.samples.some((s) => s.kind === "ai_draft");

  return `
    <div class="pipeline-card ${isFocused ? "pipeline-card--focused" : ""}">
      <div class="row-top">
        <div class="pipeline-title-group">
          <code>${esc(p.iso3)}</code>
          <strong>${esc(p.name)}</strong>
          <span class="meta-line">· ${esc(p.country)} · T${esc(p.tier)}${p.population ? ` · ${fmtPop(p.population)}` : ""}</span>
        </div>
        <div class="row-actions">
          <span class="${orchPillClass(p.orchestrator.mode)}" title="${esc(p.orchestrator.detail)}">
            <span class="orch-dot"></span>${esc(p.orchestrator.label)}
          </span>
          <span class="${badgeClass(p.overallStatus)}">${esc(overallBadgeLabel(p))} (${Math.round(p.progressPct)}%)</span>
        </div>
      </div>

      <div class="stepper" role="list" aria-label="${esc(p.name)} pipeline stages">
        ${p.stages
          .map(
            (st) => `
            <div class="step-node step-node--${esc(st.status)}" role="listitem" title="${esc(st.detail)}">
              <div class="step-head">
                <span class="step-icon">${stageIcon(st.status)}</span>
                <span class="step-name">${esc(st.label)}</span>
              </div>
              <div class="step-metric">${esc(st.metric)}</div>
            </div>
          `,
          )
          .join("")}
      </div>

      <div class="chip-strip">
        <span class="data-chip">Spine: <strong>${p.counts.scriptureVerses.toLocaleString()}</strong>v</span>
        <span class="data-chip">AI Draft: <strong>${p.counts.aiDraftedVerses.toLocaleString()}</strong>v</span>
        <span class="data-chip">Parallel: <strong>${p.counts.parallelPairs.toLocaleString()}</strong></span>
        <span class="data-chip">Mono: <strong>${p.counts.monoLines.toLocaleString()}</strong></span>
        <span class="data-chip">Lexicon: <strong>${p.counts.lexiconEntries.toLocaleString()}</strong></span>
        <span class="data-chip">Audio: <strong>${p.counts.audioFilesets}</strong></span>
        ${p.counts.greenPct !== null ? `<span class="data-chip data-chip--good">GREEN: <strong>${p.counts.greenPct}%</strong></span>` : ""}
      </div>

      <div class="diag-box diag-box--${esc(p.overallStatus)}">
        <div><strong>Where it stands:</strong> ${esc(p.diagnosis)}</div>
        <div class="diag-next"><strong>Next:</strong> ${esc(p.nextAction)}</div>
      </div>

      ${
        (p.sources || []).length > 0
          ? `
        <details class="sources-box" open>
          <summary>Discovered Sources &amp; License/Dialect Gate (${p.sources.length})</summary>
          <div class="sources-list">
            ${p.sources
              .map((src) => {
                const st = sourceStatusBadge(src.status);
                return `
                <div class="source-row">
                  <div class="source-main">
                    <div class="source-title-row">
                      ${
                        src.url
                          ? `<button type="button" class="link-btn" data-open-url="${esc(src.url)}">${esc(src.title)} ↗</button>`
                          : `<strong>${esc(src.title)}</strong>`
                      }
                      <span class="badge ${st.cls}">${esc(st.label)}</span>
                    </div>
                    <div class="source-meta">
                      <span class="meta-pill">${esc(src.channel)}</span>
                      ${src.modality ? `<span class="meta-pill">${esc(src.modality)}</span>` : ""}
                      <span class="meta-pill">${esc(src.license)}</span>
                      ${src.dialect ? `<span class="meta-pill">${esc(src.dialect)}</span>` : ""}
                      ${src.script ? `<span class="meta-pill">${esc(src.script)}</span>` : ""}
                      ${typeof src.records === "number" ? `<span class="meta-pill"><strong>${src.records.toLocaleString()}</strong> rec</span>` : ""}
                    </div>
                    ${src.notes ? `<div class="meta-line">${esc(src.notes)}</div>` : ""}
                  </div>
                </div>
              `;
              })
              .join("")}
          </div>
        </details>
      `
          : ""
      }

      ${
        (p.harvestFeed || []).length > 0
          ? `
        <details class="feed-box" ${p.creativeHarvestActive || isFocused ? "open" : ""}>
          <summary>Live Harvest Feed (${p.harvestFeed.length} events)</summary>
          <div class="feed-list">
            ${p.harvestFeed
              .slice(0, 8)
              .map(
                (ev) => `
              <div class="feed-row feed-row--${esc(ev.status)}">
                <span class="feed-dot"></span>
                <span class="feed-time">${esc(fmtEventTime(ev.at))}</span>
                <code class="feed-step">${esc(ev.step)}</code>
                <span class="feed-msg">${esc(ev.message)}</span>
                ${ev.delta ? `<span class="badge badge--info">${esc(ev.delta)}</span>` : ""}
              </div>
            `,
              )
              .join("")}
          </div>
        </details>
      `
          : ""
      }

      ${
        p.samples.length > 0
          ? `
        <details class="samples-box" ${hasAiSamples || isFocused ? "open" : ""}>
          <summary>Sample Sentences (${p.samples.length} previewed · ${hasAiSamples ? "AI Draft + Spine" : "Seed Corpus"})</summary>
          <div class="samples-list">
            ${p.samples
              .map(
                (s) => `
              <div class="sample-row">
                <div class="sample-head">
                  <code>${esc(s.ref || "sample")}</code>
                  <span class="badge ${s.kind === "ai_draft" ? "badge--info" : "badge--good"}">${esc(s.kind === "ai_draft" ? "AI Draft" : s.kind === "human_scripture" ? "Human Spine" : "Parallel")}</span>
                  <span class="meta-line">${esc(s.origin)}${s.dialect ? ` · ${esc(s.dialect)}` : ""}${s.modality ? ` · ${esc(s.modality)}` : ""}</span>
                </div>
                <div class="sample-target">${esc(s.target)}</div>
                ${s.sourceEn ? `<div class="sample-src">${esc(s.sourceEn)}</div>` : ""}
              </div>
            `,
              )
              .join("")}
          </div>
        </details>
      `
          : `<div class="samples-empty">No sentences yet — automated harvest yielded 0 parallel pairs and 0 scripture verses.</div>`
      }

      <div class="row-actions">
        <button type="button" class="btn btn-neon btn-sm" data-auto="${esc(p.iso3)}" data-name="${esc(p.name)}">🚀 Orchestrate with Neon</button>
        <button type="button" class="btn btn-sm" data-creative="${esc(p.iso3)}">🔍 Creative Harvest</button>
        <button type="button" class="btn btn-sm" data-fire="${esc(p.iso3)}">⚡ Re-harvest</button>
        ${
          p.stages[0]?.status !== "pending"
            ? `<button type="button" class="btn btn-sm" data-sync="${esc(p.iso3)}">Sync to Hub</button>`
            : ""
        }
        ${
          p.aquillaUrl
            ? `<button type="button" class="btn btn-sm" data-open-url="${esc(p.aquillaUrl)}">Aquilla ↗</button>`
            : ""
        }
      </div>
    </div>
  `;
}

function render() {
  const root = document.getElementById("app");
  if (!root) return;

  const s = state.summary || {};
  const cands = state.candidates || [];
  const pipelines = state.activePipelines || [];
  const jobs = state.jobs || [];
  const activeJob = jobs.find((j) => j.job_id === state.activeJobId) || jobs[0] || null;

  root.innerHTML = `
    <div class="shell">
      <!-- Header & Live Hub Telemetry -->
      <section class="card">
        <div class="header-row">
          <div>
            <h1 class="title">Project Rosetta Launcher</h1>
            <p class="subtitle">Fire off any unmet-AAG language &amp; stream live proofs to ai.frontierrnd.com</p>
          </div>
          <div class="row-actions">
            <button type="button" class="btn btn-sm" id="btn-refresh">Refresh</button>
            <button type="button" class="btn btn-sm" id="btn-open-web">Observatory ↗</button>
          </div>
        </div>
        <div class="stats-strip">
          <div class="stat-box">
            <div class="stat-val">${esc(s.languages_in_progress ?? "—")} / ${esc(s.languages_total ?? "10")}</div>
            <div class="stat-lbl">Active / Tracked</div>
          </div>
          <div class="stat-box">
            <div class="stat-val">${s.total_verses_whole_bible ? Number(s.total_verses_whole_bible).toLocaleString() : "—"}</div>
            <div class="stat-lbl">Whole-Bible Verses</div>
          </div>
          <div class="stat-box">
            <div class="stat-val">${s.green_pct_weighted !== undefined ? `${s.green_pct_weighted}%` : "—"}</div>
            <div class="stat-lbl">QA Verified GREEN</div>
          </div>
          <div class="stat-box">
            <div class="stat-val">${esc(s.total_traces ?? "—")}</div>
            <div class="stat-lbl">MCP Traces</div>
          </div>
        </div>
        ${toastMsg ? `<div class="toast" role="status">${esc(toastMsg)}</div>` : ""}
      </section>

      <!-- Active Languages Pipeline Visualizer -->
      <section class="card">
        <div class="row-top">
          <div>
            <strong>Active Languages Pipeline (${pipelines.length})</strong>
            <div class="meta-line">6-stage end-to-end tracker · distinguishes deterministic scripts from active Gemini 4 Neon orchestration</div>
          </div>
          <button type="button" class="btn btn-sm" id="btn-refresh-pipelines">Refresh State</button>
        </div>
        <div class="pipelines-list">
          ${
            pipelines.length
              ? pipelines.map((p) => renderPipelineCard(p)).join("")
              : `<div class="meta-line">No active or locally harvested languages yet.</div>`
          }
        </div>
      </section>

      <!-- Quick Fire Bar -->
      <section class="card">
        <div class="row-top">
          <strong>Fire Any New Language (ISO 639-3)</strong>
          <span class="meta-line">Moonshot 10 · 2,174 unmet AAG · 7,000+ Glottolog ISOs</span>
        </div>
        <form class="launch-form" id="quick-launch-form">
          <input type="text" class="input input-iso" id="quick-iso" placeholder="kde" maxlength="4" aria-label="ISO 639-3 code" />
          <select class="select" id="quick-opus" aria-label="Max OPUS pairs">
            <option value="25000">25k OPUS cap</option>
            <option value="50000">50k OPUS cap</option>
            <option value="5000">5k fast test</option>
            <option value="0">0 OPUS (Scripture/Docs only)</option>
          </select>
          <button type="submit" class="btn btn-primary">⚡ Fire Phase 1 Script</button>
          <button type="button" class="btn btn-neon" id="btn-quick-auto">🚀 Orchestrate with Neon</button>
        </form>
      </section>

      <!-- Candidate Browser -->
      <section class="card">
        <div class="row-top">
          <strong>Language Catalog (${cands.length} shown)</strong>
          <label class="meta-line" style="display:inline-flex;align-items:center;gap:4px;cursor:pointer">
            <input type="checkbox" id="chk-open-only" ${openOnly ? "checked" : ""} /> OPEN OPSEC only
          </label>
        </div>
        <div class="launch-form">
          <input type="search" class="input input-grow" id="cand-search" value="${esc(filterQuery)}" placeholder="Search ISO, language, country (e.g. kde, mai, Nepal, Bantu)..." />
        </div>
        <div class="pill-row" id="tier-pills">
          <button type="button" class="pill ${filterTier === "all" ? "is-active" : ""}" data-tier="all">Top + Live</button>
          <button type="button" class="pill ${filterTier === "moonshot" ? "is-active" : ""}" data-tier="moonshot">Moonshot 10</button>
          <button type="button" class="pill ${filterTier === "1" ? "is-active" : ""}" data-tier="1">Tier 1 · 500k+ OT</button>
          <button type="button" class="pill ${filterTier === "2" ? "is-active" : ""}" data-tier="2">Tier 2 · Portions</button>
          <button type="button" class="pill ${filterTier === "3" ? "is-active" : ""}" data-tier="3">Tier 3 · Zero-Scripture</button>
        </div>
        <div class="candidate-list">
          ${cands
            .map(
              (c) => `
              <div class="cand-row">
                <div class="row-top">
                  <div>
                    <code>${esc(c.iso3)}</code>
                    <strong>${esc(c.name)}</strong>
                    <span class="meta-line">· ${esc(c.country)} · ${fmtPop(c.population)}</span>
                  </div>
                  <div class="row-actions">
                    ${c.in_moonshot ? `<span class="badge badge--info">Moonshot</span>` : ""}
                    <span class="badge">T${c.tier}</span>
                    ${c.hub_status ? `<span class="${badgeClass(c.hub_status)}">${esc(c.hub_status.replaceAll("_", " "))}</span>` : ""}
                    ${c.has_local_seed ? `<span class="badge badge--good">Seed Ready</span>` : ""}
                  </div>
                </div>
                <div class="meta-line">
                  ${c.score !== null ? `Score ${c.score} · ` : ""}eBible OT/NT: ${c.ebible_ot}/${c.ebible_nt} · Audio: ${c.bb_filesets} · OPUS: ${c.in_opus ? "Y" : "—"} · Door43: ${c.in_door43 ? "Y" : "—"}
                  ${c.green_pct !== null ? ` · GREEN: ${c.green_pct}%` : ""}
                </div>
                <div class="row-actions">
                  <button type="button" class="btn btn-primary btn-sm" data-fire="${esc(c.iso3)}">⚡ Fire Phase 1</button>
                  <button type="button" class="btn btn-neon btn-sm" data-auto="${esc(c.iso3)}" data-name="${esc(c.name)}">🚀 Neon Run</button>
                  ${
                    c.has_local_seed
                      ? `<button type="button" class="btn btn-sm" data-sync="${esc(c.iso3)}">Sync to Hub</button>`
                      : ""
                  }
                </div>
              </div>
            `,
            )
            .join("") || `<div class="meta-line">No candidates matched that query.</div>`}
        </div>
      </section>

      <!-- Active & Recent Launch Jobs -->
      <section class="card">
        <div class="row-top">
          <strong>Launch Jobs (${jobs.length})</strong>
          <button type="button" class="btn btn-sm" id="btn-refresh-jobs">Poll Logs</button>
        </div>
        <div class="jobs-list">
          ${
            jobs.length
              ? jobs
                  .slice(0, 8)
                  .map(
                    (j) => `
                  <div class="job-row">
                    <div class="row-top">
                      <div>
                        <code>${esc(j.iso3)}</code>
                        <strong>${esc(j.name)}</strong>
                        <span class="meta-line">(${esc(j.mode)})</span>
                      </div>
                      <div class="row-actions">
                        <span class="${badgeClass(j.status)}">${esc(j.status)} · ${esc(j.stage)} (${j.progress_pct}%)</span>
                        ${
                          j.status === "running"
                            ? `<button type="button" class="btn btn-sm" data-stop="${esc(j.job_id)}">Stop</button>`
                            : ""
                        }
                        <button type="button" class="btn btn-sm" data-select-job="${esc(j.job_id)}">Log</button>
                      </div>
                    </div>
                    ${j.error ? `<div class="badge badge--bad">${esc(j.error)}</div>` : ""}
                  </div>
                `,
                  )
                  .join("")
              : `<div class="meta-line">No background jobs yet. Pick a language above and click ⚡ Fire Pipeline.</div>`
          }
        </div>
        ${
          activeJob && state.activeLogTail
            ? `<pre class="log-pre">${esc(state.activeLogTail)}</pre>`
            : ""
        }
      </section>
    </div>
  `;

  document.getElementById("btn-refresh")?.addEventListener("click", refreshAll);
  document.getElementById("btn-refresh-pipelines")?.addEventListener("click", refreshAll);
  document.getElementById("btn-refresh-jobs")?.addEventListener("click", refreshJobs);
  document.getElementById("btn-open-web")?.addEventListener("click", () => {
    app.openLink({ url: state.hubBase || "https://ai.frontierrnd.com" });
  });

  for (const btn of Array.from(document.querySelectorAll("[data-open-url]"))) {
    btn.addEventListener("click", () => {
      const url = btn.getAttribute("data-open-url");
      if (url) app.openLink({ url });
    });
  }

  document.getElementById("quick-launch-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const iso = (document.getElementById("quick-iso") as HTMLInputElement | null)?.value || "";
    const opus = Number(
      (document.getElementById("quick-opus") as HTMLSelectElement | null)?.value || 25000,
    );
    firePipeline(iso, opus, "harvest_and_prove");
  });

  document.getElementById("btn-quick-auto")?.addEventListener("click", () => {
    const iso = (document.getElementById("quick-iso") as HTMLInputElement | null)?.value || "";
    fireAutonomousRun(iso);
  });

  const searchEl = document.getElementById("cand-search") as HTMLInputElement | null;
  searchEl?.addEventListener("input", (e) => {
    filterQuery = (e.target as HTMLInputElement).value;
    searchCandidates();
  });

  document.getElementById("chk-open-only")?.addEventListener("change", (e) => {
    openOnly = (e.target as HTMLInputElement).checked;
    searchCandidates();
  });

  for (const pill of Array.from(document.querySelectorAll("#tier-pills .pill"))) {
    pill.addEventListener("click", () => {
      filterTier = (pill.getAttribute("data-tier") || "all") as typeof filterTier;
      searchCandidates();
    });
  }

  for (const btn of Array.from(document.querySelectorAll("[data-creative]"))) {
    btn.addEventListener("click", () => {
      const iso = btn.getAttribute("data-creative") || "";
      firePipeline(iso, 25000, "creative_harvest");
    });
  }

  for (const btn of Array.from(document.querySelectorAll("[data-fire]"))) {
    btn.addEventListener("click", () => {
      const iso = btn.getAttribute("data-fire") || "";
      const opus = Number(
        (document.getElementById("quick-opus") as HTMLSelectElement | null)?.value || 25000,
      );
      firePipeline(iso, opus, "harvest_and_prove");
    });
  }

  for (const btn of Array.from(document.querySelectorAll("[data-auto]"))) {
    btn.addEventListener("click", () => {
      fireAutonomousRun(
        btn.getAttribute("data-auto") || "",
        btn.getAttribute("data-name") || undefined,
      );
    });
  }

  for (const btn of Array.from(document.querySelectorAll("[data-sync]"))) {
    btn.addEventListener("click", () => {
      firePipeline(btn.getAttribute("data-sync") || "", 0, "sync_only");
    });
  }

  for (const btn of Array.from(document.querySelectorAll("[data-stop]"))) {
    btn.addEventListener("click", () => {
      stopJob(btn.getAttribute("data-stop") || "");
    });
  }

  for (const btn of Array.from(document.querySelectorAll("[data-select-job]"))) {
    btn.addEventListener("click", () => {
      state.activeJobId = btn.getAttribute("data-select-job");
      refreshJobs();
    });
  }
}

// Register handlers BEFORE app.connect()
app.ontoolinput = () => {
  render();
};

app.ontoolresult = (result) => {
  if (result?.structuredContent) {
    state = { ...state, ...(result.structuredContent as LauncherPayload) };
    schedulePollingIfRunning();
    render();
  }
};

app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

async function boot() {
  render();
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
  const caps = app.getHostCapabilities();
  canSendMessage = Boolean(caps?.message);
  await refreshAll();
}

boot().catch((err) => {
  console.error("Project Rosetta Launcher boot error:", err);
});
