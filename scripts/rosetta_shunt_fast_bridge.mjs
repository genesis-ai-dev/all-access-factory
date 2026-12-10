#!/usr/bin/env node
/**
 * Persistent WASM bridge for Project Rosetta's Macro Shunting Controller.
 *
 * Fits FastNat v1.0 (monolingual naturalness) and FastIso v2.1 (source-target
 * isomorphism & passage drift) ONCE per language on Lane 1 spine verses, then
 * serves fast line-delimited JSON commands on stdin/stdout:
 *   - init             : fit both scorers from Lane 1 support pairs
 *   - audit_book       : run scanPassageDrift + scorePassage + span localization
 *   - score_candidates : score candidate repairs for monotonic acceptance gating
 *   - close            : dispose WASM memory cleanly
 */
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const fastnatPath =
  process.env.FASTNAT_DIST ||
  path.resolve(__dirname, "../../fastnat/dist/index.js");
const fastisoPath =
  process.env.FASTISO_DIST ||
  path.resolve(__dirname, "../../translation-consistency/dist/index.js");

const { createScorer: createNat } = await import(pathToFileURL(fastnatPath).href);
const { createScorer: createIso } = await import(pathToFileURL(fastisoPath).href);

let natScorer = null;
let isoScorer = null;

function disposeScorers() {
  if (natScorer) {
    try {
      natScorer.dispose();
    } catch {}
    natScorer = null;
  }
  if (isoScorer) {
    try {
      isoScorer.dispose();
    } catch {}
    isoScorer = null;
  }
}

async function handleInit(req) {
  disposeScorers();
  const rawTargets = Array.isArray(req.support_targets) ? req.support_targets : [];
  const targets = rawTargets
    .map((s) => String(s || "").trim())
    .filter((s) => s.length > 0);
  if (targets.length === 0) {
    throw new Error("support_targets must contain at least 1 non-empty line");
  }
  while (targets.length < 8) {
    targets.push(targets[targets.length % rawTargets.length] || targets[0]);
  }

  const rawPairs = Array.isArray(req.support_pairs) ? req.support_pairs : [];
  const pairs = rawPairs
    .map((p) => ({
      source: String(p?.source || "").trim(),
      target: String(p?.target || "").trim(),
    }))
    .filter((p) => p.source.length > 0 && p.target.length > 0);
  if (pairs.length === 0) {
    throw new Error("support_pairs must contain at least 1 non-empty pair");
  }

  natScorer = await createNat(targets, {
    indexCap: 4000,
    maxCal: 200,
    seed: 42,
  });
  isoScorer = await createIso(pairs, {
    version: "latest",
    indexCap: 1000,
    maxLexicalPairs: 12000,
  });

  return {
    ok: true,
    natVersion: natScorer.engineVersion,
    isoVersion: isoScorer.engineVersion,
    natCorpusSize: natScorer.corpusSize,
    isoCorpusSize: isoScorer.corpusSize,
    isoLexicalSize: isoScorer.lexicalSize,
  };
}

function handleAuditBook(req) {
  if (!natScorer || !isoScorer) {
    throw new Error("Scorers not initialized; send cmd='init' first");
  }
  const sources = (req.sources || []).map((s) => String(s || "").trim() || "...");
  const drafts = (req.drafts || []).map((s) => String(s || "").trim() || "...");
  if (sources.length === 0 || sources.length !== drafts.length) {
    throw new Error("sources and drafts must be non-empty arrays of equal length");
  }

  const drift = isoScorer.scanPassageDrift(sources, drafts);
  const nat = natScorer.scorePassage(drafts);

  // Localize spans only on flagged or term-split verses (plus worst lines) to stay sub-second
  const spanIndicesSet = new Set();
  for (const idx of drift.flaggedVerses || []) spanIndicesSet.add(idx);
  for (const idx of nat.flaggedIndices || []) spanIndicesSet.add(idx);
  for (const ts of drift.termSplits || []) {
    for (const idx of ts.missingIndices || []) spanIndicesSet.add(idx);
    const dom = String(ts.dominantTarget || "").toLowerCase();
    for (const idx of ts.verseIndices || []) {
      const dLow = drafts[idx].toLowerCase();
      if (dom && !dLow.includes(dom)) {
        spanIndicesSet.add(idx);
      }
    }
  }

  // Cap detailed span localization per book at 150 worst indices so huge books stay fast
  const spanIndices = Array.from(spanIndicesSet)
    .filter((i) => i >= 0 && i < drafts.length)
    .sort((a, b) => {
      const sa = (drift.verseIsoScores?.[a] ?? 0) + (nat.lineScores?.[a] ?? 0);
      const sb = (drift.verseIsoScores?.[b] ?? 0) + (nat.lineScores?.[b] ?? 0);
      return sa - sb;
    })
    .slice(0, 150);

  const spanDetails = {};
  for (const idx of spanIndices) {
    const isoSpan = isoScorer.localizeSpans(sources[idx], drafts[idx]);
    const natSpan = natScorer.localizeSpans(drafts[idx]);
    spanDetails[String(idx)] = {
      safeMaskedTemplate: isoSpan.safeMaskedTemplate || null,
      worstSpanText: isoSpan.worstSpanText || "",
      missingTerms: (isoSpan.missingTerms || []).map((m) => ({
        sourceTerm: m.sourceTerm,
        expectedTarget: m.expectedTarget,
      })),
      foreignTokens: (isoSpan.foreignTokens || []).map((f) => ({
        token: f.token,
        reason: f.reason || "",
      })),
      natFlags: (natSpan.flags || []).map((fl) => ({
        kind: fl.kind,
        token: fl.token,
        tokenIndex: fl.tokenIndex,
        suggestedFix: fl.suggestedFix || null,
        reason: fl.reason || "",
      })),
    };
  }

  return {
    ok: true,
    iso: {
      meanVerseIso: drift.meanVerseIso,
      meanWin3Iso: drift.meanWin3Iso,
      transitionIso: drift.transitionIso,
      termConsistencyRate: drift.termConsistencyRate,
      flaggedVerses: drift.flaggedVerses || [],
      verseIsoScores: drift.verseIsoScores || [],
      shuntedVerseScores: drift.shuntedVerseScores || [],
      contextBleedScores: drift.contextBleedScores || [],
      boundaryShiftIndices: drift.boundaryShiftIndices || [],
      termSplits: (drift.termSplits || []).map((ts) => ({
        sourceWord: ts.sourceWord,
        dominantTarget: ts.dominantTarget,
        formCounts: ts.formCounts || {},
        verseIndices: ts.verseIndices || [],
        missingIndices: ts.missingIndices || [],
      })),
    },
    nat: {
      meanTotal: nat.meanTotal,
      medianTotal: nat.medianTotal,
      p10Total: nat.p10Total,
      meanConformalP: nat.meanConformalP,
      flaggedIndices: nat.flaggedIndices || [],
      lineScores: nat.lineScores || [],
    },
    spanDetails,
  };
}

function handleScoreCandidates(req) {
  if (!natScorer || !isoScorer) {
    throw new Error("Scorers not initialized; send cmd='init' first");
  }
  const source = String(req.source || "").trim() || "...";
  const candidates = (req.candidates || []).map((c) => String(c || "").trim() || "...");
  if (candidates.length === 0) {
    return { ok: true, scores: [] };
  }
  const isoScores = isoScorer.scoreBatch(source, candidates);
  const natScores = natScorer.scoreBatch(candidates);
  const scores = candidates.map((_, idx) => ({
    isoTotal: isoScores[idx].total,
    isoResidual: isoScores[idx].residual,
    isoConformalP: isoScores[idx].conformalP ?? null,
    natTotal: natScores[idx].total,
    natConformalP: natScores[idx].conformalP,
    combined: 0.6 * isoScores[idx].total + 0.4 * natScores[idx].total,
    diagnostics: [
      ...(isoScores[idx].diagnostics || []),
      ...(natScores[idx].diagnostics || []),
    ],
  }));
  return { ok: true, scores };
}

async function main() {
  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    let req;
    try {
      req = JSON.parse(trimmed);
    } catch (err) {
      process.stdout.write(JSON.stringify({ ok: false, error: String(err) }) + "\n");
      continue;
    }

    try {
      let resp;
      if (req.cmd === "init") {
        resp = await handleInit(req);
      } else if (req.cmd === "audit_book") {
        resp = handleAuditBook(req);
      } else if (req.cmd === "score_candidates") {
        resp = handleScoreCandidates(req);
      } else if (req.cmd === "close") {
        disposeScorers();
        process.stdout.write(JSON.stringify({ ok: true }) + "\n");
        break;
      } else {
        resp = { ok: false, error: `Unknown cmd: ${req.cmd}` };
      }
      process.stdout.write(JSON.stringify(resp) + "\n");
    } catch (err) {
      process.stdout.write(
        JSON.stringify({
          ok: false,
          error: err && err.stack ? err.stack : String(err),
        }) + "\n"
      );
    }
  }
  disposeScorers();
}

main().catch((err) => {
  console.error(err);
  disposeScorers();
  process.exit(1);
});
