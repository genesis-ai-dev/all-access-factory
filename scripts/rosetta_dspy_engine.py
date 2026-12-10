#!/usr/bin/env python3
"""DSPy Grammar-Induction & Local Translation Engine for Project Rosetta.

Implements four controlled translation arms over a shared, frozen retrieval
context (`AQU2727Retriever` + `StatisticalSubwordIBM1`, or precomputed exemplars):
  - Arm 0 (`baseline`): Existing `rosetta_prompt_engine.build_forward_prompt`
  - Arm 1 (`dspy_rules`): `TranslateWithRulesModule` with Neon/LLM-induced rules
  - Arm 2 (`dspy_decomposed`): `Plan -> Draft -> Conditional Deterministic Repair`
  - Arm 3 (`dspy_compiled`): DSPy-compiled translator (`GEPA` / `MIPROv2` / `BootstrapFewShot`)

Enforces Project Rosetta Guardrail #2 (zero train/dev -> test leakage) and
Guardrail #3 (`Char4GramNonCloningGuard` <= 0.35).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import dspy
from pydantic import BaseModel, Field

from pilot_translate_and_bt import compute_chrf_score
from rosetta_prompt_engine import (
    Char4GramNonCloningGuard,
    NEGATION_WORDS_EN,
    StatisticalSubwordIBM1,
    build_forward_prompt,
    norm_nfc,
    tokenize,
)

try:
    from sacrebleu.metrics import CHRF as _SacrebleuCHRF

    _CHRF_PP = _SacrebleuCHRF(word_order=2)
except Exception:  # pragma: no cover - fallback when sacrebleu is unavailable
    _SacrebleuCHRF = None
    _CHRF_PP = None


# ---------------------------------------------------------------------------
# Metrics (exact ebiblebench chrF++ parity when sacrebleu is installed)
# ---------------------------------------------------------------------------

def sentence_chrf_pp(hypothesis: str, reference: str) -> float:
    """Compute sentence chrF++ (0-100 scale), matching ebiblebench CHRF(word_order=2)."""
    hyp = norm_nfc(hypothesis)
    ref = norm_nfc(reference)
    if not hyp or not ref:
        return 0.0
    if _CHRF_PP is not None:
        return float(_CHRF_PP.sentence_score(hyp, [ref]).score)
    return float(compute_chrf_score([hyp], [ref]))


def corpus_chrf_pp(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Compute corpus chrF++ (0-100 scale), matching ebiblebench CHRF(word_order=2)."""
    if not hypotheses or len(hypotheses) != len(references):
        return 0.0
    hyps = [norm_nfc(h) for h in hypotheses]
    refs = [norm_nfc(r) for r in references]
    if _CHRF_PP is not None:
        return float(_CHRF_PP.corpus_score(hyps, [refs]).score)
    return float(compute_chrf_score(hyps, refs))


# ---------------------------------------------------------------------------
# Guardrail #2: Zero Benchmark Leakage
# ---------------------------------------------------------------------------

def assert_zero_leakage(
    train_rows: Sequence[dict[str, Any]],
    dev_rows: Sequence[dict[str, Any]],
    test_rows: Sequence[dict[str, Any]],
) -> None:
    """Verify strict disjointness between (train U dev) and test across vref, target_index, and source_en."""
    seen_vrefs: set[str] = set()
    seen_indices: set[int] = set()
    seen_sources: set[str] = set()

    for row in list(train_rows) + list(dev_rows):
        vr = norm_nfc(str(row.get("vref") or row.get("verse_reference") or "")).upper()
        if vr:
            seen_vrefs.add(vr)
        idx = row.get("target_index")
        if idx is not None:
            seen_indices.add(int(idx))
        src = norm_nfc(str(row.get("source_en") or row.get("source_text") or "")).lower()
        if src:
            seen_sources.add(src)

    leaks: list[str] = []
    for i, row in enumerate(test_rows):
        vr = norm_nfc(str(row.get("vref") or row.get("verse_reference") or "")).upper()
        if vr and vr in seen_vrefs:
            leaks.append(f"vref:{vr}")
        idx = row.get("target_index")
        if idx is not None and int(idx) in seen_indices:
            leaks.append(f"target_index:{idx}")
        src = norm_nfc(str(row.get("source_en") or row.get("source_text") or "")).lower()
        if src and src in seen_sources:
            leaks.append(f"source_en[{i}]:{src[:40]}")

    if leaks:
        sample = ", ".join(leaks[:5])
        raise ValueError(f"Guardrail #2 leakage detected ({len(leaks)} overlaps): {sample}")


# ---------------------------------------------------------------------------
# Structured Grammar Models, Induction, and Deterministic Rule Retriever
# ---------------------------------------------------------------------------

class GrammarRule(BaseModel):
    rule_id: str = Field(default="r1", description="Short identifier like morph_past_1")
    category: str = Field(
        default="syntax",
        description="One of: syntax, morphology, case_postposition, tense_aspect, negation, proper_noun, orthography",
    )
    english_triggers: list[str] = Field(
        default_factory=list,
        description="Lowercase English words or cues that trigger this rule (e.g. 'not', 'to', 'said', 'will')",
    )
    rule_text: str = Field(description="Concise actionable grammar/orthography rule in <= 25 words")
    examples: list[str] = Field(default_factory=list, description="1-2 short observed examples")


class GrammarProfile(BaseModel):
    iso: str
    language_name: str
    rules: list[GrammarRule] = Field(default_factory=list)
    loanwords: list[str] = Field(default_factory=list)
    orthography_notes: str = ""


class InduceGrammarSignature(dspy.Signature):
    """Analyze aligned parallel examples and existing linguistic notes for a low-resource language.
    Extract concise, verifiable grammatical, morphological, orthographic, and loanword rules
    that help a small local model translate accurately without hallucinating."""

    language_name: str = dspy.InputField(desc="Target language name and ISO code")
    target_script: str = dspy.InputField(desc="Target writing script, e.g. Latin, Syriac, Devanagari, Nastaliq")
    sister_language: str = dspy.InputField(desc="Related pivot language if available, or none")
    parallel_sample: str = dspy.InputField(desc="Aligned training parallel examples (strictly from train split)")
    existing_notes: str = dspy.InputField(desc="Optional existing grammar dossier or orthography notes")

    rules: list[GrammarRule] = dspy.OutputField(
        desc="5 to 8 concise translation/grammar rules covering word order, case/affixes, tense, negation, proper nouns, and script"
    )
    loanwords: list[str] = dspy.OutputField(desc="Observed nativized loanwords or special particles")
    orthography_notes: str = dspy.OutputField(desc="2-3 sentence summary of spelling, diacritics, and punctuation conventions")


def _strip_json_fences(raw: str) -> str:
    s = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return s


def _coerce_grammar_rules(raw_rules: Any) -> list[GrammarRule]:
    if isinstance(raw_rules, str):
        try:
            raw_rules = json.loads(_strip_json_fences(raw_rules))
        except Exception:
            return []
    if not isinstance(raw_rules, list):
        return []
    out: list[GrammarRule] = []
    for idx, item in enumerate(raw_rules, start=1):
        if isinstance(item, GrammarRule):
            out.append(item)
        elif isinstance(item, dict):
            try:
                data = dict(item)
                data.setdefault("rule_id", f"r{idx}")
                out.append(GrammarRule(**data))
            except Exception:
                text = str(item.get("rule_text") or item.get("rule") or "").strip()
                if text:
                    out.append(GrammarRule(rule_id=f"r{idx}", category=str(item.get("category") or "syntax"), rule_text=text))
        elif isinstance(item, str) and item.strip():
            out.append(GrammarRule(rule_id=f"r{idx}", category="syntax", rule_text=item.strip()))
    return out


class GrammarInducer(dspy.Module):
    """DSPy module that induces a typed GrammarProfile strictly from train pairs."""

    def __init__(self) -> None:
        super().__init__()
        self.predict = dspy.Predict(InduceGrammarSignature)

    @staticmethod
    def format_sample(train_rows: Sequence[dict[str, Any]], max_sample: int = 35) -> str:
        if not train_rows:
            return ""
        step = max(1, len(train_rows) // max_sample)
        picked = list(train_rows)[::step][:max_sample]
        lines: list[str] = []
        for idx, r in enumerate(picked, start=1):
            en = norm_nfc(str(r.get("source_en") or r.get("source_text") or ""))
            tgt = norm_nfc(str(r.get("target") or r.get("reference_text") or ""))
            if not en or not tgt:
                continue
            sis = norm_nfc(str(r.get("source_sister") or ""))
            if sis:
                lines.append(f"{idx}. EN: {en} | SIS: {sis} | TGT: {tgt}")
            else:
                lines.append(f"{idx}. EN: {en} | TGT: {tgt}")
        return "\n".join(lines)

    def forward(
        self,
        iso: str,
        language_name: str,
        target_script: str,
        sister_language: str,
        train_rows: Sequence[dict[str, Any]],
        existing_notes: str = "",
        max_sample: int = 30,
    ) -> GrammarProfile:
        sample_str = self.format_sample(train_rows, max_sample=max_sample)
        if not sample_str:
            return GrammarProfile(iso=iso, language_name=language_name, orthography_notes=existing_notes[:400])
        lm = dspy.settings.lm
        ctx_lm = lm.copy(max_tokens=2048) if (lm is not None and hasattr(lm, "copy")) else lm
        try:
            with dspy.context(lm=ctx_lm):
                pred = self.predict(
                    language_name=f"{language_name} ({iso})",
                    target_script=target_script or "Latin",
                    sister_language=sister_language or "none",
                    parallel_sample=sample_str,
                    existing_notes=existing_notes[:1400] if existing_notes else "none",
                )
        except Exception as exc:
            # Recover partial JSON if truncated or slightly malformed
            raw_msg = str(exc)
            m = re.search(r"LM Response:\s*(\{.*\})", raw_msg, flags=re.DOTALL)
            if m:
                try:
                    import json_repair  # type: ignore

                    repaired = json_repair.loads(m.group(1))
                    if isinstance(repaired, dict):
                        rules = _coerce_grammar_rules(repaired.get("rules", []))
                        loans = [str(x).strip() for x in (repaired.get("loanwords") or []) if str(x).strip()]
                        ortho = norm_nfc(str(repaired.get("orthography_notes") or ""))
                        if rules:
                            return GrammarProfile(
                                iso=iso,
                                language_name=language_name,
                                rules=rules,
                                loanwords=loans[:30],
                                orthography_notes=ortho,
                            )
                except Exception:
                    pass
            return GrammarProfile(iso=iso, language_name=language_name, orthography_notes=existing_notes[:400])
        rules = _coerce_grammar_rules(getattr(pred, "rules", []))
        raw_loans = getattr(pred, "loanwords", [])
        if isinstance(raw_loans, str):
            loans = [x.strip() for x in raw_loans.split(",") if x.strip()]
        elif isinstance(raw_loans, list):
            loans = [str(x).strip() for x in raw_loans if str(x).strip()]
        else:
            loans = []
        ortho = norm_nfc(str(getattr(pred, "orthography_notes", "") or ""))
        return GrammarProfile(
            iso=iso,
            language_name=language_name,
            rules=rules,
            loanwords=loans[:30],
            orthography_notes=ortho,
        )


def induce_or_load_grammar(
    cache_path: Path,
    *,
    iso: str,
    language_name: str,
    target_script: str,
    sister_language: str,
    train_rows: Sequence[dict[str, Any]],
    existing_notes: str = "",
    refresh: bool = False,
) -> GrammarProfile:
    """Induce grammar strictly from train_rows and cache it on disk."""
    if cache_path.exists() and not refresh:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return GrammarProfile(**data)
        except Exception:
            pass
    inducer = GrammarInducer()
    profile = inducer(
        iso=iso,
        language_name=language_name,
        target_script=target_script,
        sister_language=sister_language,
        train_rows=train_rows,
        existing_notes=existing_notes,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return profile


class RuleRetriever:
    """Pure-CPU deterministic selector of verse-relevant GrammarRules."""

    _PREP_CUES = {"to", "in", "into", "from", "of", "for", "with", "on", "at", "by", "upon", "unto", "through"}
    _TENSE_CUES = {"will", "shall", "was", "were", "did", "had", "has", "have", "went", "came", "said", "spoke"}

    def __init__(self, profile: GrammarProfile | None) -> None:
        self.profile = profile
        self.rules: list[GrammarRule] = list(profile.rules) if profile else []

    def retrieve(self, source_en: str, k: int = 4) -> list[GrammarRule]:
        if not self.rules:
            return []
        src = norm_nfc(source_en)
        toks = set(tokenize(src))
        has_neg = bool(toks & {w.lower() for w in NEGATION_WORDS_EN if " " not in w})
        has_prep = bool(toks & self._PREP_CUES)
        has_tense = bool(toks & self._TENSE_CUES)
        has_proper = bool(re.search(r"(?<![.!?]\s)\b[A-Z][a-z]{2,}\b", src))

        scored: list[tuple[float, int, GrammarRule]] = []
        for idx, rule in enumerate(self.rules):
            score = 0.0
            cat = (rule.category or "").lower()
            triggers = {norm_nfc(t).lower() for t in (rule.english_triggers or []) if t.strip()}
            overlap = toks & triggers
            score += 2.0 * len(overlap)
            for trig in triggers:
                if " " in trig and trig in src.lower():
                    score += 2.0
            if has_neg and "neg" in cat:
                score += 1.5
            if has_prep and ("case" in cat or "postposition" in cat or "prep" in cat):
                score += 1.2
            if has_tense and ("tense" in cat or "aspect" in cat or "verb" in cat or "morph" in cat):
                score += 1.2
            if has_proper and ("proper" in cat or "noun" in cat or "name" in cat):
                score += 1.2
            if "syntax" in cat or "orthograph" in cat or "word_order" in cat:
                score += 0.5
            scored.append((score, -idx, rule))

        scored.sort(reverse=True)
        picked: list[GrammarRule] = [r for _, _, r in scored[:k]]

        # Guarantee at least one general syntax/orthography rule when available
        if picked and not any(("syntax" in (r.category or "").lower() or "orthograph" in (r.category or "").lower()) for r in picked):
            for _, _, r in scored[k:]:
                if "syntax" in (r.category or "").lower() or "orthograph" in (r.category or "").lower():
                    picked[-1] = r
                    break
        return picked

    def format_rules(self, source_en: str, k: int = 4) -> str:
        picked = self.retrieve(source_en, k=k)
        parts: list[str] = []
        for r in picked:
            ex = f" (e.g. {'; '.join(r.examples[:2])})" if r.examples else ""
            parts.append(f"[{r.category}] {r.rule_text}{ex}")
        if self.profile and self.profile.orthography_notes and len(parts) < k + 1:
            parts.append(f"[orthography] {self.profile.orthography_notes[:220]}")
        return "\n".join(parts) if parts else "Follow target exemplar orthography and word order strictly."


# ---------------------------------------------------------------------------
# Prompt Formatting Helpers & Output Cleaning
# ---------------------------------------------------------------------------

def format_exemplars_block(
    exemplars: Sequence[dict[str, Any]],
    sister_tag: str = "SIS",
    target_tag: str = "TGT",
) -> str:
    blocks: list[str] = []
    for ex in exemplars:
        en = norm_nfc(str(ex.get("source_en") or ex.get("source_text") or ""))
        tgt = norm_nfc(str(ex.get("target") or ex.get("reference_text") or ""))
        if not en or not tgt:
            continue
        sis = norm_nfc(str(ex.get("source_sister") or ""))
        lines = [f"EN: {en}"]
        if sis:
            lines.append(f"{sister_tag}: {sis}")
        lines.append(f"{target_tag}: {tgt}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_glossary_block(glossary: Sequence[tuple[str, str]]) -> str:
    if not glossary:
        return "none"
    return "; ".join(f"{s}={t}" for s, t in glossary)


def clean_translation_output(raw: str) -> str:
    txt = str(raw or "").strip()
    m = re.search(r"<translation>\s*(.*?)\s*</translation>", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        txt = m.group(1)
    else:
        txt = re.sub(r"^\s*<translation>\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"</?(?:translation|english)>.*$", "", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = txt.strip()
    if len(txt) >= 2 and ((txt[0] == '"' and txt[-1] == '"') or (txt[0] == "'" and txt[-1] == "'")):
        inner = txt[1:-1].strip()
        if inner:
            txt = inner
    return norm_nfc(txt)


def _extract_lm_text(resp: Any) -> str:
    if isinstance(resp, str):
        return resp
    if isinstance(resp, list) and resp:
        first = resp[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            return str(first.get("text") or first.get("content") or "")
    if isinstance(resp, dict):
        return str(resp.get("text") or resp.get("content") or "")
    return str(resp or "")


# ---------------------------------------------------------------------------
# Arm 0: Baseline Adapter (exact rosetta_prompt_engine.build_forward_prompt)
# ---------------------------------------------------------------------------

class BaselineAdapter:
    """Runs the existing rosetta_prompt_engine.build_forward_prompt against the configured LM."""

    def __call__(
        self,
        *,
        source_en: str,
        sister_text: str,
        exemplars: Sequence[dict[str, Any]],
        glossary: Sequence[tuple[str, str]],
        target_name: str,
        target_iso: str,
        sister_name: str = "",
        sister_tag: str = "SIS",
        grammar_notes: str | None = None,
    ) -> tuple[str, str]:
        prompt = build_forward_prompt(
            en_text=source_en,
            sister_text=sister_text,
            exemplars=exemplars,
            glossary=glossary,
            target_name=target_name,
            target_iso=target_iso,
            sister_name=sister_name,
            sister_tag=sister_tag,
            grammar_notes=grammar_notes,
        )
        lm = dspy.settings.lm
        if lm is None:
            raise RuntimeError("dspy.settings.lm is not configured")
        resp = lm(prompt)
        raw = _extract_lm_text(resp)
        return raw, clean_translation_output(raw)


# ---------------------------------------------------------------------------
# Arm 1 & Arm 2: DSPy Translation Signatures & Modules
# ---------------------------------------------------------------------------

class TranslateWithRulesSignature(dspy.Signature):
    """Translate the source verse faithfully into the target language, following the supplied
    exemplars, glossary mappings, and retrieved grammar rules. Output only the target verse text."""

    language_name: str = dspy.InputField(desc="Target language name and ISO code")
    target_script: str = dspy.InputField(desc="Expected target writing script")
    source_en: str = dspy.InputField(desc="English source verse to translate")
    sister_pivot: str = dspy.InputField(desc="Related pivot verse if available, else none")
    exemplars: str = dspy.InputField(desc="Parallel training exemplars")
    glossary: str = dspy.InputField(desc="Term-level glossary hints")
    grammar_rules: str = dspy.InputField(desc="Retrieved language-specific grammar and orthography rules")

    translation: str = dspy.OutputField(desc="Faithful translation in the target language only; no commentary")


class TranslateWithRulesModule(dspy.Module):
    """Arm 1 (and base module for Arm 3 compilation): single Predict with retrieved grammar rules."""

    def __init__(self) -> None:
        super().__init__()
        self.translate = dspy.Predict(TranslateWithRulesSignature)

    def forward(
        self,
        language_name: str,
        target_script: str,
        source_en: str,
        sister_pivot: str,
        exemplars: str,
        glossary: str,
        grammar_rules: str,
    ) -> dspy.Prediction:
        pred = self.translate(
            language_name=language_name,
            target_script=target_script or "Latin",
            source_en=source_en,
            sister_pivot=sister_pivot or "none",
            exemplars=exemplars,
            glossary=glossary or "none",
            grammar_rules=grammar_rules or "none",
        )
        cleaned = clean_translation_output(getattr(pred, "translation", ""))
        return dspy.Prediction(translation=cleaned, raw_translation=str(getattr(pred, "translation", "") or ""))


class PlanTranslationSignature(dspy.Signature):
    """Identify key target-language lexical equivalents and a concise morphological/word-order plan
    before drafting the verse."""

    language_name: str = dspy.InputField()
    source_en: str = dspy.InputField()
    exemplars: str = dspy.InputField()
    glossary: str = dspy.InputField()
    grammar_rules: str = dspy.InputField()

    key_terms: list[str] = dspy.OutputField(desc="3 to 8 concise 'source -> target' lexical mappings")
    morph_plan: str = dspy.OutputField(desc="1-2 sentence grammatical plan (word order, tense, case/negation)")


class DraftFromPlanSignature(dspy.Signature):
    """Draft the target verse using the aligned exemplars, key terms, and morphological plan.
    Output only the target language verse."""

    language_name: str = dspy.InputField()
    target_script: str = dspy.InputField()
    source_en: str = dspy.InputField()
    sister_pivot: str = dspy.InputField()
    exemplars: str = dspy.InputField()
    key_terms: list[str] = dspy.InputField()
    morph_plan: str = dspy.InputField()

    translation: str = dspy.OutputField(desc="Final target language verse only; no explanation")


class RepairDraftSignature(dspy.Signature):
    """Repair a flagged translation draft to fix missing concepts, script errors, or cloning issues.
    Output only the corrected target verse."""

    language_name: str = dspy.InputField()
    target_script: str = dspy.InputField()
    source_en: str = dspy.InputField()
    draft_translation: str = dspy.InputField()
    issue_flags: str = dspy.InputField()
    glossary: str = dspy.InputField()
    grammar_rules: str = dspy.InputField()

    translation: str = dspy.OutputField(desc="Corrected target verse only")


def _looks_excessive_ascii_on_non_latin(text: str, target_script: str) -> bool:
    script = (target_script or "Latin").lower()
    if "latin" in script or "roman" in script or not text.strip():
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 6:
        return False
    ascii_letters = sum(1 for ch in letters if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    return (ascii_letters / len(letters)) > 0.60


def detect_draft_issues(
    *,
    source_en: str,
    draft: str,
    target_script: str = "Latin",
    ibm1: StatisticalSubwordIBM1 | None = None,
    cloning_guard: Char4GramNonCloningGuard | None = None,
) -> list[str]:
    issues: list[str] = []
    if len(draft.strip()) < 3:
        issues.append("too_short_or_empty")
    if ibm1 is not None and ibm1.n_docs > 0 and draft.strip():
        sc = ibm1.score_pair(source_en, draft)
        if sc["stat_src_recall"] < 0.35:
            issues.append(f"low_ibm1_recall({sc['stat_src_recall']:.2f})")
    if cloning_guard is not None and draft.strip():
        ok, j = cloning_guard.check(draft)
        if not ok:
            issues.append(f"cloning_guard_failed({j:.2f})")
    if _looks_excessive_ascii_on_non_latin(draft, target_script):
        issues.append(f"non_latin_script_mismatch({target_script})")
    return issues


class DecomposedTranslatorModule(dspy.Module):
    """Arm 2: Plan -> Draft -> Conditional Deterministic Repair."""

    def __init__(
        self,
        *,
        ibm1: StatisticalSubwordIBM1 | None = None,
        cloning_guard: Char4GramNonCloningGuard | None = None,
    ) -> None:
        super().__init__()
        self.plan = dspy.Predict(PlanTranslationSignature)
        self.draft = dspy.Predict(DraftFromPlanSignature)
        self.repair = dspy.Predict(RepairDraftSignature)
        self.ibm1 = ibm1
        self.cloning_guard = cloning_guard

    def forward(
        self,
        language_name: str,
        target_script: str,
        source_en: str,
        sister_pivot: str,
        exemplars: str,
        glossary: str,
        grammar_rules: str,
    ) -> dspy.Prediction:
        p1 = self.plan(
            language_name=language_name,
            source_en=source_en,
            exemplars=exemplars,
            glossary=glossary or "none",
            grammar_rules=grammar_rules or "none",
        )
        raw_terms = getattr(p1, "key_terms", [])
        if isinstance(raw_terms, str):
            key_terms = [x.strip() for x in raw_terms.split(",") if x.strip()]
        elif isinstance(raw_terms, list):
            key_terms = [str(x).strip() for x in raw_terms if str(x).strip()]
        else:
            key_terms = []
        morph_plan = norm_nfc(str(getattr(p1, "morph_plan", "") or ""))

        p2 = self.draft(
            language_name=language_name,
            target_script=target_script or "Latin",
            source_en=source_en,
            sister_pivot=sister_pivot or "none",
            exemplars=exemplars,
            key_terms=key_terms,
            morph_plan=morph_plan or "Follow exemplars faithfully.",
        )
        cand = clean_translation_output(getattr(p2, "translation", ""))
        issues = detect_draft_issues(
            source_en=source_en,
            draft=cand,
            target_script=target_script,
            ibm1=self.ibm1,
            cloning_guard=self.cloning_guard,
        )
        repaired = False
        if issues:
            p3 = self.repair(
                language_name=language_name,
                target_script=target_script or "Latin",
                source_en=source_en,
                draft_translation=cand,
                issue_flags=", ".join(issues),
                glossary=glossary or "none",
                grammar_rules=grammar_rules or "none",
            )
            cand_repaired = clean_translation_output(getattr(p3, "translation", ""))
            if cand_repaired:
                cand = cand_repaired
                repaired = True

        return dspy.Prediction(
            translation=cand,
            key_terms=key_terms,
            morph_plan=morph_plan,
            repair_triggered=repaired,
            repair_issues=issues,
        )


# ---------------------------------------------------------------------------
# Metric & Compilation (Arm 3)
# ---------------------------------------------------------------------------

def make_rosetta_metric(
    *,
    ibm1: StatisticalSubwordIBM1 | None = None,
    cloning_guard: Char4GramNonCloningGuard | None = None,
    with_feedback: bool = False,
) -> Callable[..., Any]:
    """Build deterministic composite metric for DSPy optimization (0.0 on empty or cloning)."""

    def metric(
        example: Any,
        pred: Any,
        trace: Any = None,
        pred_name: Any = None,
        pred_trace: Any = None,
        program_trace: Any = None,
    ) -> Any:
        ref = norm_nfc(str(getattr(example, "translation", "") or ""))
        hyp = clean_translation_output(str(getattr(pred, "translation", "") or ""))
        if not hyp or not ref:
            if with_feedback:
                return dspy.Prediction(score=0.0, feedback="Empty translation output; must output target verse text.")
            return 0.0
        if cloning_guard is not None:
            ok, jac = cloning_guard.check(hyp)
            if not ok:
                if with_feedback:
                    return dspy.Prediction(
                        score=0.0,
                        feedback=f"Violated Char-4gram non-cloning guard (Jaccard={jac:.3f} > {cloning_guard.threshold}). Translate originally instead of copying reference idioms.",
                    )
                return 0.0

        chrf = sentence_chrf_pp(hyp, ref) / 100.0
        src_en = str(getattr(example, "source_en", "") or "")
        if ibm1 is not None and ibm1.n_docs > 0:
            sc = ibm1.score_pair(src_en, hyp)
            r = sc["stat_src_recall"]
            p = sc["stat_tgt_precision"]
            ibm1_f1 = (2.0 * r * p / (r + p)) if (r + p) > 0 else 0.0
        else:
            r = chrf
            p = chrf
            ibm1_f1 = chrf

        len_ratio = min(len(hyp), len(ref)) / max(len(hyp), len(ref), 1)
        score = round(0.70 * chrf + 0.20 * ibm1_f1 + 0.10 * len_ratio, 6)
        if with_feedback:
            fb = (
                f"chrF++={chrf*100:.1f}, ibm1_recall={r:.2f}, ibm1_prec={p:.2f}, len_ratio={len_ratio:.2f}. "
                f"Expected length ~{len(ref)} chars (got {len(hyp)})."
            )
            if chrf < 0.35:
                fb += f" Target style/orthography reference: '{ref[:90]}'."
            return dspy.Prediction(score=float(score), feedback=fb)
        return float(score)

    return metric


def build_dspy_examples(
    rows: Sequence[dict[str, Any]],
    *,
    language_name: str,
    target_script: str,
    exemplar_fn: Callable[[dict[str, Any]], Sequence[dict[str, Any]]],
    glossary_fn: Callable[[dict[str, Any]], Sequence[tuple[str, str]]],
    rule_retriever: RuleRetriever,
    sister_tag: str = "SIS",
    target_tag: str = "TGT",
) -> list[dspy.Example]:
    examples: list[dspy.Example] = []
    for r in rows:
        src_en = norm_nfc(str(r.get("source_en") or r.get("source_text") or ""))
        tgt = norm_nfc(str(r.get("target") or r.get("reference_text") or ""))
        if not src_en or not tgt:
            continue
        exs = exemplar_fn(r)
        gloss = glossary_fn(r)
        rules_str = rule_retriever.format_rules(src_en, k=4)
        ex = dspy.Example(
            language_name=language_name,
            target_script=target_script or "Latin",
            source_en=src_en,
            sister_pivot=norm_nfc(str(r.get("source_sister") or "")) or "none",
            exemplars=format_exemplars_block(exs, sister_tag=sister_tag, target_tag=target_tag),
            glossary=format_glossary_block(gloss),
            grammar_rules=rules_str,
            translation=tgt,
        ).with_inputs(
            "language_name",
            "target_script",
            "source_en",
            "sister_pivot",
            "exemplars",
            "glossary",
            "grammar_rules",
        )
        examples.append(ex)
    return examples


def compile_dspy_translator(
    student_module: dspy.Module,
    *,
    trainset: list[dspy.Example],
    valset: list[dspy.Example],
    metric: Callable[..., Any],
    gepa_metric: Callable[..., Any] | None = None,
    optimizer: str = "auto",
    reflection_lm: dspy.LM | None = None,
    save_path: Path | None = None,
    max_train: int = 20,
    max_val: int = 12,
    gepa_budget: int = 36,
) -> tuple[dspy.Module, str]:
    """Compile a DSPy translation module strictly on train/dev examples (never test)."""
    if not trainset:
        return student_module, "none(empty_trainset)"

    # Split internally if dev/val is tiny (< 6 examples), staying strictly inside train U dev
    tr = list(trainset[:max_train])
    va = list(valset[:max_val])
    if len(va) < 6 and len(tr) >= 12:
        split_at = max(6, len(tr) - 6)
        va = tr[split_at:] + va
        tr = tr[:split_at]

    chosen = optimizer.lower().strip()
    if chosen == "auto":
        if hasattr(dspy, "GEPA") and (reflection_lm is not None or dspy.settings.lm is not None) and len(tr) >= 10 and len(va) >= 6:
            chosen = "gepa"
        elif hasattr(dspy, "MIPROv2") and len(tr) >= 12 and len(va) >= 6:
            chosen = "mipro"
        else:
            chosen = "bootstrap"

    compiled: dspy.Module
    used_label = chosen

    if chosen == "gepa" and hasattr(dspy, "GEPA"):
        gepa_cls = getattr(dspy, "GEPA")
        tele = gepa_cls(
            metric=gepa_metric or metric,
            max_metric_calls=gepa_budget,
            reflection_minibatch_size=min(3, max(1, len(tr))),
            reflection_lm=reflection_lm or dspy.settings.lm,
            num_threads=1,
            seed=42,
        )
        compiled = tele.compile(student_module, trainset=tr, valset=va or tr[:6])
    elif chosen == "mipro" and hasattr(dspy, "MIPROv2"):
        tele = dspy.MIPROv2(
            metric=metric,
            auto=None,
            num_candidates=5,
            num_threads=1,
            max_bootstrapped_demos=3,
            max_labeled_demos=4,
            prompt_model=reflection_lm or dspy.settings.lm,
            task_model=dspy.settings.lm,
        )
        compiled = tele.compile(
            student_module,
            trainset=tr,
            valset=va or None,
            num_trials=6,
            minibatch=len(tr) > 12,
            minibatch_size=min(12, len(tr)),
            requires_permission_to_run=False,
        )
    else:
        used_label = "bootstrap"
        tele = dspy.BootstrapFewShot(
            metric=metric,
            max_bootstrapped_demos=3,
            max_labeled_demos=4,
            max_rounds=1,
        )
        compiled = tele.compile(student_module, trainset=tr[:12])

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            compiled.save(str(save_path))
        except Exception:
            pass

    return compiled, used_label


# ---------------------------------------------------------------------------
# Local LM Configuration
# ---------------------------------------------------------------------------

def configure_local_lm(
    base_url: str = "http://127.0.0.1:8080/v1",
    model: str = "gemma-4-26b",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: int = 180,
) -> dspy.LM:
    """Configure DSPy with a local OpenAI-compatible server (e.g. llama-swap) and JSONAdapter."""
    model_name = model if "/" in model else f"openai/{model}"
    lm = dspy.LM(
        model_name,
        api_base=base_url,
        api_key="local",
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    adapter = dspy.JSONAdapter() if hasattr(dspy, "JSONAdapter") else dspy.ChatAdapter()
    dspy.configure(lm=lm, adapter=adapter)
    return lm
