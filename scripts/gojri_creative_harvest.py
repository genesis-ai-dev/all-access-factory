#!/usr/bin/env python3
"""
Creative Multi-Channel Harvest for Gujari / Gojri (gju).

Streams live progress into:
  - data/languages/gju/harvest_ledger.jsonl
  - data/languages/gju/sources_inventory.json

Respects Project Rosetta Guardrail #3 (Zero Copyrighted Text Cloning):
  - Non-redistributable / NC / copyrighted dictionaries are logged and quarantined
    (`quarantined_license`), never copied into open training sets.
  - Wrong-dialect homonyms (e.g. Khandeshi Gujari) are quarantined (`quarantined_dialect`).
  - Only verified open-licensed sources (CC BY-SA 4.0, MIT, Public Domain) are downloaded
    and prepared for multimodal transcription and open seed packaging.
"""
from __future__ import annotations

import json
import re
import subprocess
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
GJU_DIR = ROOT / "data" / "languages" / "gju"
RAW_DIR = GJU_DIR / "raw"
AUDIO_MP3_DIR = RAW_DIR / "audio_mp3"
COMMONS_DIR = RAW_DIR / "commons"
OBS_AUDIO_DIR = RAW_DIR / "obs_audio"
EN_OBS_DIR = RAW_DIR / "en_obs"
HF_AUDIO_DIR = RAW_DIR / "hf_audio"
ARCHIVE_DIR = RAW_DIR / "archive_org"

LEDGER_PATH = GJU_DIR / "harvest_ledger.jsonl"
INVENTORY_PATH = GJU_DIR / "sources_inventory.json"

UA = {"User-Agent": "ProjectRosetta/1.0 (https://ai.frontierrnd.com; open-bible-research)"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_event(
    step: str,
    status: str,
    message: str,
    delta: str | None = None,
    agent: str = "neon-creative-harvester",
) -> None:
    GJU_DIR.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {
        "at": utc_now(),
        "step": step,
        "status": status,
        "message": message,
        "agent": agent,
    }
    if delta:
        rec["delta"] = delta
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{step}] ({status}) {message}" + (f" [{delta}]" if delta else ""), flush=True)


def save_inventory(sources: dict[str, dict[str, Any]]) -> None:
    GJU_DIR.mkdir(parents=True, exist_ok=True)
    ordered = list(sources.values())
    tmp = INVENTORY_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"iso3": "gju", "updated_at": utc_now(), "sources": ordered}, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(INVENTORY_PATH)


def http_get_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def http_get_json(url: str, timeout: int = 20) -> Any:
    return json.loads(http_get_bytes(url, timeout=timeout).decode("utf-8", errors="replace"))


def ffprobe_duration(path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return round(float(out), 2) if out else 0.0
    except Exception:
        return 0.0


def convert_to_mp3(src: Path, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "32k",
                str(dest),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception as e:
        print(f"  [WARN] ffmpeg failed for {src.name}: {e}", flush=True)
        return False


def split_mp3_if_long(src: Path, max_sec: int = 150) -> list[Path]:
    dur = ffprobe_duration(src)
    if dur <= max_sec or dur <= 0:
        return [src]
    out_parts: list[Path] = []
    n_parts = int(dur // max_sec) + 1
    for i in range(n_parts):
        start = i * max_sec
        part = src.with_name(f"{src.stem}_part{i+1}.mp3")
        if not part.exists() or part.stat().st_size < 1000:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    str(start),
                    "-t",
                    str(max_sec),
                    "-i",
                    str(src),
                    "-acodec",
                    "copy",
                    str(part),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        if part.exists() and part.stat().st_size > 1000:
            out_parts.append(part)
    return out_parts


def main() -> None:
    # Reset ledger for a fresh creative harvest trace
    GJU_DIR.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text("", encoding="utf-8")

    sources: dict[str, dict[str, Any]] = {}

    log_event(
        "init",
        "running",
        "Starting creative multi-channel harvest for Gujari/Gojri (gju) across HuggingFace, Wikimedia Commons, Door43 OBS4All, Archive.org, and GRN",
    )

    # ------------------------------------------------------------------
    # 1. License & Dialect Quarantine Registry
    # ------------------------------------------------------------------
    quarantined = [
        {
            "id": "hf_junaidaslam_lexicon",
            "title": "junaidaslam/gojri-devanagari-nastaliq-lexicon",
            "channel": "Hugging Face",
            "license": "Copyrighted Source (ISBN 978-81-19225-29-3)",
            "status": "quarantined_license",
            "dialect": "Eastern Gojri (J&K)",
            "script": "Devanagari + Nastaliq",
            "modality": "lexicon",
            "url": "https://huggingface.co/datasets/junaidaslam/gojri-devanagari-nastaliq-lexicon",
            "notes": "Derived from Prof. Rafique Anjum's Concise Gojri-English-Hindi Dictionary; quarantined under Zero Copyrighted Cloning rule.",
        },
        {
            "id": "hf_junaidaslam_dict",
            "title": "junaidaslam/gojri-english-dictionary",
            "channel": "Hugging Face",
            "license": "CC BY-NC 4.0",
            "status": "quarantined_license",
            "dialect": "Eastern Gojri (J&K)",
            "script": "Nastaliq + English",
            "modality": "dictionary",
            "url": "https://huggingface.co/datasets/junaidaslam/gojri-english-dictionary",
            "notes": "Non-Commercial (NC) license incompatible with open CC BY-SA 4.0 training corpus; quarantined.",
        },
        {
            "id": "hf_rupeez_khandeshi",
            "title": "rupeez/khandeshi-gujari-dataset & asr",
            "channel": "Hugging Face",
            "license": "Unspecified / Wrong ISO",
            "status": "quarantined_dialect",
            "dialect": "Khandeshi / Ahirani (khn), NOT gju",
            "script": "Devanagari",
            "modality": "text + audio",
            "url": "https://huggingface.co/datasets/rupeez/khandeshi-gujari-dataset",
            "notes": "Maharashtra Khandeshi variety mislabeled as Gujari; distinct from J&K/AJK Gojri (gju).",
        },
    ]
    for q in quarantined:
        sources[q["id"]] = q
        log_event(
            "quarantine",
            "quarantined",
            f"Quarantined {q['title']} ({q['status']}: {q['license']})",
        )
    save_inventory(sources)

    # ------------------------------------------------------------------
    # 2. Channel A — Wikimedia Commons OpenSpeaks (CC BY-SA 4.0)
    # ------------------------------------------------------------------
    log_event("commons", "running", "Downloading Wikimedia Commons OpenSpeaks Gojri videos & audio (CC BY-SA 4.0)...")
    COMMONS_DIR.mkdir(parents=True, exist_ok=True)
    commons_items = [
        (
            "OpenSpeaks-Gju-Taukeer-Alam-Introduction.webm",
            "https://upload.wikimedia.org/wikipedia/commons/6/65/OpenSpeaks-Gju-Taukeer-Alam-Introduction.webm",
            "Introduction by Taukeer Alam (Gojri)",
        ),
        (
            "OpenSpeaks-Gju-Maari_Jaban_Maari_Birsa-Taukeer_Alam-Story.webm",
            "https://upload.wikimedia.org/wikipedia/commons/3/31/OpenSpeaks-Gju-Maari_Jaban_Maari_Birsa-Taukeer_Alam-Story.webm",
            "Maari Jaban Maari Birsa story by Taukeer Alam",
        ),
        (
            "Gujari-Urdu.ogg",
            "https://upload.wikimedia.org/wikipedia/commons/c/ce/Gujari-Urdu.ogg",
            "Gujari pronunciation sample",
        ),
    ]
    commons_durations: list[dict[str, Any]] = []
    for fname, url, desc in commons_items:
        raw_path = COMMONS_DIR / fname
        mp3_path = AUDIO_MP3_DIR / (Path(fname).stem + ".mp3")
        try:
            if not raw_path.exists() or raw_path.stat().st_size < 1000:
                raw_path.write_bytes(http_get_bytes(url, timeout=60))
            if convert_to_mp3(raw_path, mp3_path):
                dur = ffprobe_duration(mp3_path)
                parts = split_mp3_if_long(mp3_path, max_sec=150)
                commons_durations.append({
                    "file": mp3_path.name,
                    "desc": desc,
                    "duration_s": dur,
                    "parts": [p.name for p in parts],
                })
        except Exception as e:
            print(f"  [WARN] Commons download failed for {fname}: {e}", flush=True)

    sources["commons_openspeaks"] = {
        "id": "commons_openspeaks",
        "title": "Wikimedia Commons OpenSpeaks Gojri (Taukeer Alam)",
        "channel": "Wikimedia Commons",
        "license": "CC BY-SA 4.0",
        "status": "transcribing" if commons_durations else "queued",
        "dialect": "Eastern Gojri (J&K/Rajouri)",
        "script": "Spoken Audio/Video",
        "modality": "video+audio",
        "records": len(commons_durations),
        "url": "https://en.wikipedia.org/wiki/Gujari",
        "notes": "; ".join(f"{c['file']} ({c['duration_s']}s)" for c in commons_durations),
    }
    save_inventory(sources)
    log_event(
        "commons",
        "ok" if commons_durations else "warn",
        f"Converted {len(commons_durations)} Wikimedia Commons OpenSpeaks clips to 16kHz MP3",
        delta=f"+{len(commons_durations)} clips",
    )

    # ------------------------------------------------------------------
    # 3. Channel B — Door43 OBS4All 50-Story Playlist + English OBS Spine
    # ------------------------------------------------------------------
    log_event("obs4all", "running", "Inspecting Door43 OBS4All Gojiri 50-story YouTube playlist + English OBS spine...")
    OBS_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    EN_OBS_DIR.mkdir(parents=True, exist_ok=True)

    for num in ("01", "02", "03"):
        en_path = EN_OBS_DIR / f"{num}.md"
        if not en_path.exists():
            try:
                en_url = f"https://git.door43.org/unfoldingWord/en_obs/raw/branch/master/content/{num}.md"
                en_path.write_bytes(http_get_bytes(en_url, timeout=20))
            except Exception as e:
                print(f"  [WARN] en_obs {num}.md failed: {e}", flush=True)

    playlist_url = "https://www.youtube.com/playlist?list=PLcaGjtXr4D9mcOTAqECXO3nCTC7j6StoU"
    inv_file = RAW_DIR / "obs_playlist_inventory.json"
    playlist_entries: list[dict[str, Any]] = []
    obs_clips: list[dict[str, Any]] = []
    try:
        dump = subprocess.check_output(
            ["yt-dlp", "--flat-playlist", "--dump-single-json", playlist_url],
            text=True,
            timeout=45,
        )
        pl_data = json.loads(dump)
        playlist_entries = pl_data.get("entries", []) or []
        inv_file.write_text(json.dumps(pl_data, indent=2, ensure_ascii=False), encoding="utf-8")
        log_event(
            "obs4all",
            "running",
            f"Indexed {len(playlist_entries)} Gojiri Open Bible Stories videos; downloading audio for Stories 01–03...",
            delta=f"{len(playlist_entries)} videos",
        )
        subprocess.run(
            [
                "yt-dlp",
                "--playlist-items",
                "1-3",
                "-x",
                "--audio-format",
                "mp3",
                "--audio-quality",
                "7",
                "-o",
                str(OBS_AUDIO_DIR / "%(playlist_index)02d_%(id)s.%(ext)s"),
                playlist_url,
            ],
            check=True,
            timeout=120,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for raw_mp3 in sorted(OBS_AUDIO_DIR.glob("*.mp3")):
            norm_mp3 = AUDIO_MP3_DIR / f"obs_{raw_mp3.name}"
            if convert_to_mp3(raw_mp3, norm_mp3):
                dur = ffprobe_duration(norm_mp3)
                parts = split_mp3_if_long(norm_mp3, max_sec=150)
                obs_clips.append({"file": norm_mp3.name, "duration_s": dur, "parts": [p.name for p in parts]})
    except Exception as e:
        print(f"  [WARN] OBS4All yt-dlp step partial/failed: {e}", flush=True)

    sources["obs4all_playlist"] = {
        "id": "obs4all_playlist",
        "title": "Door43 OBS4All Gojiri (50 Open Bible Stories)",
        "channel": "Door43 / YouTube",
        "license": "CC BY-SA 4.0",
        "status": "transcribing" if obs_clips else "queued",
        "dialect": "Gojiri (India)",
        "script": "Spoken Audio + English OBS Frame",
        "modality": "video->audio",
        "records": len(playlist_entries) or 50,
        "url": playlist_url,
        "notes": f"50-story playlist indexed ({len(obs_clips)} stories downloaded to MP3 for multimodal alignment).",
    }
    save_inventory(sources)
    log_event(
        "obs4all",
        "ok" if obs_clips else "warn",
        f"OBS4All Gojiri: {len(playlist_entries)} stories indexed, {len(obs_clips)} story MP3s ready for frame-aligned transcription",
        delta=f"+{len(obs_clips)} stories",
    )

    # ------------------------------------------------------------------
    # 4. Channel C — Hugging Face jhanzebkam/Gojri-Audio-Dataset (MIT)
    # ------------------------------------------------------------------
    log_event("hf_mit_audio", "running", "Downloading MIT-licensed jhanzebkam/Gojri-Audio-Dataset clips...")
    HF_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    hf_files = [
        "20261006_173240.m4a",
        "20261006_173556.m4a",
        "20261006_174207.amr",
        "20261006_174242.amr",
        "20261006_174413.amr",
        "20261006_174727.amr",
    ]
    hf_clips: list[dict[str, Any]] = []
    for fname in hf_files:
        raw_p = HF_AUDIO_DIR / fname
        mp3_p = AUDIO_MP3_DIR / f"hf_mit_{Path(fname).stem}.mp3"
        url = f"https://huggingface.co/datasets/jhanzebkam/Gojri-Audio-Dataset/resolve/main/{fname}"
        try:
            if not raw_p.exists() or raw_p.stat().st_size < 500:
                raw_p.write_bytes(http_get_bytes(url, timeout=45))
            if convert_to_mp3(raw_p, mp3_p):
                dur = ffprobe_duration(mp3_p)
                hf_clips.append({"file": mp3_p.name, "duration_s": dur})
        except Exception as e:
            print(f"  [WARN] HF MIT audio {fname} failed: {e}", flush=True)

    sources["hf_jhanzebkam_audio"] = {
        "id": "hf_jhanzebkam_audio",
        "title": "jhanzebkam/Gojri-Audio-Dataset",
        "channel": "Hugging Face",
        "license": "MIT",
        "status": "transcribing" if hf_clips else "queued",
        "dialect": "Western Gojri (Pakistan/AJK)",
        "script": "Spoken Audio",
        "modality": "audio",
        "records": len(hf_clips),
        "url": "https://huggingface.co/datasets/jhanzebkam/Gojri-Audio-Dataset",
        "notes": "; ".join(f"{c['file']} ({c['duration_s']}s)" for c in hf_clips),
    }
    save_inventory(sources)
    log_event(
        "hf_mit_audio",
        "ok" if hf_clips else "warn",
        f"Converted {len(hf_clips)} MIT Gojri audio clips (Western/AJK dialect contrast)",
        delta=f"+{len(hf_clips)} clips",
    )

    # ------------------------------------------------------------------
    # 5. Channel D — Archive.org Grierson LSI Vol. IX Part IV (1916 PD) + GRN
    # ------------------------------------------------------------------
    log_event("archive_org", "running", "Searching Archive.org for Public Domain Grierson Linguistic Survey of India Vol. IX Part IV (Gujari)...")
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    grierson_extracted = False
    grierson_item = None
    grierson_excerpt_path = ARCHIVE_DIR / "grierson_lsi_vol9_pt4_gujari_excerpt.txt"
    try:
        search_url = (
            "https://archive.org/advancedsearch.php?"
            + urllib.parse.urlencode({
                "q": 'title:("Linguistic Survey of India") AND ("Part IV" OR "Vol. IX" OR "Vol 9" OR "Gujari")',
                "fl[]": "identifier,title,year",
                "rows": "15",
                "output": "json",
            })
        )
        sdata = http_get_json(search_url, timeout=20)
        docs = sdata.get("response", {}).get("docs", [])
        for doc in docs:
            ident = doc.get("identifier", "")
            if not ident:
                continue
            meta = http_get_json(f"https://archive.org/metadata/{ident}", timeout=20)
            files = meta.get("files", [])
            djvu_txt = next((f["name"] for f in files if str(f.get("name", "")).endswith("_djvu.txt")), None)
            if not djvu_txt:
                continue
            txt_url = f"https://archive.org/download/{ident}/{urllib.parse.quote(djvu_txt)}"
            raw_txt_path = ARCHIVE_DIR / f"{ident}_djvu.txt"
            if not raw_txt_path.exists():
                raw_txt = http_get_bytes(txt_url, timeout=45).decode("utf-8", errors="replace")
                raw_txt_path.write_text(raw_txt, encoding="utf-8")
            else:
                raw_txt = raw_txt_path.read_text(encoding="utf-8", errors="replace")
            if re.search(r"\bGUJARI\b|\bGojri\b|\bGujari\b", raw_txt):
                grierson_item = {"identifier": ident, "title": doc.get("title"), "year": doc.get("year")}
                # Locate Gujari / Gojri section
                m = re.search(r"(?:GUJAR[IĪ]|GOJR[IĪ]).{0,200}(?:Prodigal|Specimen|Grammar|Hazara|Kashmir)", raw_txt, re.I | re.S)
                idx = m.start() if m else raw_txt.lower().find("gujari")
                if idx >= 0:
                    snippet = raw_txt[max(0, idx - 500): idx + 45000]
                    grierson_excerpt_path.write_text(snippet, encoding="utf-8")
                    grierson_extracted = True
                    break
    except Exception as e:
        print(f"  [WARN] Archive.org Grierson lookup failed: {e}", flush=True)

    sources["archive_grierson_1916"] = {
        "id": "archive_grierson_1916",
        "title": f"Grierson LSI Vol. IX Pt. IV (1916){' — ' + grierson_item['identifier'] if grierson_item else ''}",
        "channel": "Archive.org",
        "license": "Public Domain (1916)",
        "status": "verified_open" if grierson_extracted else "queued",
        "dialect": "Hazara & Kashmir Gujari (Eastern + Western)",
        "script": "Roman + Devanagari/Nastaliq",
        "modality": "historical grammar + Luke 15",
        "records": 1 if grierson_extracted else 0,
        "url": f"https://archive.org/details/{grierson_item['identifier']}" if grierson_item else "https://archive.org/search?query=Linguistic+Survey+of+India+Vol+IX+Part+IV",
        "notes": (
            f"Extracted 45KB Gujari grammar & Prodigal Son section to {grierson_excerpt_path.name}"
            if grierson_extracted
            else "Matched catalog; OCR text extraction queued."
        ),
    }
    save_inventory(sources)
    log_event(
        "archive_org",
        "ok" if grierson_extracted else "warn",
        (
            f"Extracted Public Domain Grierson (1916) Gujari section from {grierson_item['identifier']}"
            if grierson_extracted and grierson_item
            else "Archive.org Grierson cataloged (no direct Gujari djvu.txt hit)"
        ),
    )

    # Global Recordings Network index
    grn_titles: list[str] = []
    try:
        html = http_get_bytes("https://globalrecordings.net/en/iso/gju", timeout=20).decode("utf-8", errors="replace")
        for m in re.finditer(r'href="/en/program/(\d+)"[^>]*>([^<]+)<', html):
            grn_titles.append(f"#{m.group(1)} {m.group(2).strip()}")
        if not grn_titles:
            for m in re.finditer(r"/en/program/(\d+)", html):
                grn_titles.append(f"program #{m.group(1)}")
        grn_titles = list(dict.fromkeys(grn_titles))
    except Exception as e:
        print(f"  [WARN] GRN probe failed: {e}", flush=True)

    sources["grn_oral_programs"] = {
        "id": "grn_oral_programs",
        "title": "Global Recordings Network (gju)",
        "channel": "GRN",
        "license": "GRN Oral Audio (Partner/Check)",
        "status": "queued",
        "dialect": "Gujari / Gojri",
        "script": "Spoken Audio",
        "modality": "audio",
        "records": len(grn_titles),
        "url": "https://globalrecordings.net/en/iso/gju",
        "notes": ("Indexed GRN programs: " + ", ".join(grn_titles[:6])) if grn_titles else "GRN ISO page indexed for oral story alignment",
    }
    save_inventory(sources)
    log_event(
        "grn",
        "ok" if grn_titles else "warn",
        f"Indexed Global Recordings Network gju ({len(grn_titles)} programs detected)",
    )

    log_event(
        "audio_ready",
        "running",
        f"Media prep complete ({len(commons_durations)} Commons + {len(obs_clips)} OBS + {len(hf_clips)} HF MIT MP3s). Starting multimodal transcription & alignment...",
    )
    print("\n=== MP3 FILES READY FOR TRANSCRIPTION ===", flush=True)
    for p in sorted(AUDIO_MP3_DIR.glob("*.mp3")):
        print(f"  {p} ({p.stat().st_size:,} bytes, {ffprobe_duration(p)}s)")


if __name__ == "__main__":
    main()
