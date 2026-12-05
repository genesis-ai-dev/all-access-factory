#!/usr/bin/env tsx
/**
 * Project Rosetta -> Aquilla 66-Book Whole-Bible Importer
 *
 * Uses Aquilla's exact sanctioned Identity & Sync HTTP APIs (same contract as
 * `aquilla/scripts/import-blackfoot-john.ts`):
 *   1. Finds or creates the target organization (default: "Frontier"; falls back to
 *      personal workspace if org creation fails or isn't permitted).
 *   2. Creates the project (e.g. `mgh-rosetta-pilot-v2`).
 *   3. Imports all 66 books as paired Source (English ULB) + Target (`mgh`) USFM files
 *      into Aquilla (`30,952` canonical verses each).
 *
 * Usage (Production aquilla.app):
 *   # Copy your bearer token from aquilla.app DevTools (Application -> LocalStorage / Network Authorization header)
 *   ACCESS_TOKEN="<jwt>" npx --prefix /Users/ryderwishart/frontierrnd/aquilla tsx \
 *     /Users/ryderwishart/frontierrnd/all-access-factory/scripts/import_to_aquilla.ts --prod --iso mgh
 *
 * Usage (Local Dev `pnpm dev` in ~/frontierrnd/aquilla):
 *   npx --prefix /Users/ryderwishart/frontierrnd/aquilla tsx \
 *     /Users/ryderwishart/frontierrnd/all-access-factory/scripts/import_to_aquilla.ts --iso mgh
 */

import { readFileSync } from "node:fs"
import { randomUUID } from "node:crypto"
import { join, dirname } from "node:path"
import { fileURLToPath } from "node:url"

const __dirname = dirname(fileURLToPath(import.meta.url))
const ROOT = join(__dirname, "..")

const args = process.argv.slice(2)
const isProd = args.includes("--prod")
const getArg = (flag: string, def: string) => {
  const i = args.indexOf(flag)
  return i >= 0 && args[i + 1] ? args[i + 1] : def
}

const ISO = getArg("--iso", "mgh")
const ORG_NAME = getArg("--org", "Frontier")
const PROJECT_ID = getArg("--project-id", `${ISO}-rosetta-pilot-v2`)
const PROJECT_NAME = getArg("--project-name", "Makhuwa-Meetto (mgh) — Project Rosetta Pilot")
const LIMIT_BOOKS = parseInt(getArg("--limit-books", "66"), 10)

const AUTH = process.env.AUTH_BASE ?? (isProd ? "https://api.aquilla.app/identity" : "http://127.0.0.1:8788")
const SYNC = process.env.SYNC_BASE ?? (isProd ? "https://api.aquilla.app/sync" : "http://127.0.0.1:8789")
const ACCESS_TOKEN = process.env.ACCESS_TOKEN

interface QaRow {
  vref: string
  book: string
  source_en: string
  mgh: string
  provenance: string
  badge: string
}

async function getUserJwt(): Promise<string> {
  if (ACCESS_TOKEN) return ACCESS_TOKEN.replace(/^Bearer\s+/i, "").trim()
  if (isProd) {
    throw new Error(
      "ACCESS_TOKEN is required for --prod (https://api.aquilla.app/identity). " +
      "Copy your Aquilla JWT from browser DevTools or run without --prod against local `pnpm dev`."
    )
  }
  const res = await fetch(`${AUTH}/__dev__/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: "{}",
  })
  if (!res.ok) throw new Error(`dev login HTTP ${res.status}: ${await res.text()}`)
  return ((await res.json()) as { access_token: string }).access_token
}

async function findOrCreateOrg(jwt: string, preferredName: string): Promise<{ id?: number; name: string }> {
  const listRes = await fetch(`${AUTH}/api/v2/orgs`, {
    headers: { Authorization: `Bearer ${jwt}` },
  })
  if (listRes.ok) {
    const body = (await listRes.json()) as { orgs?: Array<{ id: number; name: string }> } | Array<{ id: number; name: string }>
    const orgs = Array.isArray(body) ? body : (body.orgs ?? [])
    const existing = orgs.find((o) => o.name.trim().toLowerCase() === preferredName.toLowerCase())
    if (existing) {
      console.log(`  [ORG] Found existing "${existing.name}" (id=${existing.id})`)
      return existing
    }
    // Try creating preferred org
    const createRes = await fetch(`${AUTH}/api/v2/orgs`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${jwt}` },
      body: JSON.stringify({ name: preferredName }),
    })
    if (createRes.ok) {
      const created = (await createRes.json()) as { id: number; name: string }
      console.log(`  [ORG] Created "${created.name}" (id=${created.id})`)
      return created
    }
    console.warn(`  [ORG] Could not create "${preferredName}" (HTTP ${createRes.status}); falling back to personal/Ryder workspace.`)
    const ryder = orgs.find((o) => /ryder|personal/i.test(o.name)) ?? orgs[0]
    if (ryder) {
      console.log(`  [ORG] Using fallback "${ryder.name}" (id=${ryder.id})`)
      return ryder
    }
  }
  return { name: "default" }
}

async function ensureProject(jwt: string, projectId: string, name: string, orgId?: number): Promise<void> {
  const res = await fetch(`${AUTH}/api/v2/projects`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${jwt}` },
    body: JSON.stringify(orgId != null ? { id: projectId, name, orgId } : { id: projectId, name }),
  })
  if (res.ok) {
    console.log(`  [PROJECT] Created "${name}" (${projectId})`)
    return
  }
  if (res.status === 409) {
    console.log(`  [PROJECT] Project "${projectId}" already exists — importing into it.`)
    return
  }
  throw new Error(`POST /api/v2/projects HTTP ${res.status}: ${await res.text()}`)
}

async function mintSyncToken(jwt: string, projectId: string, fileId: string, projectName: string): Promise<string> {
  const res = await fetch(`${AUTH}/api/v2/sync-token`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${jwt}` },
    body: JSON.stringify({ projectId, fileId, projectName }),
  })
  if (!res.ok) throw new Error(`sync-token HTTP ${res.status}: ${await res.text()}`)
  return ((await res.json()) as { token: string }).token
}

async function importBookRole(
  jwt: string,
  bookCode: string,
  verses: QaRow[],
  role: "source" | "target",
): Promise<number> {
  const fileId = randomUUID()
  const token = await mintSyncToken(jwt, PROJECT_ID, fileId, PROJECT_NAME)
  let prev: string | null = null
  const cells = verses.map((v, i) => {
    const cellId = randomUUID()
    const cell = {
      id: randomUUID(),
      cellId,
      anchorCellId: prev,
      value: role === "source" ? v.source_en : v.mgh,
      type: "verse",
      canonicalRef: v.vref,
      sequenceIndex: i,
    }
    prev = cellId
    return cell
  })

  const res = await fetch(`${SYNC}/import`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: JSON.stringify({
      projectId: PROJECT_ID,
      fileId,
      file: {
        id: randomUUID(),
        name: `${bookCode} (${role === "source" ? "English ULB" : `Makhuwa-Meetto ${ISO}`})`,
        fileType: "usfm",
        role,
        kind: "usfm",
        importFormat: "usfm",
        parserVersion: "rosetta-pilot-v2",
        sourceLanguage: role === "source" ? "eng" : ISO,
        bookCode,
      },
      cells,
      clientTs: Date.now(),
    }),
  })
  if (!res.ok) throw new Error(`/import ${bookCode} (${role}) HTTP ${res.status}: ${await res.text()}`)
  const data = (await res.json()) as { accepted: number }
  return data.accepted
}

async function main() {
  const qaPath = join(ROOT, "runs", `${ISO}_pilot`, "qa_audit_v2.jsonl")
  console.log(`Project Rosetta Aquilla Importer -> ${AUTH} | ${SYNC}`)
  console.log(`  Source corpus: ${qaPath}`)

  const rows: QaRow[] = readFileSync(qaPath, "utf8")
    .split("\n")
    .filter((l) => l.trim().length > 0)
    .map((l) => JSON.parse(l) as QaRow)

  const byBook = new Map<string, QaRow[]>()
  for (const r of rows) {
    const arr = byBook.get(r.book) ?? []
    arr.push(r)
    byBook.set(r.book, arr)
  }

  const jwt = await getUserJwt()
  const org = await findOrCreateOrg(jwt, ORG_NAME)
  await ensureProject(jwt, PROJECT_ID, PROJECT_NAME, org.id)

  const books = [...byBook.entries()].slice(0, LIMIT_BOOKS)
  let totalSrc = 0
  let totalTgt = 0
  for (let i = 0; i < books.length; i++) {
    const [bookCode, verses] = books[i]
    const nSrc = await importBookRole(jwt, bookCode, verses, "source")
    const nTgt = await importBookRole(jwt, bookCode, verses, "target")
    totalSrc += nSrc
    totalTgt += nTgt
    if ((i + 1) % 10 === 0 || i + 1 === books.length) {
      console.log(`  [IMPORT] ${i + 1}/${books.length} books | source=${totalSrc.toLocaleString()} | target=${totalTgt.toLocaleString()} verses`)
    }
  }

  const appBase = isProd ? "https://aquilla.app" : "http://127.0.0.1:5173"
  console.log(`\nDONE! Open in Aquilla: ${appBase}/project/${PROJECT_ID}`)
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
