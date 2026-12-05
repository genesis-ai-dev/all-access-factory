import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");
const distDir = path.join(root, "dist");
fs.mkdirSync(distDir, { recursive: true });

await esbuild.build({
  entryPoints: [path.join(root, "src/server.ts")],
  bundle: true,
  platform: "node",
  format: "esm",
  target: "node22",
  outfile: path.join(distDir, "server.mjs"),
  banner: {
    js: 'import { createRequire } from "node:module"; const require = createRequire(import.meta.url);',
  },
  sourcemap: false,
});

const appJsResult = await esbuild.build({
  entryPoints: [path.join(root, "src/app.ts")],
  bundle: true,
  platform: "browser",
  format: "iife",
  target: "es2022",
  write: false,
  minify: false,
  define: {
    "process.env.NODE_ENV": '"production"',
  },
});

const appJs = appJsResult.outputFiles[0].text;
const appCss = fs.readFileSync(path.join(root, "src/app.css"), "utf8");
const safeJs = appJs.replace(/<\/script/gi, "<\\/script");

const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="color-scheme" content="light dark" />
  <title>Project Rosetta Launcher</title>
  <style>
${appCss}
  </style>
</head>
<body>
  <div id="app"></div>
  <script>
${safeJs}
  </script>
</body>
</html>
`;

fs.writeFileSync(path.join(distDir, "app.html"), html, "utf8");

const serverSize = (fs.statSync(path.join(distDir, "server.mjs")).size / 1024).toFixed(1);
const htmlSize = (fs.statSync(path.join(distDir, "app.html")).size / 1024).toFixed(1);
console.log(`Built dist/server.mjs (${serverSize} KB) and dist/app.html (${htmlSize} KB)`);
