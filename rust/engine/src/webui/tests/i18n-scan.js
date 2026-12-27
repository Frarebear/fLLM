// The source scan: every visible string must go through the catalogue lookup (tr()/trPlural in the
// Studio, crate::i18n::tr in the native app), apart from the short reviewed allow list below and the
// files that are being removed (listed as pending, never as translated).
// Run from the repository root:  node rust/engine/src/webui/tests/i18n.test.js   (see also desktop/native/tests/i18n.rs)
'use strict';
const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..', '..', '..', '..', '..');
const webui = path.join(root, 'rust/engine/src/webui');
const nativeSrc = path.join(root, 'desktop/native/src');

const REMOVED_SOON_WEB = ['code.js', 'codeprompts.js', 'agents.js', 'hooks.js', 'learn.js', 'browser.js', 'computer.js'];
const REMOVED_SOON_NATIVE = ['code.rs', 'learn.rs', 'learncards.rs', 'browser.rs', 'browsercards.rs', 'computer.rs', 'subagents.rs', 'agents.rs', 'hooks.rs', 'review.rs', 'autoapprove.rs', 'loopguard.rs', 'specs.rs', 'jobs.rs', 'plugins.rs'];
const PENDING_NATIVE = ['commands.rs', 'skills.rs', 'toolcard.rs', 'mcp.rs'];

// Reviewed allow list: literals that are not interface text. Each entry is a substring that may appear.
const ALLOW = [
  'fLLM', 'API', 'JSON', 'GGUF', 'KV', 'FPS', 'LoRA', 'MD', 'admin', 'backend', 'device', 'mode', 'CFG',
  'auto', 'none', 'left', 'right', 'off', 'on', 'true', 'false', 'null', 'undefined',
];

function listDir(dir, ext) {
  if (!fs.existsSync(dir)) return [];
  const out = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...listDir(p, ext));
    else if (e.name.endsWith(ext)) out.push(p);
  }
  return out;
}

function scanWeb() {
  const findings = [];
  const files = listDir(webui, '.js').map((p) => path.relative(webui, p));
  for (const rel of files) {
    if (REMOVED_SOON_WEB.includes(rel) || rel.startsWith('tests')) continue;
    const src = fs.readFileSync(path.join(webui, rel), 'utf8');
    // textContent / title / placeholder assignments with a bare literal that is not a tr() call
    for (const m of src.matchAll(/\.(?:textContent|title|placeholder)\s*=\s*(['"`])([^'"`]{3,})\1/g)) {
      const text = m[2];
      if (/^\s*$/.test(text)) continue;
      if (ALLOW.some((a) => text.trim() === a)) continue;
      // pure interpolation of numbers/placeholders carries no words of its own
      const words = text.replace(/\{[^}]*\}/g, '').replace(/[^A-Za-z ]/g, ' ').split(/\s+/).filter((w) => w.length > 2);
      if (words.length < 2) continue;
      findings.push(`${rel}: bare ${m[0].slice(0, 8)}… "${text.slice(0, 60)}"`);
    }
  }
  return findings;
}

function scanShell() {
  const html = fs.readFileSync(path.join(webui, 'shell.html'), 'utf8');
  const findings = [];
  // a visible text node in a span/div/button/p/h* that carries no data-i18n and is not a dynamic id slot
  for (const m of html.matchAll(/<(span|div|button|p|h1|h2|h3|summary|label|option|title)[^>]*>([^<]{2,})</g)) {
    const tag = m[0];
    const text = m[2].trim();
    if (!text || !/[A-Za-z]/.test(text)) continue;
    if (tag.includes('data-i18n')) continue;
    if (/^\$\{/.test(text) || text.startsWith('/*')) continue;
    if (ALLOW.some((a) => text === a)) continue;
    if (text === 'fLLM' || text === '0' || /^\d+(\.\d+)?$/.test(text)) continue;
    findings.push(`shell.html: <${m[1]}> "${text.slice(0, 60)}"`);
  }
  return findings;
}

function scanNative() {
  const findings = [];
  for (const file of listDir(nativeSrc, '.rs')) {
    const rel = path.relative(nativeSrc, file);
    const base = path.basename(file);
    if (REMOVED_SOON_NATIVE.includes(base) || PENDING_NATIVE.includes(base)) continue;
    if (base === 'i18n.rs') continue;
    const src = fs.readFileSync(file, 'utf8');
    for (const m of src.matchAll(/\btext\("((?:[^"\\]|\\.)*)"\)/g)) {
      const text = m[1];
      if (!/[A-Za-z]/.test(text) || text.trim().length < 2) continue;
      if (ALLOW.some((a) => text.trim() === a)) continue;
      findings.push(`${rel}: text("${text.slice(0, 60)}")`);
    }
  }
  return findings;
}

function pendingList() {
  const present = [];
  for (const f of REMOVED_SOON_WEB) if (fs.existsSync(path.join(webui, f))) present.push(`webui/${f}`);
  for (const f of REMOVED_SOON_NATIVE) if (fs.existsSync(path.join(nativeSrc, f))) present.push(`native/${f}`);
  for (const f of PENDING_NATIVE) if (fs.existsSync(path.join(nativeSrc, f))) present.push(`native/${f} (pending)`);
  return present;
}

const CODEISH = new Set(['${NAME}', '.gguf', '.jsonl', '.safetensors', '/metrics', '.fllm/memory.md', '0 selected', '0/8 busy', 'A', 'CPU', 'Down', 'Enter', 'Esc', 'F32']);

function decodeEntities(s) {
  return s.replace(/&amp;/g, '&').replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&quot;/g, '"').replace(/&#39;/g, "'");
}

/** Every catalogue key the code or the page actually uses (single source for the used-key test). */
function usedKeys() {
  const used = new Set();
  const html = fs.readFileSync(path.join(webui, 'shell.html'), 'utf8');
  // (-aria-label needs two suffix segments; the old (?:-[a-z]+)? matched only -aria and stopped there)
  for (const m of html.matchAll(/data-i18n(?:-[a-z]+)*="([^"]*)"/g)) {
    const k = decodeEntities(m[1]);
    if (!CODEISH.has(k)) used.add(k);
  }
  for (const file of listDir(webui, '.js')) {
    const rel = path.relative(webui, file);
    if (REMOVED_SOON_WEB.includes(rel) || rel === 'i18n.js' || rel.startsWith('tests')) continue;
    const src = fs.readFileSync(file, 'utf8');
    for (const m of src.matchAll(/\btr(?:Plural)?\s*\(\s*"((?:[^"\\]|\\.)*)"/g)) used.add(JSON.parse(`"${m[1]}"`));
    for (const m of src.matchAll(/\btr(?:Plural)?\s*\(\s*'([^']*)'/g)) used.add(m[1]);
  }
  for (const file of listDir(nativeSrc, '.rs')) {
    const base = path.basename(file);
    const relRs = path.relative(nativeSrc, file).split(path.sep).join('/');
    if (relRs.startsWith('code/') || REMOVED_SOON_NATIVE.includes(base) || PENDING_NATIVE.includes(base) || base === 'i18n.rs') continue;
    const src = fs.readFileSync(file, 'utf8');
    for (const m of src.matchAll(/\btr(?:_plural)?\s*\("((?:[^"\\]|\\.)*)"/g)) used.add(JSON.parse(`"${m[1]}"`));
    for (const m of src.matchAll(/\btext_in\([^,]+,\s*"((?:[^"\\]|\\.)*)"/g)) used.add(JSON.parse(`"${m[1]}"`));
  }
  // infrastructure keys the picker and the tests use directly
  used.add('catalogue.help');
  return used;
}

module.exports = { scanWeb, scanShell, scanNative, pendingList, usedKeys, REMOVED_SOON_WEB, REMOVED_SOON_NATIVE, PENDING_NATIVE };
