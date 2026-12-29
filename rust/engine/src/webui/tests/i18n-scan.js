// The source scan: every visible string must go through the catalogue lookup (tr()/trPlural in the
// Studio, crate::i18n::tr in the native app), apart from the short reviewed allow list below and the
// (the removed coding-agent files are gone; every remaining file is scanned).
// Run from the repository root:  node rust/engine/src/webui/tests/i18n.test.js   (see also desktop/native/tests/i18n.rs)
'use strict';
const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..', '..', '..', '..', '..');
const webui = path.join(root, 'rust/engine/src/webui');
const nativeSrc = path.join(root, 'desktop/native/src');


// Reviewed allow list: literals that are not interface text. Each entry is a substring that may appear.
const ALLOW = [
  'fLLM', 'API', 'JSON', 'GGUF', 'KV', 'FPS', 'LoRA', 'MD', 'admin', 'backend', 'device', 'mode', 'CFG',
  'auto', 'none', 'left', 'right', 'off', 'on', 'true', 'false', 'null', 'undefined',
  // JSON field names read from a tool call's arguments (app.rs schedule tool): data, not labels
  'name', 'prompt', 'when', 'deliver',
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
    if (rel.startsWith('tests')) continue;
    const src = fs.readFileSync(path.join(webui, rel), 'utf8');
    // textContent / innerHTML / title / placeholder assignments and toast() calls with a
    // bare literal that is not a tr() call. Markup is stripped before counting words, so a
    // fragment like '<div class="app-card-title">' carries no words of its own; the visible
    // text beside it must be tr()'d where it is built.
    const bare = (text, how) => {
      if (/^\s*$/.test(text)) return;
      // example configuration text the user copies (a [section] of toml/ini): data, not labels
      if (/^\s*\[[A-Za-z]/.test(text)) return;
      if (ALLOW.some((a) => text.trim() === a)) return;
      // strip ${…} holes with a brace counter (holes may nest templates), then tags
      let stripped = '';
      for (let i = 0; i < text.length; i++) {
        if (text[i] === '$' && text[i + 1] === '{') {
          let depth = 1; i += 2;
          while (i < text.length && depth > 0) { if (text[i] === '{') depth++; else if (text[i] === '}') depth--; i++; }
          i--;
          stripped += ' ';
          continue;
        }
        stripped += text[i];
      }
      // a fragment that ends inside a tag ('<button … title="') carries no text of its own
      const words = stripped.replace(/<[^>]*>?/g, ' ').replace(/\{[^}]*\}/g, '').replace(/[^A-Za-z ]/g, ' ').split(/\s+/).filter((w) => w.length > 2);
      if (words.length < 2) return;
      findings.push(`${rel}: bare ${how} "${text.slice(0, 60)}"`);
    };
    for (const m of src.matchAll(/\.(?:textContent|innerHTML|title|placeholder)\s*=\s*(['"`])((?:(?!\1)[^\\]|\\.)*?)\1/g)) {
      bare(m[2], m[0].slice(0, 10));
    }
    for (const m of src.matchAll(/\btoast\(\s*(['"])((?:(?!\1)[^\\]|\\.)*?)\1/g)) {
      bare(m[2], 'toast()');
    }
    for (const m of src.matchAll(/\.setAttribute\(\s*(['"])(?:title|placeholder|aria-label)\1\s*,\s*(['"])((?:(?!\2)[^\\]|\\.)*?)\2/g)) {
      bare(m[3], 'setAttribute');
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
    // every native file is in scope now; i18n.rs holds the catalogues themselves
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

const CODEISH = new Set(['${NAME}', '.gguf', '.jsonl', '.safetensors', '/metrics', '.fllm/memory.md', '0 selected', '0/8 busy', 'A', 'CPU', 'Down', 'Enter', 'F32']);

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
    if (rel === 'i18n.js' || rel.startsWith('tests')) continue;
    const src = fs.readFileSync(file, 'utf8');
    for (const m of src.matchAll(/\btr(?:Plural)?\s*\(\s*"((?:[^"\\]|\\.)*)"/g)) used.add(JSON.parse(`"${m[1]}"`));
    for (const m of src.matchAll(/\btr(?:Plural)?\s*\(\s*'([^']*)'/g)) used.add(m[1]);
    // A display site may tr() a whole value a pure builder returned (tr(h.badge), tr(m.title),
    // tr(s) over a starter): the builder's literal arms are catalogue keys even though the
    // tr() call spells no string. Catalogue-gated, in-scope files only, same as the native side.
    // Tokenized by hand: a regex over the raw file desyncs on apostrophes in comments.
    {
      const enKeysJs = new Set(Object.keys(JSON.parse(fs.readFileSync(path.join(webui, 'i18n/en.json'), 'utf8'))));
      let i = 0;
      while (i < src.length) {
        const c = src[i];
        if (c === '/' && src[i + 1] === '/') { while (i < src.length && src[i] !== '\n') i++; continue; }
        if (c === '/' && src[i + 1] === '*') { const e = src.indexOf('*/', i + 2); i = e < 0 ? src.length : e + 2; continue; }
        if (c === '`') {
          // A template whose static text (holes as {0},{1},...) is a catalogue key: collect
          // it catalogue-gated, exactly like a plain string literal.
          let j = i + 1; let tmpl = ''; let hole = 0;
          while (j < src.length) {
          if (src[j] === String.fromCharCode(92)) j += 2;
          if (src[j] === String.fromCharCode(92)) j += 2;
            if (src[j] === '`') { j++; break; }
            if (src[j] === '$' && src[j + 1] === '{') {
              tmpl += `{${hole++}}`;
              let depth = 1; j += 2;
              while (j < src.length && depth > 0) {
                if (src[j] === '{') depth++;
                else if (src[j] === '}') depth--;
                j++;
              }
              continue;
            }
            tmpl += src[j]; j++;
          }
          if (enKeysJs.has(tmpl)) used.add(tmpl);
          i = j;
          continue;
        }
        if (c === '"' || c === "'") {
          const q = c; let j = i + 1; let raw = '';
          let closed = false;
          while (j < src.length) {
            if (src[j] === String.fromCharCode(92)) { raw += src[j] + (src[j + 1] || ''); j += 2; continue; }
            if (src[j] === q) { closed = true; break; }
            if (src[j] === '\n') break;
            raw += src[j]; j++;
          }
          if (closed) {
            let key = raw;
            try { key = JSON.parse('"' + raw.replace(/"/g, '\\"') + '"'); } catch { /* raw */ }
            if (enKeysJs.has(key)) used.add(key);
          }
          i = closed ? j + 1 : i + 1;
          continue;
        }
        i++;
      }
    }
  }
  // Helpers that tr() a label/title argument (card, small_button, segmented, danger_card,
  // setting, line, item, pages, ...): a literal handed to one is a used key even though no
  // tr("...") call site spells it. The helper set is read from the code: a fn whose body
  // passes one of its parameters to i18n::tr. Literal collection walks each call's
  // parentheses and keeps the first quoted string; only catalogue keys (or title-case /
  // spaced interface-looking text) are kept, so data literals stay out.
  const trHelpers = new Set();
  const nativeFiles = [];
  for (const file of listDir(nativeSrc, '.rs')) {
    const base = path.basename(file);
    const relRs = path.relative(nativeSrc, file).split(path.sep).join('/');
    if (base === 'i18n.rs') continue;
    nativeFiles.push(file);
  }
  const fnHead = /fn\s+(\w+)\s*(?:<[^>]*>)?\s*\(([^)]*)\)/g;
  for (const file of nativeFiles) {
    const src = fs.readFileSync(file, 'utf8');
    for (const m of src.matchAll(fnHead)) {
      const params = m[2].split(',').map((x) => x.trim().split(/[:\s]/)[0]).filter((x) => /^[A-Za-z_]\w*$/.test(x));
      if (!params.length) continue;
      const after = src.slice(m.index + m[0].length);
      const brace = after.indexOf('{');
      if (brace < 0 || brace > 500) continue;
      let body = after.slice(brace, brace + 8000);
      const cut = body.indexOf('\n}');
      if (cut >= 0) body = body.slice(0, cut);
      for (const p of params) {
        if (body.includes('i18n::tr(' + p + ',') || body.includes('i18n::tr(' + p + ')') ||
            body.includes('i18n::tr(&' + p + ',') || body.includes('i18n::tr(&' + p + ')') ||
            body.includes('i18n::tr(' + p + '.') || body.includes('i18n::tr(&' + p + '.')) {
          trHelpers.add(m[1]);
        }
      }
      // helpers that tr() a fixed parameter shape used throughout the app (label/title/s)
      if (body.includes('i18n::tr(label') || body.includes('i18n::tr(&label') ||
          body.includes('i18n::tr(title') || body.includes('i18n::tr(&title') ||
          body.includes('i18n::tr(s,') || body.includes('i18n::tr(&s,')) {
        trHelpers.add(m[1]);
      }
    }
  }
  const enKeysForHelpers = new Set(Object.keys(JSON.parse(fs.readFileSync(path.join(webui, 'i18n/en.json'), 'utf8'))));
  const isIdentChar = (ch) => /[A-Za-z0-9_]/.test(ch || ' ');
  const helperLiterals = (src, h) => {
    const out = [];
    let from = 0;
    while (true) {
      const i = src.indexOf(h + '(', from);
      if (i < 0) break;
      from = i + h.length + 1;
      if (isIdentChar(src[i - 1])) continue;
      let depth = 1;
      let j = i + h.length + 1;
      while (j < src.length && depth > 0) {
        const ch = src[j];
        if (ch === '"') {
          let k = j + 1;
          let lit = '';
          while (k < src.length && src[k] !== '"') {
            if (src[k] === '\\') { lit += src[k] + (src[k + 1] || ''); k += 2; } else { lit += src[k]; k++; }
          }
          if (lit) {
            let key = lit;
            try { key = JSON.parse('"' + lit + '"'); } catch { /* raw */ }
            out.push(key);
          }
          j = k + 1;
          continue;
        }
        if (ch === '(') depth++;
        else if (ch === ')') depth--;
        j++;
      }
    }
    return out;
  };
  for (const file of nativeFiles) {
    const src = fs.readFileSync(file, 'utf8');
    const parseRust = (raw) => {
      const key = raw.replace(/\\u\{([0-9a-fA-F]{1,6})\}/g, (_, h) => String.fromCodePoint(parseInt(h, 16)));
      try { return JSON.parse('"' + key + '"'); } catch { return key; }
    };
    for (const m of src.matchAll(/\btr(?:_plural)?\s*\("((?:[^"\\]|\\.)*)"/g)) used.add(parseRust(m[1]));
    for (const m of src.matchAll(/\btext_in\([^,]+,\s*"((?:[^"\\]|\\.)*)"/g)) used.add(parseRust(m[1]));
    for (const h of trHelpers) {
      for (const lit of helperLiterals(src, h)) {
        if (enKeysForHelpers.has(lit)) used.add(lit);
      }
    }
    // Any other bare catalogue literal in an in-scope file (ternary arms fed to tr(), label_key
    // fields, const titles handed to card()): the same "used by code" rule, catalogue-gated so
    // data strings that merely resemble a key cannot invent one. Tokenized by hand: a regex over
    // the raw file desyncs on a quote in a comment or a char literal and swallows the literals
    // after it. Comments, char literals and lifetimes are skipped; string escapes are read.
    {
      let i = 0;
      while (i < src.length) {
        const c = src[i];
        if (c === '/' && src[i + 1] === '/') { while (i < src.length && src[i] !== '\n') i++; continue; }
        if (c === '/' && src[i + 1] === '*') { const e = src.indexOf('*/', i + 2); i = e < 0 ? src.length : e + 2; continue; }
        if (c === "'") {
          let j = i + 1;
          if (src[j] === String.fromCharCode(92)) j += 2;
          else if (j < src.length && src[j] !== '\n') j += 1;
          if (src[j] === "'") { i = j + 1; continue; }
          i++;
          continue;
        }
        if (c === '"') {
          let j = i + 1;
          let raw = '';
          let closed = false;
          while (j < src.length) {
            if (src[j] === String.fromCharCode(92)) { raw += src[j] + (src[j + 1] || ''); j += 2; continue; }
            if (src[j] === '"') { closed = true; break; }
            raw += src[j];
            j++;
          }
          if (closed) {
            let key = raw.replace(/\\u\{([0-9a-fA-F]{1,6})\}/g, (_, h) => String.fromCodePoint(parseInt(h, 16)));
            try { key = JSON.parse('"' + key + '"'); } catch { key = raw; }
            if (enKeysForHelpers.has(key)) used.add(key);
          }
          i = closed ? j + 1 : j;
          continue;
        }
        i++;
      }
    }
  }
  // infrastructure keys the picker and the tests use directly
  used.add('catalogue.help');
  return used;
}

module.exports = { scanWeb, scanShell, scanNative, usedKeys };
