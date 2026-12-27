// Parser test over shell.html (point 1): no annotated element may contain element children, and the
// set of ids must equal main's. applyUiLanguage() writes textContent, which erases children; annotating
// a container therefore destroys the page. This test fails on the old pass and passes on the leaf-only pass.
// Run from the repository root:  node rust/engine/src/webui/tests/i18n.test.js  (see also i18n-scan.js)
'use strict';
const fs = require('fs');
const path = require('path');
const { execSync } = require('child_process');

const root = path.resolve(__dirname, '..', '..', '..', '..', '..');
const shellPath = path.join(root, 'rust/engine/src/webui/shell.html');

function mainShell() {
  try {
    return execSync('git show origin/main:rust/engine/src/webui/shell.html', { cwd: root, encoding: 'utf8', maxBuffer: 20 * 1024 * 1024 });
  } catch (_) {
    return null;
  }
}

/** All elements with their start offset, tag, attrs and inner span, using a tag stack (no DOM lib). */
function parseElements(html) {
  const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr']);
  const elements = [];
  const stack = [];
  const re = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/?([A-Za-z][\w-]*)([^>]*)>/gi;
  let m;
  while ((m = re.exec(html)) !== null) {
    const full = m[0];
    if (full.startsWith('<!--') || full.toLowerCase().startsWith('<!doctype')) continue;
    const tag = m[1].toLowerCase();
    const attrs = m[2] || '';
    const closing = full.startsWith('</');
    const selfClosing = /\/>\s*$/.test(full) || VOID.has(tag);
    if (closing) {
      for (let i = stack.length - 1; i >= 0; i--) {
        if (stack[i].tag === tag) {
          const open = stack[i];
          elements.push({ tag, attrs: open.attrs, inner: html.slice(open.innerStart, m.index), start: open.start });
          stack.length = i;
          break;
        }
      }
    } else if (!selfClosing) {
      stack.push({ tag, attrs, innerStart: m.index + full.length, start: m.index });
    } else {
      elements.push({ tag, attrs, inner: '', start: m.index });
    }
  }
  return elements;
}

function idsOf(html) {
  const ids = new Set();
  for (const m of html.matchAll(/\bid="([^"]+)"/g)) ids.add(m[1]);
  return ids;
}

function annotatedWithChildren(html) {
  const bad = [];
  for (const el of parseElements(html)) {
    // data-i18n (text) erases children via textContent; the title/placeholder/aria twins only set
    // attributes and are safe on elements with children (icon buttons).
    if (!/\bdata-i18n=/.test(el.attrs)) continue;
    // element children = any tag inside the inner span (links/code/icons are elements too)
    if (/<[A-Za-z][\w-]*(?:\s[^>]*)?>/.test(el.inner)) {
      bad.push({ tag: el.tag, attrs: el.attrs.slice(0, 120), childTags: (el.inner.match(/<[A-Za-z]/g) || []).length });
    }
  }
  return bad;
}

module.exports = { parseElements, idsOf, annotatedWithChildren, mainShell, shellPath };
