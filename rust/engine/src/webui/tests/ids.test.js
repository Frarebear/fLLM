// Every element id the scripts reach for ($('x'), $$('x'), getElementById('x'),
// querySelector('#x'), and id-like strings in arrays handed to a lookup) must exist in
// shell.html or be created by a script (el.id = ..., an id="..." template, or the switch
// builders toggle()/sw() that stamp `<input id="${id}">`).
//
// Why: the Code page removal left 'btnExpandSidebarCode' in two lists in boot.js. The
// listener list threw on null at page load, so everything after it in boot.js (375 lines,
// 26 listeners, the start-up) never ran: the Studio loaded but Settings, Models, Create and
// Search did nothing on a click, and the chat still answered, so no test noticed.
// Run from the repository root:  node rust/engine/src/webui/tests/ids.test.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const dir = path.join(__dirname, '..');
const shell = fs.readFileSync(path.join(dir, 'shell.html'), 'utf8');
const scripts = fs.readdirSync(dir).filter((f) => f.endsWith('.js')).map((f) => [f, fs.readFileSync(path.join(dir, f), 'utf8')]);

let n = 0;
const test = (name, fn) => { fn(); n++; console.log(`ok - ${name}`); };

const inPage = new Set([...shell.matchAll(/ id="([^"]+)"/g)].map((m) => m[1]));
const created = new Set();
for (const [, text] of scripts) {
  for (const m of text.matchAll(/\.id = '([^']+)'/g)) created.add(m[1]);
  for (const m of text.matchAll(/setAttribute\('id', '([^']+)'\)/g)) created.add(m[1]);
  for (const m of text.matchAll(/ id="([A-Za-z][\w-]*)"/g)) created.add(m[1]);
  // the switch builders: (id) => `...<input ... id="${id}">...`
  for (const m of text.matchAll(/\b(?:toggle|sw) = \(id\) => `[^`]*id="\$\{id}"/g)) {
    const helper = m[0].startsWith('toggle') ? 'toggle' : 'sw';
    for (const call of text.matchAll(new RegExp(`\\b${helper}\\('([A-Za-z][\\w-]*)'\\)`, 'g'))) created.add(call[1]);
  }
}

const used = new Map(); // id -> first file that uses it
function use(id, file) {
  if (!/^[A-Za-z][\w-]*$/.test(id)) return;
  if (inPage.has(id) || created.has(id)) return;
  if (!used.has(id)) used.set(id, file);
}
for (const [file, text] of scripts) {
  for (const m of text.matchAll(/\$\$?\('([^']+)'\)/g)) use(m[1], file);
  for (const m of text.matchAll(/getElementById\('([^']+)'\)/g)) use(m[1], file);
  for (const m of text.matchAll(/querySelector\('#([A-Za-z][\w-]*)'\)/g)) use(m[1], file);
  // arrays whose forEach callback looks the entry up as a DOM id: [...].forEach((id) => $(id)...)
  for (const m of text.matchAll(/\[((?:'[A-Za-z][\w-]*'(?:\s*,\s*)?)+)\]\.forEach\(\(id\) => \{/g)) {
    if (!/\$\(id\)/.test(text.slice(m.index, m.index + 400))) continue;
    for (const q of m[1].matchAll(/'([A-Za-z][\w-]*)'/g)) use(q[1], file);
  }
  for (const m of text.matchAll(/\[((?:'[A-Za-z][\w-]*'(?:\s*,\s*)?)+)\]\.forEach\(\(id\) => \$\(id\)/g)) {
    for (const q of m[1].matchAll(/'([A-Za-z][\w-]*)'/g)) use(q[1], file);
  }
}

test('every id the scripts look up exists in the page or is created by a script', () => {
  const missing = [...used.entries()].map(([id, f]) => `${id} (in ${f})`);
  assert.deepStrictEqual(missing, [], `ids looked up but nowhere defined:\n${missing.join('\n')}`);
});

console.log(`${n} tests passed`);
