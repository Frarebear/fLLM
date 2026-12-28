// The stylesheets are plain text to the build, so nothing else notices a comment that is never closed (it swallows the
// rules after it) or a rule that went away while a script still writes its class. Run: node styles.test.js
'use strict';
const fs = require('fs');
const path = require('path');
const assert = require('assert');

const dir = path.join(__dirname, '..');
const sheets = fs.readdirSync(dir).filter((f) => f.endsWith('.css'));
assert(sheets.length >= 4, `the stylesheets of the page: ${sheets}`);

const bare = {};
for (const name of sheets) {
  const text = fs.readFileSync(path.join(dir, name), 'utf8');
  for (const comment of text.match(/\/\*[\s\S]*?(\*\/|$)/g) || []) {
    assert(comment.endsWith('*/'), `${name}: a comment is never closed: ${comment.slice(0, 80)}`);
    assert(!comment.slice(2).includes('/*'), `${name}: a comment runs into the next one: ${comment.slice(0, 80)}`);
  }
  bare[name] = text.replace(/\/\*[\s\S]*?\*\//g, '');
  let depth = 0;
  for (const ch of bare[name]) {
    if (ch === '{') depth += 1;
    if (ch === '}') depth -= 1;
    assert(depth >= 0, `${name}: a closing brace too many`);
  }
  assert.strictEqual(depth, 0, `${name}: a block is never closed`);
}

// The lists of the Models page and the bar of a running download: without these rules the bar is invisible.
const all = Object.values(bare).join('\n');
const models = fs.readFileSync(path.join(dir, 'models.js'), 'utf8');
for (const name of ['catalog-row', 'catalog-name', 'result-list', 'dl-track', 'fit', 'fit-ok', 'fit-no', 'nowrap']) {
  assert(new RegExp(`(?<![\\w-])${name}(?![\\w-])`).test(models), `models.js no longer writes ${name}: take it out of this list`);
  assert(new RegExp(`\\.${name}(?![\\w-])[^{}]*\\{`).test(all), `no rule for .${name}, which models.js writes`);
}
assert(/\.dl-track\s*\{[^}]*height:/.test(all) && /\.dl-track i\s*\{[^}]*background:/.test(all), 'the download bar has a height and a colour');
console.log('styles.test.js: ok');
