'use strict';
// Point 2 test: a translated label must never reach the server or a condition.
// The schedule presets in shell.html are labels over value="<english rule>": choosing
// the German label leaves the English rule in the field that goes to the server.
// The widget reads option.textContent for its menu row but the select keeps .value,
// so the language of the label never enters the value either.
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const here = path.join(__dirname, '..');
const shell = fs.readFileSync(path.join(here, 'shell.html'), 'utf8');
const de = JSON.parse(fs.readFileSync(path.join(here, 'i18n/de.json'), 'utf8'));

// every schedule preset carries its English rule as value= and the label as data-i18n
for (const rule of ['every 30 minutes', 'hourly', 'daily at 08:30', 'weekdays at 09:00', 'weekly on mon at 09:00']) {
  const needle = `<option value="${rule}" data-i18n="${rule}">${rule}</option>`;
  assert(shell.includes(needle), `preset without value=: ${rule}`);
  assert(de[rule] && de[rule] !== rule, `label not translated in de: ${rule}`);
}
// no option anywhere may take data-i18n without a value (its text would become the value)
const bare = [...shell.matchAll(/<option(?![^>]*\bvalue=)[^>]*data-i18n="([^"]*)"/g)].map((m) => m[1]);
assert.deepStrictEqual(bare, [], `options whose label is their value: ${bare.join('; ')}`);
// and the change handler reads .value, never the (translated) label
const skills = fs.readFileSync(path.join(here, 'skills.js'), 'utf8');
assert(skills.includes("$('scWhenInput').value = e.target.value"), 'preset handler must copy .value into the field');
assert(!/scWhenPresets[\s\S]{0,200}textContent/.test(skills.slice(skills.indexOf('scWhenPresets'))), 'preset label must not feed the field');
console.log('ok - choosing a schedule example writes the English rule into the field (de label, en value)');
console.log('1 tests passed');
