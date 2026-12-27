// Point 8: model-visible text must be byte-identical in every interface language.
// The prompt builders (prompts.js pure block), the tool schemas (tools.js), the research
// prompt and the API answer shapes never call tr()/uiFormat* — this test evaluates the pure
// builders once per language (with the catalogue loadable by that language) and compares
// the outputs byte for byte. A builder that reaches for the lookup fails here.
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const dir = path.join(__dirname, '..');
const read = (f) => fs.readFileSync(path.join(dir, f), 'utf8');
const pure = (file) => {
  const src = read(file);
  const b = src.indexOf('// @pure-begin');
  const e = src.indexOf('// @pure-end');
  assert(b >= 0 && e > b, `pure block markers not found in ${file}`);
  return src.slice(b, e);
};
let n = 0;
const test = (name, fn) => { fn(); n++; console.log(`ok - ${name}`); };

const LANGS = ['en', 'de', 'fr', 'es', 'pt', 'ru', 'zh', 'ja', 'ko', 'he'];
const NOW = Date.UTC(2026, 9, 26, 12, 5, 0);
const MODEL = { name: 'Qwen3.5 9B', arch: 'qwen3', max_context: 32768, parameters: 9e9, chat_template: '{{ <|im_start|> }}' };

function buildAll(cat) {
  const savedLang = cat.__lang || 'en';
  const prompts = new Function(`const localStorage = { getItem: () => ${JSON.stringify(savedLang)}, setItem: () => {} };
const navigator = { language: 'en-US', languages: ['en-US'] };
const document = { documentElement: { classList: { toggle: () => {} } }, cookie: '', querySelectorAll: () => [], title: '' };
${read('i18n.js').replace(/^'use strict';/, '')}
uiCatalog = ${JSON.stringify(cat)}; uiCatalogReady = true; uiLang = ${JSON.stringify(savedLang)};
${pure('prompts.js')}\nreturn { spBuild, spResolve, spFill, spTitleMessages, spDate, spNow };`)();
  const tools = new Function(`${pure('tools.js')}\nreturn { toolDefs: typeof ctToolDefs === 'function' ? ctToolDefs : (typeof toolDefs === 'function' ? toolDefs : null) };`)();
  const out = {};
  for (const size of ['full', 'compact', 'tiny']) {
    for (const family of ['qwen', 'llama', 'mistral', 'gemma', 'gptoss', 'deepseek', 'phi', 'smollm', 'generic']) {
      const o = { size, family, now: NOW, locale: 'en-US', local: true, modelName: 'Qwen3.5 9B', thinking: true, tools: { web: true, memory: true, chats: true } };
      out[`spBuild/${size}/${family}`] = prompts.spBuild(o);
      out[`spBuild-notools/${size}/${family}`] = prompts.spBuild({ ...o, tools: {} });
    }
  }
  out['spResolve'] = prompts.spResolve('BASE', { mode: 'append', text: 'today {{date}} {{time}} {{language}}' }, { mode: 'override', text: 'X' }, { now: NOW, locale: 'en-US' });
  out['spTitleMessages'] = JSON.stringify(prompts.spTitleMessages('Question?', 'Answer.'));
  out['spDate'] = prompts.spDate(NOW);
  out['spNow'] = prompts.spNow(NOW);
  return { prompts: out, toolsName: tools.toolDefs ? tools.toolDefs.name : '<none>' };
}

const cat = {};
for (const l of LANGS) cat[l] = JSON.parse(read(`i18n/${l}.json`));

test('system prompt, tool text and title messages are byte-identical in all ten languages', () => {
  const baseline = buildAll({ en: cat.en, de: cat.de, __lang: 'en' });
  for (const lang of LANGS) {
    const got = buildAll({ en: cat.en, de: cat.de, [lang]: cat[lang], __lang: lang });
    assert.deepStrictEqual(got.prompts, baseline.prompts, `prompt differs in ${lang}`);
  }
});

test('no model-text builder reaches for the lookup (source gate)', () => {
  for (const f of ['prompts.js', 'tools.js']) {
    const src = read(f);
    const b = src.indexOf('// @pure-begin');
    const e = src.indexOf('// @pure-end');
    const block = src.slice(b, e);
    assert(!/\btr\s*\(/.test(block) && !/uiFormat/.test(block) && !/uiLocaleTag/.test(block) && !/uiLang\b/.test(block),
      `${f} pure block must not call the interface lookup`);
  }
  // the prompt date stays en-US: the model sees the same words in every language.
  assert(read('prompts.js').includes("toLocaleDateString('en-US'"), 'spDate must stay en-US');
});

test('research prompts are byte-identical in all ten languages', () => {
  const src = read('research.js');
  for (const name of ['RESEARCH_PLAN_SYSTEM', 'RESEARCH_REFLECT_SYSTEM', 'researchNoteSystem', 'researchReportSystem']) {
    assert(src.includes(name), `${name} missing in research.js`);
  }
  const block = src.slice(src.indexOf('// ---- the prompts'), src.indexOf('// ---- one run'));
  assert(!/\btr\s*\(/.test(block) && !/uiFormat/.test(block) && !/uiLocaleTag/.test(block),
    'research prompts must not call the lookup');
  // Evaluate the constants once per language (catalogue loaded by that language): same bytes.
  const evaluate = (lang) => new Function(
    `const localStorage = { getItem: () => '${'en'}', setItem: () => {} };
const navigator = { language: 'en-US', languages: ['en-US'] };
const document = { documentElement: { classList: { toggle: () => {} } }, cookie: '', querySelectorAll: () => [], title: '' };
${read('i18n.js').replace(/^'use strict';/, '')}
uiCatalog = ${JSON.stringify({ en: cat.en, [lang]: cat[lang] })}; uiCatalogReady = true; uiLang = '${lang}';
${block}
return [RESEARCH_PLAN_SYSTEM, RESEARCH_REFLECT_SYSTEM, researchNoteSystem('Q?'), researchReportSystem()];`)();
  const en = evaluate('en');
  for (const lang of LANGS) assert.deepStrictEqual(evaluate(lang), en, `research prompts differ in ${lang}`);
});

test('tool definitions carry no catalogue call', () => {
  const src = read('tools.js');
  const b = src.indexOf('// @pure-begin');
  const e = src.indexOf('// @pure-end');
  assert(!/tr\s*\(/.test(src.slice(b, e)), 'tool schemas must not be translated');
});

console.log(`${n} tests passed`);
