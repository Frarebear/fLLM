# Data recipes: build a training dataset inside fLLM

A data recipe is a small JSON file (versioned) that builds a training dataset in blocks: read
rows from a source, transform or generate them, check them, then write them out in a training
format. The same recipe runs from the Studio page, the native app and the command line, and
with the same seed it writes byte-identical output. A run never holds the whole dataset in
memory: rows stream one at a time, blocks that must see every row spool to disk, and 10 million
rows stay a streaming problem, not a memory problem.

## The recipe file

```json
{
  "version": 1,
  "name": "questions-from-document",
  "seed": 3407,
  "blocks": [
    {"id": "doc", "kind": "file", "path": "notes.md", "format": "document", "chunk_chars": 3000},
    {"id": "qa", "kind": "generate", "from": "doc", "provider": null,
     "prompt": "Write one question and a short answer about this text.\n\n{text}", "into": "assistant"},
    {"id": "keep", "kind": "filter", "from": "qa", "rules": [
      {"type": "length", "field": "assistant", "min_chars": 20},
      {"type": "duplicate", "field": "assistant"},
      {"type": "duplicate", "field": "assistant", "near": 0.9}
    ]},
    {"id": "out", "kind": "output", "from": "keep", "format": "messages"}
  ]
}
```

Run it:

```
fllm-rs recipe check my-recipe.json
fllm-rs recipe test my-recipe.json
fllm-rs recipe run my-recipe.json --out train.jsonl
```

`check` prints every problem with the block that causes it, and lists every file, web address
and provider the recipe will use, so a recipe from a stranger can be read before anything runs.
`test` runs a few rows and shows sample rows per block. `run` is the full run; a cancelled run
writes nothing under the output name.

In the Studio (Create > Data Recipes) and in the native app (Create > Data Recipes) the same
blocks show as a readable chain with a few sample rows per block, a test run, a full run with
progress, cancel and resume, and four ready-made recipes: questions from a document, cleaning
a dataset, preference pairs, and field extraction.

## Blocks

Each block has an `id`, a `kind`, and (except sources) a `from` naming the previous block.

| kind | reads | writes |
|---|---|---|
| `file` | `path`, `format` (`jsonl`, `csv`, `tsv`, `parquet`, `document`, `auto`) | rows as read; documents are cut into pieces of `chunk_chars` (default 4000) in `field` (default `text`) |
| `hub` | `dataset` (`owner/name`), optional `file`, `revision`, `limit` | rows of the dataset files; each row gains `_source` |
| `web` | `url` or `urls` | page text cut into pieces (the server's fetch rules apply: public addresses only) |
| `inline` | `rows` | the rows as written |
| `generate` | `from`, `prompt` (template), `into` (default `assistant`), `mode` (`text` or `structured` with a JSON `schema`), `provider`/`model`, `concurrency`, `fanout` | one row per answer with the answer in `into`; structured answers flatten their fields into the row |
| `score` | like `generate`, the answer must be a number | the row with `into` (default `score`) set to the number |
| `template` | `fields` (name to template or literal), optional `drop` | the row with those fields set |
| `filter` / `check` | `rules` | kept rows; rejected rows go to the problems file with their reason |
| `sample` | `limit` or `fraction`, seeded | a deterministic subset |
| `shuffle` | seeded | all rows in seeded order |
| `split` | `eval_fraction` or `eval` count, seeded | shuffled rows marked for train or eval |
| `output` | `format` | the final file (and an eval file when a split block exists) |

Templates substitute `{field}` references from the row; `{{` and `}}` are literal braces. A
missing field rejects that row with the reason.

Generation asks many rows at once through the normal chat pipeline at low priority (priority
1000, so user requests go first under the priority scheduling policy). Each row gets its own
seed derived from the recipe seed. A generate block without an explicit `temperature` decodes
greedily, so the same recipe with the same seed writes byte-identical rows on every host;
with an explicit `temperature` the block samples and sends the per-row seed, and byte-identity
then depends on the answering server or provider honouring `seed`. A failed row is kept in the problems file with its reason; it is never dropped
silently. With `provider` naming a configured provider (or, in the CLI, a base URL), that
provider answers instead of the local model.

On a successful run the problems file is published beside the output as `NAME.problems.jsonl`
(only when there are problems; the command line prints that path), so the rejected rows can be
inspected next to the dataset. A run that wrote no rows fails with an error naming the kept
problems file. Generation keeps a bounded number of finished rows waiting behind a slow row
(64 times the block concurrency) and reports progress about twice a second: `done` counts every finished row once. The command line
changes one line per block on a terminal; into a file or pipe it writes a line at the start of a
block, every two seconds, and the final numbers.

## Rules and expressions

Rules are data, never code. Supported rule types: `schema` (a JSON schema the row must match),
`regex` (`pattern` on `field`), `length` (`min_chars`, `max_chars`, `min_words`, `max_words`),
`language` (`lang` guessed from script and stop words), `duplicate` (exact, or `near` as a
word-shingle similarity threshold between 0 and 1 on already-seen rows), `score` (`min` on a
numeric field), and `expr` (below). A filter block rejects failing rows into the problems file;
a check block does the same and is meant for validation steps in the chain.

Expressions have a fixed grammar: fields, `.` paths, literals (numbers, strings, `true`,
`false`, `null`), comparisons `== != < > <= >=`, `and` / `or` / `not`, parentheses, and the
functions `len`, `lower`, `upper`, `trim`, `contains`, `starts_with`, `ends_with`, `has`,
`is_number`, `is_string`, `is_array`, `is_object`, `abs`, `min`, `max`, `score`. Anything else
is an error naming the expression. A recipe cannot run code.

## Output formats

`messages` (the training default: `{"messages": [{"role": ..., "content": ...}]}` rows),
`chatml` (same rows), `alpaca` (`instruction`/`input`/`output`/`system`), `sharegpt`
(`conversations`), `preference` (`prompt` messages plus `chosen` and `rejected` strings),
`text` (one `text` field), and `eval` (messages plus expected-answer fields). A split block
writes a second file next to the output with `-eval` before `.jsonl`.

The `messages` rows are what `fllm-rs train` reads for chat fine-tuning, and preference rows
are the pair shape it reads for preference methods. The training package reads its dataset
files through its own loader; the format contract here is one JSON object per line with those
fields, which is also what the older `POST /api/studio/tune/recipe` converter already wrote.

## Server routes

- `POST /api/studio/recipes/check` — validate, list external touches.
- `POST /api/studio/recipes/test` — a run with a few rows; samples per block.
- `POST /api/studio/recipes/run` — full run as a job; progress, cancel, resume.
- `GET /api/studio/recipes/jobs`, `GET .../jobs/{id}`, `POST .../cancel`, `POST .../resume`,
  `DELETE .../jobs/{id}`.
- `GET /api/studio/recipes/presets` — the ready-made recipes.
- Dataset view: `GET /api/studio/recipes/datasets/{name}/rows?page&per_page&q`,
  `GET .../stats?max_tokens=`, `PUT`/`DELETE .../rows/{line}`,
  `POST .../upload` with `{"dataset": "owner/name"}`.

Jobs are stored next to the datasets (`recipe-jobs/`). A run writes `out.jsonl.tmp` in its job
directory and renames it to the dataset name only when the run finishes, so a cancelled run
leaves no file under the final name. Generation answers are cached per row in the job
directory; resuming a cancelled or interrupted run (including after a server restart) reuses
them, so no row is generated twice. Uploading to the Hub happens only from the upload route,
only with the saved Hub token, and never as part of a run.

The dataset view pages and searches rows without loading the dataset, shows token statistics
with the loaded model's tokenizer (tokens per row on average, total, and the share of rows over
a chosen length; without a model it reports characters), and edits or deletes single rows
through a temporary file.

The older converter keeps working exactly as before: `POST /api/studio/tune/recipe` still
formats pasted TAB lines, `Q:`/`A:` blocks and one document, and `GET`/`DELETE
/api/studio/tune/datasets/{name}` still list, download and delete the same `datasets/` folder.

## Limits

Parquet reading goes through the shared engine reader (`fllm_engine::parquet_rows`): snappy,
zstd, gzip, brotli and lz4 codecs, data page v1 and v2, dictionary encoding, and nested
columns. A dataset file that the training engine reads, this reader reads.

Generation defaults to greedy decoding when a block sets no `temperature`, so a seeded recipe
writes byte-identical rows on one host. With an explicit `temperature` (sampled decoding), the
rows carry a per-row `seed` and `cache_salt` sent by this module. Measured on this server
build (tiny model, temperature 0.8): against one long-lived server, sampled rows at
concurrency 1, 4 and 16 differ (suffix-speculation draft state from earlier answers leaks
into later seeded requests under the same salt). Against a fresh server per concurrency,
the same recipe at concurrency 1, 4 and 16 is byte-identical (one md5 for all three).
What is guaranteed here: every row carries the same seed and salt at every concurrency and
after a resume; sampled identity across runs on one long-lived server depends on the
server-side seed handling (package `seed-exact`); greedy runs are byte-identical. Answer-only preference and
feedback rows: with an explicit prompt, `chosen`/`rejected`/`completion` hold only the answer
turns, and a shared prompt prefix inside them is cut off.

Filters accept `where` (one expression) as well as `rules`; file blocks accept `format: "text"`
for plain text documents. On the command line, `recipe run` refuses to overwrite an existing
output file unless `--overwrite` is given, errors on unknown options, and returns a non-zero
code when a run writes zero rows. Its work folder sits beside the output file and is removed
after success; `--resume` continues a cancelled run from its cache.

Path rule (server): file blocks arriving over HTTP may read only the datasets folder and the
uploads area. Paths are canonicalized, so `..` escapes and symlinks out of the folder are
refused, and the checked path is the one opened. Reading elsewhere needs the start option
`FLLM_RECIPES_FILES_ANYWHERE=1` on the server (the value 0 keeps it denied); the CLI is not
bound by this rule.

Near-duplicate detection: 128 MinHash permutations (16-bit values, 256 bytes per row) find
candidates by banding, and every candidate is then verified exactly on its text, so a row is
removed only at exact similarity at or above the rule threshold. Pairs whose banding misses
(the probability is in the engine comments) are the only ones that slip through. The CLI reads text documents itself;
PDF and DOCX extraction runs through a server. Web sources follow the server's fetch rules
(public addresses, pinned connections, redirects rechecked); with `FLLM_NO_WEB_TOOLS` set the
server refuses web blocks.
