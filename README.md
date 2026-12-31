# mcp-notes

Search and manage Markdown notes, a glossary, and a fact graph with the `notes` CLI or the `mcp-notes` MCP server. Both use the same files, git history, and search index.

Supports stateless MCP `2026-07-28` requests and legacy MCP clients from the same stdio server through the official Python SDK v2.

## Prerequisites

- **Python 3.12+**
- **Linux or macOS** (uses POSIX file locking via vector-core; not compatible with Windows)
- [Qdrant](https://qdrant.tech/) 1.16 or later (default: `localhost:6333`)
- An OpenAI-compatible embedding API (e.g., llama.cpp, Ollama, or any `/v1/embeddings` endpoint; default: `localhost:8080`)
- **git** (must be on PATH for versioning features)

## Installation

Requires [vector-core](https://github.com/michaelkrauty/vector-core).

```bash
pip install git+https://github.com/michaelkrauty/vector-core.git@v3.0.1
pip install git+https://github.com/michaelkrauty/mcp-notes.git
```

Or clone both repos and install locally:

```bash
git clone https://github.com/michaelkrauty/vector-core.git
git clone https://github.com/michaelkrauty/mcp-notes.git
pip install -e vector-core/
pip install -e mcp-notes/
```

## Quick Start

```bash
notes new "Planning" -t work --content "Review the release checklist"
notes "release checklist" -n 5 --json
notes ls -t work --sort modified
notes show NOTE_ID --links --history
notes ls -t work --files | while IFS= read -r file; do grep -nH TODO -- "$file"; done
notes edit NOTE_ID -F draft.md
notes status
```

Search is the default command. `notes meeting notes` and `notes search "meeting notes"` are equivalent. To search for a command name, use `notes -- status`. `--dir PATH` overrides `NOTES_DIR` for note files. It does not relocate the shared glossary or facts databases.

### Command line

| Command | Purpose |
|---------|---------|
| `notes [search] QUERY` | Search by meaning and keywords. Filter with `-t TAG` (repeatable), `-c CATEGORY`, and `--after` or `--before YYYY-MM-DD`, also without a query. `-n` limits the results. `--similar NOTE` finds related notes instead. |
| `notes ls`, `show NOTE...` | List notes or read them. `show` accepts `--links` and `--history`, which includes git commit SHAs. |
| `notes new TITLE`, `edit NOTE` | Supply Markdown via `--content TEXT`, `-F FILE`, or stdin. An empty note needs `--content ''`. Use `--clear-tags` or `--clear-category` to clear metadata. |
| `notes restore NOTE VERSION`, `rm NOTE...` | `restore` brings back the version with a commit SHA from `show NOTE --history`, also of a deleted note. `rm` deletes notes, which stay in the git history. |
| `notes tags`, `cat` | List tags and categories. `tags rename`, `tags merge`, and `cat mv` preview affected notes unless you pass `--apply`. |
| `notes gloss [QUERY]` | List or search glossary entries. `--exact` looks up a term or alias. `gloss set` updates or creates an entry and `gloss rm` removes one. |
| `notes facts [QUERY]` | List or search facts, filter with `--subject`, `--predicate`, and `--object`, or traverse them with `--entity`, `--neighbors`, and `--from A --to B`. Change them with `facts add`, `edit`, and `rm`. |
| `notes facts verify [ID]` | Check fact sources. After reviewing a changed source, mark it as current with `--revalidate` and the fact's ID, or `--source-id ID` for every fact that cites it. Edits and deletions of source notes outside the tools count once `notes index` has seen them. |
| `notes status`, `index [--force]` | Inspect health and embedding settings (without Qdrant, `status` still reports note health, and exits with `1`), or index changed notes, facts, and glossary entries. `--force` rebuilds the index. |

`NOTE` is a UUID or the path of the note's own file, not of a copy. `search` and `ls` print both, or only the paths with `--files`. A search with `--files -n 5` looks for five distinct files in this notes directory, skipping missing files and repeated passages. `ls` and `list` list whatever they follow, as in `notes facts ls`.

The CLI does not run the server's startup indexing task. Run `notes index` after editing files outside the CLI. For command examples and automation guidance, run `notes skill` or see [SKILL.md](skills/notes/SKILL.md). `notes skill --path` prints its installed location.

Global flags work before or after commands: `--json`, `-q` to suppress informational messages, `-v` or `-vv` for more logging, and `--no-color` for plain output. Exit codes: `0` success (including no matches), `1` runtime failure or incomplete work, `2` invalid usage, input, or configuration, `130` interrupted.

With `--json`, a command prints one JSON value on stdout, also if it fails:

```
{"results": [...], "truncated": false, "notes": [...]}    # lists and searches
{"error": {"code": "note_not_found", "message": "..."}}   # errors
```

`truncated` says that the limit cut off more results, and `notes` holds remarks, such as that the embedding service was unavailable. The MCP tools return the same objects, and mark errors with `isError`.

### MCP server

Run `notes mcp` or keep using the existing `mcp-notes` entry point.

```bash
# Register with Claude Code:
claude mcp add notes -- mcp-notes

# Or add to your MCP client config (e.g., claude_desktop_config.json):
# {
#   "mcpServers": {
#     "notes": {
#       "command": "mcp-notes",
#       "env": {
#         "VECTOR_QDRANT_URL": "http://localhost:6333",
#         "VECTOR_EMBEDDING_URL": "http://localhost:8080",
#         "VECTOR_EMBEDDING_MODEL": "your-model-name"
#       }
#     }
#   }
# }
```

## Features

- **Note Management**: CRUD operations on markdown notes with YAML frontmatter
- **Semantic Search**: Hybrid dense + sparse vector search via Qdrant
- **Git Versioning**: Automatic commits on changes, full history with `--follow`
- **Wiki Linking**: `[[uuid]]` syntax for inter-note references with backlink tracking
- **Tags & Categories**: Flexible organization with tag management tools
- **Glossary**: Shared term definitions with aliases and domains
- **Fact Graph**: Subject-predicate-object triples with source tracking

## Tools

The server provides 18 tools and no resources.

| Tool | Description |
|------|-------------|
| `search_notes` | Hybrid semantic and keyword search with filters, or similar notes with `similar_to`. Set `files=true` for distinct local paths. |
| `list_notes` | List notes with tag and category filters |
| `read_note` | Read a note by UUID, optionally with its links and git history |
| `create_note` | Create a note with an auto-generated UUID |
| `update_note` | Change the title, content, tags, or category, or restore a version with `restore_version` |
| `delete_note` | Delete a note (keeps git history) |
| `list_organization` | List tags or categories with their note counts |
| `organize_notes` | Rename or merge tags, or move a category. Previews the changes unless `dry_run` is false |
| `query_glossary` | Look up a term or alias, search by meaning, or list entries |
| `manage_glossary` | Add, update, or delete an entry |
| `query_facts` | Search, filter, or list facts, get an entity or its neighbors, or find paths between entities |
| `add_facts` | Add one or more facts, optionally with their sources. A source note must be a valid note |
| `edit_fact` | Change the context, confidence, or validity dates of a fact |
| `delete_fact` | Delete a fact |
| `verify_facts` | Find facts whose sources were modified or deleted, or check one fact |
| `revalidate_sources` | Mark sources as current after reviewing them |
| `get_status` | Note health (parse errors, broken links, orphans) and embedding configuration |
| `index_notes` | Index changed notes, facts, and glossary entries, or rebuild everything with `force` |

The [changelog](CHANGELOG.md) maps the tools and commands removed in 2.0.0 and 3.0.0 to their replacements.

## Data Model

### Note
```yaml
---
id: {uuid}
title: Note Title
created: 2024-01-01T00:00:00Z
modified: 2024-01-05T12:00:00Z
tags: [tag1, tag2]
links: [linked-uuid]
---
Markdown content with [[uuid]] links.
```

### Fact (SPO Triple)
```
subject: "Ada Lovelace" (type: person)
predicate: "works_at"
object: "Babbage Labs" (type: organization)
context: "as lead engineer"
confidence: 1.0
valid_from/to: date range
sources: [{type: note, id: uuid, location: "paragraph 3"}]
```

## Storage

| Data | Location |
|------|----------|
| Notes | `{NOTES_DIR}/notes/` (default `~/notes/notes/`) |
| UUID index | `{NOTES_DIR}/.index/` |
| Vectors | Qdrant collection `notes_{hash}` |
| Git repo | `{NOTES_DIR}/.git/` |
| Facts & glossary | `~/.local/share/vector-core/` (configurable via `VECTOR_SHARED_DATA_DIR`) |

`NOTES_DIR` (default `~/notes`) is the base directory. Actual note files live in the `notes/` subdirectory within it. The base directory also contains `.index/`, `.git/`, and `.locks/`.

A hand-written `.md` file below `notes/` needs `id` (a UUID), `title`, `created`, and `modified` in its frontmatter. `notes index` counts files that are no valid notes in `parse_errors`, and names up to 20 with the reason. They do not make the index unhealthy.

New notes use `{slug}-{uuid}.md` under category subdirectories. Edits replace only the fields that change and keep the file's other frontmatter, comments, line endings, and permissions as written; frontmatter that cannot be edited safely in place is rewritten with the same values. With Git enabled, the store saves external edits before destructive changes. Its commits leave unrelated staged files alone and honor Git hooks, clean filters, and attributes. History follows the UUID through moves and rewrites, including hand-named files with readable frontmatter. Reusing a path for another note does not combine their histories.

If Git fails after a note has been saved, the error identifies the saved note. Inspect that file before retrying a creation. Keep `.index/uuid_paths.json`: it also remembers which path owns an ID when copies disagree.

Each resolved notes directory contributes its own keyword statistics to the shared vocabulary. **Upgrading from 3.0:** stop older writers and run `notes --dir DIR index` once for each notes directory before resuming edits. The first successful registration retires the old combined statistics. Other directories contribute again as you index them. No `--force` is needed.

A symlink and its target now use the same default collection. If you used a symlink, the index command populates the collection for the resolved directory and leaves any old collection named for the link untouched. Moving a directory to a new path creates a different registration.

This separates statistics, not access to a shared collection. Older points there without an owner are only attributed to a directory when it has a corresponding note. Use separate collections if search results must be isolated.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `NOTES_DIR` | `~/notes` | Notes storage directory |
| `NOTES_GIT_ENABLED` | `true` | Enable git versioning |
| `NOTES_GIT_USER_NAME` | `Notes MCP` | Git commit author |
| `NOTES_GIT_USER_EMAIL` | `notes@localhost` | Git commit email |
| `NOTES_AUTO_INDEX` | `true` | Auto-index in the background on startup |
| `NOTES_SEARCH_LIMIT_DEFAULT` | `10` | Search results returned if no limit is given (1 to 100) |
| `NOTES_COLLECTION_PREFIX` | `notes` | Qdrant collection prefix |
| `NOTES_EXCERPT_LENGTH` | `200` | Characters of a note shown in lists and search results |
| `NOTES_MAX_NOTE_SIZE_KB` | `10240` | Largest note |
| `NOTES_MAX_TAG_LENGTH` | `50` | Longest tag |
| `NOTES_MAX_CHUNK_CHARS` | `80000` | Longest passage, including the title and tags repeated in it. A change indexes all notes again. |
| `NOTES_SECTION_OVERLAP_CHARS` | `500` | Overlap between the passages of a long section. A change indexes all notes again. |

Plus inherited vector-core settings (`VECTOR_QDRANT_URL`, `VECTOR_EMBEDDING_URL`, etc.).

### Embedding profiles

Servers can share named embedding profiles in `~/.config/vector-core/embedding.toml`. The `mcp-notes` entry in `[servers]` overrides `active` for this server:

```toml
active = "small"

[servers]
mcp-notes = "large"

[profiles.small]
url = "http://localhost:8080"
model = "small-embedder"

[profiles.large]
url = "http://localhost:8080"
model = "large-embedder"
cache_namespace = "large-v1"
auto_migrate = "never"  # migrate only with vector-core-embed
```

`VECTOR_EMBEDDING_*` environment variables take precedence over the profile. Restart the server after changing it.

`vector-core-embed` can migrate an index before the server switches. `get_status` and `notes status` give the `logical_collection_name` to pass:

```bash
vector-core-embed plan notes_0123456789ab --profile large
vector-core-embed migrate notes_0123456789ab --profile large
vector-core-embed profile use large --service mcp-notes  # then restart the server
```

If `plan` reports missing text, let the server migrate instead. To return to the previous model, use `vector-core-embed rollback`; reverting the configuration alone is refused.

### Changing embedding models

Update the vector-core embedding configuration and restart the client. The first search or write automatically builds a compatible physical collection (unless `auto_migrate` forbids it), including notes, chunks, glossary entries, facts, and other retained content in a shared collection. This also works with `NOTES_AUTO_INDEX=false`. There is no separate destructive reindex step.

Model, resolved dimension, deployment namespace, and input formatting are part of the embedding identity. Change the deployment namespace whenever an unchanged model alias points to different weights. Reads and writes use a fixed physical generation; an older client that has been superseded must restart before further operations. Stop legacy server versions before changing configuration because those versions do not participate in migration locking.

The original collection is retained. Failed builds remain inactive, and compatible interrupted builds can resume. New records preserve complete embedding input. Retained inputs larger than the configured model capacity use independently searchable fragments rather than truncation or averaged vectors. Legacy records require sufficient retained text or readable original source; missing source and historically truncated payloads can prevent complete reconstruction and must be surfaced. When local source changes are detected, complete note/chunk groups are refreshed without changing unrelated record types. Their vocabulary contribution is reconciled by the next normal full indexing pass. Missing files or unavailable source directories never imply deletion during migration: complete retained groups survive, while legacy metadata-only summaries without a reconstructable body fail explicitly.

Note-level semantic search ranks complete passage matches and returns distinct notes. Similar-note lookup compares all indexed source passages and uses the best passage-pair score, excluding the source note before retrieval. The short note summary is auxiliary; it does not limit body coverage. Chunk text retains exact body spans, including oversized paragraphs and header-only sections, and highlights use full retained searchable text. Limits include repeated metadata and model role formatting. Metadata that cannot fit as repeated context produces an explicit error rather than being silently shortened.

Explicit fact and glossary searches return distinct entities. Default note/chunk and mixed all-types searches return distinct original source records, grouping their fragments while preserving markerless legacy matches. A note can appear with several passages, but its summary only appears if none of its passages match. Winning fact and glossary fragments use lineage-validated canonical display fields and keep highlights from the matching snippet. Similar-note queries use bounded concurrency without limiting source coverage; a failed batch is canceled and joined before the error propagates.

For exact tokenizer-based input limits, install the optional extra with `uv sync --extra tokenizer` or `pip install 'mcp-notes[tokenizer]'`, then configure vector-core's tokenizer and token limit. Without a configured limit, complete inputs are sent, and an input that the server refuses is reported. Query and document formatting is handled by the embedding client; callers should provide ordinary, unprefixed text.

## Search Query Syntax

```
# Filter by tag
tag:project-x

# Exclude a tag
-tag:archived

# Filter by category, including its children
category:work/projects

# Date filters
after:2024-01-01
before:2024-06-30

# Title search
title:"meeting notes"

# Any value with spaces needs double quotes
tag:"project x"

# Combined
project tag:active category:work after:2024-01-01
```

## Tests

`uv run pytest` uses a temporary home and ignores normal service settings. Full integration tests need `MCP_NOTES_TEST_QDRANT_URL` pointing to a disposable Qdrant instance and `MCP_NOTES_TEST_EMBEDDING_URL`. Set `MCP_NOTES_TEST_EMBEDDING_MODEL` if the endpoint requires a model. The tests create and delete collections and probe the model to determine its vector size.

## Dependencies

Requires vector-core components:
- EmbeddingClient, GlobalVocabulary (search)
- QdrantStorage (storage)
- GlossaryStore, FactStore (knowledge graph)

External libraries:
- GitPython (versioning)
