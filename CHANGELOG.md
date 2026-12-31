# Changelog

## [3.3.1] - 2026-12-30

This release uses vector-core 3.0.1. Existing indexes need no rebuild.

### Changed

- Commands need about 30% less CPU time, such as `notes search` 0.61 instead of 0.86 seconds on a busy machine, as Python does not look for garbage all the time in a process that ends soon.

## [3.3.0] - 2026-12-30

This release uses vector-core 3.0.0. Existing indexes need no rebuild.

### Changed

- Commands start faster, as they no longer load the Python SDK of Qdrant, nor what only the maintenance of facts needs. `notes search` takes 0.6 seconds of CPU time instead of 1.8.

### Added

- `document_priority` in an embedding profile, or `VECTOR_EMBEDDING_DOCUMENT_PRIORITY`, sends a priority with the embedding requests for notes, so that a server that supports it can answer searches first.

## [3.2.1] - 2026-12-26

This release uses vector-core 2.0.3. Existing indexes need no rebuild.

### Fixed

- Deletion reserves the note's UUID before removing the file so a retry cannot silently select another copy. If deletion stops before it updates cited facts, indexing the same notes directory finishes the update.
- A failed keyword vocabulary update now leaves the note pending. The next index retries it instead of treating incomplete keyword vectors as current.

### Changed

- Status checks for broken and orphaned links in one pass. The skill shows how to get paths without excerpts.

## [3.2.0] - 2026-12-26

This release uses vector-core 2.0.2. Existing indexes keep working and nothing needs to be embedded again.

### Changed

- Filtering by a category includes its child categories, in `search -c`, `category:` and `search_notes`.
- Search shows the best matching passage of a note in place of its summary, so a note no longer takes two places for the same text.
- `notes index` and `index_notes` report the files under `notes/` that are not valid notes: `parse_errors` counts them, and up to 20 are named with the reason.
- `notes status` works without Qdrant. It reports the state of the notes and the address that failed, and exits with 1.
- `facts add` rejects a source note that does not exist in the current notes directory or is not a valid note. It indexes a source note whose current text is not indexed yet, so that later edits and deletions of it are noticed.
- Note commits run the hooks that Git would run, including those from `core.hooksPath`, linked worktrees and `prepare-commit-msg`. A failing `post-commit` hook is logged, because the commit already exists.
- A note with unsaved outside edits is not changed, deleted or restored if a hook keeps exactly that text out of the commit that should save it, by unstaging or reformatting it. If the hook reformatted the file itself, trying again works. A save that a hook unstages is reported as not committed.
- A note is not created in or moved to a category where Git still has a file with the directory's name. The deletion of that file has to be committed first, instead of becoming part of the note's commit.

### Fixed

- Filter values may be quoted: `title:"release plan"`, `tag:"to do"`.
- Changing a title or tags rewrites only those frontmatter fields. Other values, comments, CRLF line endings and file permissions stay as they were. Titles and tags such as `1.10` or `No` are read as written. YAML merges (`<<`) whose values are overridden can be read, and a value that refers to an edited one by alias keeps its meaning.
- `post-commit` hooks run after HEAD has moved, so they see the new commit.
- Note commits apply Git clean filters, and history and restore reverse them.
- A note commit waits for a briefly locked Git index and retries when another commit lands first.
- Edits and deletions made outside the tool mark the facts that cite the note, as edits through the tool do. Facts added or verified after the edit stay current.

## [3.1.0] - 2026-12-26

This release uses vector-core 2.0.1. Stop older writers and run `notes --dir DIR index` once for each notes directory. There is no need to force a rebuild. Embedding fingerprints are unchanged.

### Changed

- Each notes directory contributes its own keyword statistics. The first successful registration retires the old combined counts, which cannot be divided by directory. Index the other directories to include them again. Shared collections still share search results.
- A symlink and its target use the same default collection. Indexing populates the collection for the resolved directory without deleting the old one.
- `notes search --files` limits distinct local files, skipping repeated hits and checking each file's UUID. `search_notes(files=true)` returns the same paths.

### Fixed

- Metadata edits preserve body whitespace, custom frontmatter values and hand-named files. Conflicting IDs, destination collisions and oversized writes fail without replacing the existing note. Rebuilding the UUID index can find notes without a UUID in their filename.
- Note commits preserve unrelated staged changes and reject conflicting staging of the same note. Git history follows a UUID through moves and rewrites, including hand-named files with readable frontmatter. External edits are saved before destructive operations, and restoring an invalid version cannot overwrite a good note.
- If a Git commit fails after a save, the error identifies the saved note. Bulk tag and category edits report partial progress. A failed deletion restores the file unless a new one has taken its place and attempts to repair search.
- Inline and explicit date bounds intersect. Filter-like text inside a URL or an identifier stays searchable. Hybrid search honors the configured rank weights and highlights the strongest passage.

## [3.0.0] - 2026-12-23

Requires vector-core 2.0.0 and Qdrant 1.16 or later. Existing indexes keep working. Keyword search now also matches names such as `MAX_RETRIES` as a whole, but in older notes only once `notes index --force` has embedded them again.

### Changed

- **Breaking:** The MCP server provides 18 tools instead of 13.

  | Removed | Use instead |
  |---------|-------------|
  | `manage_facts(action="add")`, `"add_batch"` | `add_facts(facts=[...])` |
  | `manage_facts(action="update")` | `edit_fact` |
  | `manage_facts(action="delete")` | `delete_fact` |
  | `manage_facts(action="verify")` | `verify_facts` |
  | `manage_facts(action="revalidate")` | `revalidate_sources` |
  | `organize_notes(action="list_tags")`, `"list_categories"` | `list_organization(kind="tags")`, `"categories"` |
  | `organize_notes(action="rename_tag")`, `"merge_tags"` | `organize_notes(kind="tag", sources=[...], target=...)` |
  | `organize_notes(action="move_category")` | `organize_notes(kind="category", sources=[...], target=...)` |

- **Breaking:** `organize_notes` only previews its changes unless `dry_run` is false.
- **Breaking:** Lists and searches return `{"results": [...], "truncated": ..., "notes": [...]}`, both from the tools and with `--json`. `truncated` tells whether there are more results than the limit. `notes` holds remarks, such as that only keywords were compared because the embedding service was unavailable.
- **Breaking:** Search results have the fields of the note next to `score` instead of in `note`. Glossary and fact searches return whole entries and facts instead of an excerpt. `query_facts` lists whole facts, with `sources` instead of `source_count`, returns those of an `entity` as one list, and gives the ID of a neighbor's fact as `id` instead of `fact_id`. Listing categories no longer returns `total_notes`.
- **Breaking:** A failed tool call returns `{"error": {"code": ..., "message": ...}}` and is marked with `isError`. With `--json`, the CLI prints the same object on stdout.
- **Breaking:** Adding a batch of facts returns the ID and status of every stored row in `results`, and rejects unknown fields. `verify_facts` returns the facts with stale sources in `results` instead of `stale`, and an error for an unknown fact. The `glossary` counts of `index_notes` are `total` and `indexed`, where the latter no longer includes unchanged entries.
- **Breaking:** The CLI exits with 2 if a setting is wrong, and with 1 if `notes facts add -F` rejected some of the rows, after printing the result.
- Commands that need no search, such as `notes ls` and `notes facts ls`, start four to six times faster, as they no longer load the Qdrant client.
- If the embedding service is unavailable, changing a note, fact or glossary entry retries for up to 30 seconds and indexing for up to ten minutes. Indexing then stops and reports the outage in `error` instead of trying every other note.
- `notes index --force` replaces notes one by one, so the others can be found if it is interrupted.

### Added

- Notes have the `path` of their file in every listing, search and lookup, and `notes ls --files` and `notes search --files` print nothing else.
- `notes show`, `edit`, `rm`, `restore` and `search --similar` accept the path of a note instead of its UUID, and `show` and `rm` several notes. A copy or hard link of a note does not stand for it.
- `notes search` works with filters alone, such as `notes --after 2026-01-01`.
- `revalidate_sources(fact_id=...)` and `notes facts verify ID --revalidate` mark only the sources of one fact as current.
- `notes facts --entity` and `--neighbors` accept `-n`, and `query_facts` applies `limit` to them.
- The CLI describes every command and option in its help, warns if the limit cut off a list, suggests a command for a mistyped one, and understands `notes help`.
- The server gives clients instructions, tells which tools only read or can overwrite data, and declares the accepted values of parameters and the fields of a fact.

### Fixed

- An invalid `after` or `before` date is an error, both as an argument and anywhere in the query. The MCP server took it for 1970-01-01.
- Searches with a date, `-tag:` or `title:` find every matching note. Only the best matches for the text were checked, which left out the others.
- `ls` and `list` list entries after `notes gloss`, `facts`, `tags` and `cat`, also with options before them. `notes facts ls` and `notes gloss ls` searched for "ls".
- `notes new` without content no longer creates a blank note from empty input. Use `--content ''` for one.
- Tools reject unknown arguments, which were dropped, and combinations of which they would ignore a part, such as the `fact_id` that `manage_facts` ignored when revalidating sources. They also reject calls with nothing to search for or to change, and finding notes similar to one that does not exist.
- Revalidating sources with an empty source ID is an error. It applied to every source of the given type.
- Revalidating sources waits for indexing in progress, and updates the facts in the search index.
- Rejected rows of a batch of facts come with the reason, and `true` is no longer taken for a confidence of 1.0.
- Facts and glossary entries that were deleted while the index was unavailable no longer turn up in searches.
- `mcp-notes --help` and `--version` no longer start the server.
- Changing or deleting a note removes the keywords that it was indexed with, also if an earlier release split them differently, so keyword scores stay correct.
- `index_healthy` is false if a fact could not be indexed.
- Search results with equal scores have a stable order.
- `NOTES_SEARCH_LIMIT_DEFAULT`, from 1 to 100, applies to searches without a limit. It had no effect.
- A closed output pipe, as in `notes ls | head -1`, is not an error.
- Notes that were added or moved by other means, such as `git pull`, can be read, changed and deleted. An added note has to be listed, indexed or named by its path first.

## [2.0.0] - 2026-12-22

### Changed

- **Breaking:** The MCP server provides 13 tools instead of 39.

  | Removed | Use instead |
  |---------|-------------|
  | `find_similar_notes` | `search_notes(similar_to=...)` |
  | `get_note_links`, `get_note_history` | `read_note(include_links=true, include_history=true)` |
  | `restore_note_version` | `update_note(restore_version=...)` |
  | `list_tags`, `rename_tag`, `merge_tags`, `list_categories`, `move_category` | `organize_notes(action=...)` |
  | `lookup_term`, `search_glossary`, `list_glossary` | `query_glossary` |
  | `add_glossary_entry`, `update_glossary_entry`, `delete_glossary_entry` | `manage_glossary(action=...)` |
  | `list_facts`, `search_facts`, `get_entity`, `get_neighbors`, `find_connections` | `query_facts` |
  | `add_fact`, `add_facts_batch`, `update_fact`, `delete_fact` | `manage_facts(action=...)` |
  | `check_fact_integrity`, `get_source_statistics`, `get_facts_with_stale_sources` | `manage_facts(action="verify")` |
  | `revalidate_fact_sources` | `manage_facts(action="revalidate")` |
  | `check_note_health`, `get_embedding_status` | `get_status` |
  | `reindex_notes`, `index_facts` | `index_notes` |

- **Breaking:** CLI commands are consolidated. A removed command name now starts a search.

  | Removed | Use instead |
  |---------|-------------|
  | `notes similar ID` | `notes --similar ID` |
  | `notes gloss ls`, `search`, `lookup` | `notes gloss [QUERY] [--exact]` |
  | `notes gloss add`, `update` | `notes gloss set` |
  | `notes facts ls`, `query`, `search` | `notes facts [QUERY]` with filters |
  | `notes facts entity`, `neighbors`, `connections` | `notes facts --entity`, `--neighbors`, `--from` |
  | `notes facts add-batch FILE`, `update` | `notes facts add -F FILE`, `notes facts edit` |
  | `notes integrity` | `notes facts verify` |
  | `notes report`, `notes facts index` | `notes status`, `notes ls`, `notes index` |

- `notes index` and `index_notes` cover notes, facts, and glossary entries, and return separate counts for each. Startup indexing still covers notes only.
- `notes status` and `get_status` list up to 20 orphan notes.
- `notes show ID --history` and `read_note` return the restorable versions of a deleted note.
- `query_facts` returns 20 facts by default instead of 50.
- The bundled skill is shorter.

### Removed

- **Breaking:** All seven `notes://` MCP resources and their update notifications. Use `get_status`, `list_notes`, and `organize_notes`.

## [1.5.1] - 2026-12-22

### Changed

- Pin `vector-core` to `v1.14.0` (multimodal profile compatibility and transport error handling).

## [1.5.0] - 2026-12-22

### Added

- `notes` CLI for semantic search, note editing and history, links, tags, categories, glossary entries, facts, source integrity, and all seven note reports. Use `--json` for scripts and `notes skill` for examples.
- Tag renames, tag merges, and category moves preview affected notes by default. Pass `--apply` to write changes.
- `notes index` indexes changes on demand. `--force` rebuilds the index. Other CLI commands skip the server's background startup indexing.

### Changed

- The CLI and the MCP server now share the same operations. `notes mcp` runs the existing `mcp-notes` server with unchanged tools and resources.

## [1.4.0] - 2026-12-07

### Added

- Shared embedding profiles: the `[servers]` entry `mcp-notes` in vector-core's `embedding.toml` selects the profile for notes, glossary and facts, including its `auto_migrate` policy.
- `get_embedding_status` reports the embedding configuration, all index generations, and whether the configuration matches the active one. It never contacts the embedding backend or starts a migration.

### Changed

- Startup auto-indexing runs in the background, so a slow or migrating embedding backend no longer delays the MCP handshake. Until it finishes, writes and the first search wait for it. Shutdown cancels it.
- Requires vector-core 1.13.0, which refuses to return to a previous embedding model by configuration alone. Use `vector-core-embed rollback`. Upgrade and restart every process sharing an index together.

## [1.3.17] - 2026-11-02

### Changed

- Pin vector-core to v1.12.1. Its fix concerns vector-core's own glossary search path; note glossary searches already resolve their target through the lock-free path added in 1.3.16, so no behavior changes here.

## [1.3.16] - 2026-11-02

### Changed

- Searches no longer wait for note mutations in progress. Every search, similar-note, fact and glossary search resolved its target through the collection operation that note tools hold for a whole mutation, including embedding the note's chunks, so a search in this or another server process waited for any create, update, delete or bulk rewrite in progress. Searches now use vector-core's lock-free binding check (`current_embedding_binding`) and read the generation they are already bound to without the lock while it is still the active, verified one. The first search in a process, a generation another process has published, and a generation this process migrated but has not yet registered with the vocabulary still go through the locked path, which binds, migrates or fails closed as before. Mutations keep holding the lock across their whole operation.
- Pin vector-core to v1.12.0, which adds that check.

## [1.3.15] - 2026-11-02

### Fixed

- Moving or renaming a note no longer logs `Git mv failed, using add` at WARNING level (#103). The note file is always moved on disk before the move is committed, so the `git mv` that `commit_move` ran first could only fail, and every routine move, category change or rename paid for a failing git subprocess and a misleading warning. The rename is now staged directly when the file has already moved: the new path is added and the old one removed from the index if it is tracked. The resulting commit and its history are the same as before, and `git mv` still runs if a caller has not moved the file yet. A failure to remove the old path from the index is now reported as an error instead of committing the note at both paths.

## [1.3.14] - 2026-11-01

### Changed

- Pin vector-core to v1.11.0. With `VECTOR_EMBEDDING_GLOBAL_CONCURRENCY` set, query embeddings now go ahead of document embeddings at the cross-process limit, so a note, fact or glossary search no longer waits behind the queued batches of a bulk re-index in another process sharing the embedding backend; it waits only for requests already in flight. Note indexing yields to waiting searches in the same way. Restart every server process that shares the backend so all of them observe the new priority.

## [1.3.13] - 2026-11-01

### Fixed

- Regression tests now pin what keeps a deleted note out of the index when an update races the delete (#66). Every note tool holds the cross-process collection lock from before its service call until it returns, so a delete's index removal and file removal happen under one hold of that lock and no update in this or another process can read the note in between. The tests show a delete waiting for an update parked in its embedding, in one process and across two; show that an update arriving while a delete is in progress waits and then finds the note gone, and that the same sequence without the lock scope does bring the deleted note back; and check that the create, update, delete, restore, category move and tag rename and merge tools keep the lock across their service calls. No runtime change.

## [1.3.12] - 2026-11-01

### Fixed

- The UUID index no longer loses notes when several server processes share a notes directory (#68). Each process kept its own copy of `.index/uuid_paths.json` and rewrote the whole file from it, so a process that saved a stale copy dropped notes another process had just created, and could bring back a note another process had deleted. The dropped note's file stayed on disk but could not be read by UUID until a full rebuild, which nothing triggered. Every change to the index is now one transaction under a cross-process file lock: the current file is read again, only that change is applied, and the result is written atomically with a temporary file and a rename, so readers never see a half-written file either. A lookup that misses re-reads the file when it has changed, so a note created by another process is found without a rescan. Server processes still running an older release write the index without the lock, so restart all of them after upgrading.

## [1.3.11] - 2026-11-01

### Changed

- Pin vector-core to v1.10.2, which makes fuzzy matching of query terms that are not in the vocabulary about a hundred times faster and stops it from resolving a term to one that no stored note contains any more. Note searches build their sparse query on the event loop, so every misspelled or unfamiliar word in a search used to block the server for a few hundred milliseconds; it now takes a few milliseconds. Search results are otherwise unchanged. vector-core now depends on `rapidfuzz`.

## [1.3.10] - 2026-11-01

### Fixed

- Versioning and link tests now check the behavior they describe (#96). The restore test looked for a `sha` or `commit` key that history entries never carry, so it ended without restoring anything; it now restores the creation commit by `commit_sha` and checks that the note body is back to the original. The history test asserts the three versions a create and two updates produce, the link tests assert the exact outgoing, incoming and broken sets, and the `get_note_links` structure test fails on an error response instead of passing. Each was checked against a deliberately broken tool. No runtime change.

## [1.3.9] - 2026-11-01

### Fixed

- The test suite passes without Qdrant or an embedding service (#92). 74 tests that drive the tools (note CRUD, tags, categories, history and restore, links, MCP resources, glossary) failed offline because binding the notes collection makes a real embedding request to resolve the embedding identity, even where a test only checks files, git or metadata. They now opt into an `offline_collection` fixture that backs the tools with an in-memory Qdrant and a deterministic embedder that never reaches the network. Tests marked `requires_full_stack` cannot use it and still run against the real services. The offline suite now passes in full, and in about 40 seconds instead of several minutes of connection retries.

## [1.3.8] - 2026-11-01

### Changed

- Pin vector-core to v1.10.1, which fixes `database is locked` errors when several processes open the same new SQLite store at once. The glossary, facts, vocabulary and embedding cache databases this server shares with other servers are among the stores affected.

## [1.3.7] - 2026-11-01

### Fixed

- `NOTES_MAX_NOTE_SIZE_KB` now bounds every read of a note file, not only `read_note` (#69). Listing notes, the health check, link resolution, indexing at startup, note updates and moves, and the embedding-migration source scan all read the whole file first, so a single huge `.md` file copied or restored into the notes directory could exhaust memory despite the limit. All of them now go through one reader that checks the size on the open file and never reads more than one byte past the limit, so a file that grows while it is being read is still refused. Bulk scans record an oversized note as a parse error, so it shows up in `check_note_health`, and keep going; the migration scan treats it as an unavailable source. The deleted-note check identifies an oversized note from the first `NOTES_MAX_NOTE_SIZE_KB` of its file, and when that is not enough to find its id, it removes nothing and reports the index unhealthy instead of treating the note as deleted.

### Changed

- The limit is compared in exact bytes (`NOTES_MAX_NOTE_SIZE_KB * 1024`). `read_note` previously rounded the size down to whole kilobytes, so it accepted files up to just under one kilobyte over the limit.

## [1.3.6] - 2026-11-01

### Fixed

- Notes whose markdown file was deleted outside the server (git checkout or pull, a restore, a manual delete) are removed from the index by the next `index_all`, incremental or forced (#64). Before, their points stayed searchable indefinitely and the index still reported healthy, and since forced reindexing only cleared notes it could still locate on disk, even `reindex_notes(force=True)` could leave them behind. A note counts as deleted only when no file under the notes directory belongs to it, so a note that fails to parse keeps its points. Nothing is removed when the notes directory is missing or cannot be fully read, and an incremental pass also removes nothing when the directory holds no notes at all; both report the index unhealthy, and a forced reindex is needed to clear an emptied directory.
- A forced reindex no longer clears the points of a note whose file exists but fails to parse.
- Notes that keep their points without a parsed source, such as a note whose file fails to parse or a deleted note that could not be removed yet, stay counted in the notes vocabulary statistics, so deleting or repairing such a note later keeps those statistics exact.

### Added

- Note and chunk points record the notes directory that wrote them in a `notes_root` payload field (a short hash of the resolved path), so a shared collection (`VECTOR_COLLECTION_NAME`) can remove only its own deleted notes. Existing points gain the field in place on the next incremental index, without reindexing. In a shared collection, deleted notes indexed before this release carry no marker and are kept with a warning; in the default per-directory collection they are removed.
## [1.3.5] - 2026-11-01

### Fixed

- Full-stack test runs no longer leave their collections behind in the Qdrant they run against (#90). Test teardown deleted a collection named after the logical collection, but since embedding generations that name is only an alias for a physical `vcgen_*` collection, so nothing was removed; one full run left about 100 collections and aliases behind. Teardown now deletes the alias, every generation whose manifest names the test's logical collection, and any legacy collection of that name, and an end-of-session sweep repeats it for tests that died before their teardown. The facts integration tests use a unique collection name per run.
- A facts integration test called a private vector-core helper renamed in vector-core 1.9.0; it now reads the stored facts through the current helper.

## [1.3.4] - 2026-10-31

### Fixed

- Editing or deleting a single note keeps the shared sparse vocabulary in step with what is indexed (#65). Every `index_note` added the note's summary and chunk documents again without removing the previous ones, so each edit inflated the notes document count and term frequencies until the next full index, skewing IDF for every codebase sharing the vocabulary database. A single-note write now reads the note's current token sets back from its stored points and swaps them for the new ones in one delta before vectorizing, so terms a note introduces reach its own sparse vectors. Deleting a note retires its documents once its points are gone.
- A failed note write leaves the vocabulary describing what is actually stored. A write that fails partway through replacing a note's points, or a cancellation, is reconciled against the points read back afterwards, and `index_all` does the same for every note it registered but did not finish writing. A failed vocabulary write is logged and the note is still indexed.
- A note write or search that publishes an embedding migration registers what the new generation stores. The migration rebuilds changed notes from their current source without touching the vocabulary, so the next single-note write cancelled against those rebuilt points and dropped the note's new terms and chunk count from the document statistics until the next full index.

### Changed

- Pin vector-core to v1.10.0. Its facts indexer now keeps the facts vocabulary in sync on `add_fact`, `update_fact` and `delete_fact`, which previously skipped vocabulary bookkeeping after the first training, so facts with new terms lacked them in their sparse vectors and the facts document count drifted. Run `index_facts` once after upgrading to bring an existing facts contribution back in line with the stored facts.

## [1.3.3] - 2026-10-31

### Fixed

- Note-level search results carry an excerpt again. Since 1.3.0 a note's summary point keeps its text as the retained embedding input instead of `content`, and the result converter read only `content`, so every `result_type: "note"` hit from hybrid search, the note roll-up, and filter-only listings came back with an empty excerpt. (#88)

## [1.3.2] - 2026-10-04

### Changed

- Pin vector-core to v1.8.1 for embedding gateway retry fixes.

## [1.3.1] - 2026-10-02

### Changed

- Pin vector-core to v1.8.0 for opt-in tokenizer-derived integer embedding inputs via `VECTOR_EMBEDDING_INPUT_ENCODING=token_ids`, exact serialized request batching, and encoding/tokenizer-scoped identities and caches. Text remains the default input encoding.

## [1.3.0] - 2026-10-02

### Changed

- Pin vector-core to v1.7.0 for strict lossless embedding inputs, searchable fragments, and recoverable fragment-group replacement.
- Note-level search rolls up matches from complete indexed passages, with distinct note candidates selected before rank fusion. Similar-note lookup compares all source passages and ranks notes by their best passage-pair match. Summary vectors remain auxiliary representations.
- Note chunks retain full searchable text and exact body character spans. Chunk limits include metadata, and model-aware splitting preserves oversized paragraphs, header-only sections, whitespace, and tails without truncation.
- Auxiliary summary inputs can use independently searchable embedding fragments when they exceed the configured model capacity. Replacing their canonical point retires obsolete fragment children.

### Fixed

- Highlights can inspect retained searchable text beyond the previous payload excerpt limit. Source-backed embedding migrations rebuild changed chunk layouts and ignore derived fragment children during source reconciliation.
- Note hashes and indexing-policy markers become current only after passage writes and orphan cleanup complete. Failed new-note or existing-note writes remain pending and are retried by incremental indexing.
- Public index status counts only completed current-policy notes and reports pending or policy-mismatched entries as unhealthy without removing them from the incremental retry map. Bulk indexing remains unhealthy while retained incomplete groups lack readable source, including no-work passes and passes that successfully index other notes.
- Filter-only listings exclude derived embedding fragments before pagination, returning canonical records without duplicate notes or fragment-starved candidate limits.
- Explicit fact and glossary searches group complete passage matches by entity, including sparse-only fallback. Winning tail fragments hydrate canonical display fields while preserving their actual snippet highlights.
- Default note/chunk and mixed all-types searches group fragments by original source record and retain markerless legacy candidates. Mixed searches validate canonical entity lineage before hydrating winning display fields.
- Similar-note lookup queries every source vector with bounded concurrency, cancels and joins a failed query batch, and hydrates only final winners.
- Embedding migrations preserve complete retained note groups when their original files or source directory are unavailable. Legacy metadata-only summaries without a reconstructable body fail explicitly and leave the active generation intact; missing files do not imply deletion.
- Tests initialize session-owned cache, vocabulary, shared-store, and note paths before settings imports, replacing ambient data paths and cleaning them on exit. Subprocess tests inherit isolation, and service endpoints require explicit configuration.

## [1.2.1] - 2026-10-01

### Fixed

- Update vector-core to v1.6.1 to avoid duplicating retained content while preserving explicit embedding inputs, and to bound migration upserts by payload size.

## [1.2.0] - 2026-10-01

### Added

- Configuration-only embedding migrations rebuild mixed collections into isolated physical generations before search or indexing, including when startup auto-indexing is disabled. Previous collections remain available for rollback, and interrupted candidates never become active.
- Optional `tokenizer` installation extra enables exact model token limits through vector-core.

### Changed

- Pinned vector-core to v1.6.0 for reversible collection migration, role-aware embedding profiles, and tokenizer-backed input limits.

### Fixed

- Search and incremental writes use compatible, fixed generation targets instead of mixing vectors from different models, dimensions, deployments, or formatting profiles. Superseded clients must restart before writing again.
- Source mutations share the migration lock. Legacy note reconciliation replaces complete changed note/chunk groups and removes confirmed deleted notes without dropping glossary, fact, or document records. Failed candidates leave source files and vocabulary contributions unchanged.
- Query embeddings explicitly use the query role, while indexed content uses the document role. New note points retain their embedding input for future source-independent migrations.
- The shared `VECTOR_COLLECTION_NAME` override is honored consistently by note indexing and search.

## [1.1.2] - 2026-09-04

### Changed

- Pinned vector-core to v1.5.0, enabling opt-in deployment-safe persistent embedding reuse and endpoint/model-scoped request scheduling shared across local MCP processes.

## [1.1.1] - 2026-09-01

### Fixed

- **Create and category-changing update responses now return the canonical path-derived category.** Categories are slugified into directory paths, but `create_note` and `update_note` returned the caller's raw value. A response could therefore report `Work & Projects/Client (Main)` while the next read and indexed payload reported `work-projects/client-main`. Mutation responses now derive the category from the final path, matching reads and search while preserving root and unchanged categories.

### Changed

- Pinned vector-core to v1.4.3, which keeps each file lock on a stable inode so concurrent waiters cannot split across replaced lock files.

## [1.1.0] - 2026-08-21

### Added

- **The server now supports the stateless MCP `2026-07-28` protocol.** Modern requests carry their protocol version and client capabilities independently, receive server identity in each result, and use `server/discover` instead of a connection-scoped initialization handshake. The MCP Python SDK v2 supplies the wire validation, required `resultType` and cache metadata, cancellation behavior, and stdio framing.
- Protocol tests exercise modern and legacy negotiation, deterministic `tools/list` ordering, resource discovery, and side-effect-free tool dispatch against the real registered surface without reading note data. They also verify the conservative `ttlMs: 0`, `cacheScope: "private"` defaults used for static listings.

### Fixed

- Startup auto-indexing and async resource cleanup now run inside `MCPServer`'s lifespan on the serving event loop, preventing cached clients from being reused after their original loop closes.
- Successful note, tag, category, and version mutations now publish resource-update events for the server's dynamic `notes://` resources to modern subscription streams.

### Changed

- Replaced the removed `FastMCP` API with `MCPServer` and now publish the package version through its public constructor instead of mutating the private low-level server.
- Upgraded to `mcp~=2.0.0` and pinned vector-core v1.4.2 for its SDK v2-compatible registration checks. SDK v2 serves `2025-11-25` and earlier handshake-based clients from the same stdio process, so existing clients remain supported while modern clients use the stateless path.

## [1.0.46] - 2026-07-25

### Fixed

- **The test suite no longer depends on the developer's ambient environment to pass.** Settings read the embedding dimension from the environment once, at import, and left it at zero when unset, so every test that stored a vector failed with `embedding_dim not yet initialized` — 34 failing or erroring tests on a clean checkout. Tests that build their own vectors only need the dimension to be some consistent number, so the suite defaults one. An explicitly exported dimension still wins, because a developer running against a real embedding service needs the dimension that service actually returns.
- **Tests that require a live embedding service are skipped when one is not reachable, rather than failing.** `TestFactIndexerIntegration` documented itself as "skipped if unavailable" while carrying no skip condition at all, and the search and fact-indexing integration modules had none either, so all of them failed at the first embedding call on a checkout without the service. A shared `requires_full_stack` marker now guards them. A clean checkout with no services reports 765 passed and 32 skipped.

### Changed

- **Development dependencies moved from an extra to a PEP 735 dependency group.** `uv sync` installs a dependency group by default but skips an extra unless it is named, so the project environment was left without pytest and `uv run pytest` silently fell through to whatever pytest was on `PATH`. That interpreter brought its own installed `vector-core`, meaning the suite could report on a different copy of the library than the one this project pins. Deployments that want a lean environment can pass `uv sync --no-default-groups`.


## [1.0.45] - 2026-07-25

### Changed

- **Pinned vector-core to v1.4.0.** Every Qdrant request now carries the configured `qdrant_operation_timeout` instead of qdrant-client's five second default, which nothing had been overriding. Any request whose duration scales with the size of the working set was subject to that cap regardless of configuration, and exceeding it raised `ResponseHandlingException(ReadTimeout(''))` — an exception with an empty message, naming neither a timeout nor a duration. Re-indexing the note corpus, where a bulk upsert can exceed five seconds, is where this server was most exposed.

## [1.0.44] - 2026-07-24

### Changed

- **Pinned vector-core to v1.3.1.** `update_codebase_incremental` can now establish a codebase document count instead of silently discarding it, so a corpus maintained purely by deltas no longer reports zero documents while contributing document frequencies. It also caps a removal at what the codebase actually contributed, keeping the shared aggregate equal to the sum of the per-codebase contributions, and floors counts and frequencies at zero: a negative value made the query weighting `log((total + 1) / (df + 1)) + 1` divide by zero or take the logarithm of a negative number, raising out of `vectorize_query` for every codebase sharing the database.

## [1.0.43] - 2026-07-24

### Fixed

- **The per-note lock now actually excludes concurrent writers.** `_file_lock` unlinked its lock file on release, but `flock` is associated with the inode rather than the pathname. A waiter that had already opened the file kept its lock on the now unreachable inode, while the next arrival created a fresh inode and took an uncontended lock on that, so two callers ran the same note's read-modify-write at once. Under an eight-way contention test this was not a rare interleaving: mutual exclusion was violated on the majority of acquisitions, with up to three holders inside the critical section at once. `NoteStore.update` and `NoteStore.delete` rewrite the note file and the UUID index under this lock, so the exposure was lost updates and an index disagreeing with what is on disk. The lock file is now created once and left in place; it is empty, and one accumulates per note UUID ever locked.
- **Startup no longer deletes lock files it judges stale.** Lock files older than an hour were removed on `ensure_directories()`, which is the same defect from the other direction: deleting a file another process is holding leaves that process with an orphaned inode while the next arrival locks a new one. Age carries no information here, because the kernel releases a `flock` as soon as the holder's descriptor closes, including when the process dies, so an old lock file is simply an unheld one.
- **A notes directory that was already a git repository now excludes the lock directory too.** The `.gitignore` covering `.locks/` is only written when this package initialises the repository itself, so an adopted repository never got it. Now that lock files persist, that left them as permanent untracked entries which `git add -A` could commit, and a later checkout or sync replacing a held lock's inode would recreate the very failure persistent lock files prevent. The rule is appended to git's `info/exclude`, which is not version-controlled and leaves any `.gitignore` the user maintains untouched. It goes in the repository's common directory, since that is where git reads `info/exclude` from even for a linked worktree, so the rule is shared with every worktree of the repository. Bare repositories are left alone, having no working tree to exclude anything from.

### Upgrade note

Restart every running server process. Keeping the existing lock file name means an upgraded process and one still running the old code contend on the same path, rather than on two different ones, but a process running the old code still unlinks that file out from under the new one. Only leaving the mixed-version window closes the gap.

### Known limitation

The lock covers the note file and the UUID index, not the Git commit, which `NoteService` performs after `NoteStore` has released it. Two concurrent service-level operations on one note can therefore still interleave around their commits.

## [1.0.42] - 2026-07-10

### Changed

- **Pinned vector-core to v1.3.0.** Brings in the restored MCP tool registration verification, which had been silently skipped against current FastMCP releases and now genuinely checks that every expected tool registered at startup, and the `find_connections()` fix for duplicate paths on a self-referential fact.

## [1.0.41] - 2026-07-10

### Fixed

- **New facts are now immediately available to semantic fact search.** `add_fact` committed facts to SQLite without adding them to the semantic index, and `add_facts_batch` had the same omission, so newly created facts stayed invisible to `search_facts` until a manual `index_facts` run. Single creates now call `index_fact`, while batch creates use one incremental `index_all(force=False)` pass instead of invoking the indexer once per fact. Index maintenance remains best-effort after the database commit: an indexing failure is logged but does not lose the fact, change the successful create response, or abort the batch. The batch tool documentation now also reflects that each newly created fact is committed independently rather than claiming one enclosing transaction.

## [1.0.40] - 2026-07-04

### Fixed

- **`add_facts_batch` no longer crashes the whole batch on a non-string date.** Batch facts arrive as `list[dict]` whose values are not type-coerced by the tool schema, so a `valid_from` or `valid_to` that is not a string (for example a JSON integer `2020`) made `date.fromisoformat` raise `TypeError`, which was not caught (only `ValueError` was), aborting the entire batch after earlier valid facts had already been committed. This is the same partial-commit-abort class that was fixed for a non-string subject, predicate, or object in v1.0.33; the date fields were missed. Date parsing now runs through a shared `_parse_optional_iso_date` helper that reports a non-string date as a per-item error and continues with the rest of the batch. `add_fact` and `update_fact` declare typed `str | None` parameters and never hit the non-string path; `add_fact` now shares the same helper so date parsing lives in one place.

## [1.0.39] - 2026-06-25

### Fixed

- **`get_note_links` no longer crashes when a note on disk has unparseable frontmatter.** The outgoing-link loop caught only `NoteNotFoundError` from `get_summary()`, and the source note's read plus parse was guarded the same narrow way. But a note whose file exists (so it is in the UUID index and `exists()` returns True) can still fail to parse: a missing `---` fence, invalid YAML, non-mapping frontmatter, an oversized frontmatter block, or a missing required field all raise a bare `ValueError` (or `FrontmatterTooLargeError`, a `ValueError` subclass), not `NoteNotFoundError`. That exception propagated out of the tool and aborted the entire link view for the note. Both paths now catch the same set of storage and parse errors that `NoteStore.list_all`/`iter_all` already tolerate per file: a corrupt outgoing target is reported in `broken` and skipped, and a corrupt source note returns empty links. Known limitation: a corrupt target is still not flagged by `get_all_broken_links`, which checks only index-level existence.

## [1.0.38] - 2026-06-20

### Fixed

- **`get_note_links` no longer crashes on a dangling outgoing link when the in-memory UUID index is stale relative to disk.** `NoteStore.get_summary()` resolved the path from the UUID index and read it without checking the file still exists, unlike `read()`/`delete()` which rebuild the index and raise `NoteNotFoundError` when a path is in the index but the file is gone. So if a linked note's file was removed out-of-band (an external delete, or a `git pull`/`checkout`/`stash` in this git-backed markdown store) while its UUID lingered in the not-yet-reindexed index, resolving the link target raised a bare `FileNotFoundError`. The link resolver only catches `NoteNotFoundError`, so the exception propagated and the entire link view for the note failed instead of reporting the target in `broken`. `get_summary()` now applies the same stale-index guard as `read()`, so a dangling target is correctly reported as broken.

## [1.0.37] - 2026-06-20

### Fixed

- **Corrected the `update_fact` documentation for clearing `context`/`valid_from`/`valid_to`.** The docstrings said "pass null to clear", but the tool cannot distinguish an omitted argument from an explicit JSON null (both arrive as `None`), and `None` is treated as "leave unchanged". The actual clear mechanism is an empty string `""`: it clears `valid_from`/`valid_to` to null and sets `context` to blank. Following the old documentation (passing null) silently left the field unchanged. The docstrings now describe the real behavior.

## [1.0.36] - 2026-06-20

### Fixed

- **`create_note`/`update_note` no longer write duplicate tags when distinct raw tags canonicalize to the same stored form.** The two write paths normalized tags with an inline comprehension that did not deduplicate and did not route through `normalize_tag`, so passing tags like `["My Tag", "my-tag"]` stored (and returned) `["my-tag", "my-tag"]`. The read/parse path deduplicates, so the create/update response disagreed with every later read of the same note, and the note's frontmatter held redundant entries. Both write paths now use `normalize_tag` with order-preserving deduplication, matching the read path.

## [1.0.35] - 2026-06-20

### Fixed

- **A note whose frontmatter has an unquoted date (e.g. `created: 2024-01-15`) is no longer silently excluded from every result.** PyYAML loads an unquoted date-only value as a `datetime.date` (not a `datetime` or a string), which the datetime parser did not handle, so parsing the note raised `ValueError`. Through `read_note` this surfaced as an error; through the bulk paths (`list_notes`, `search_notes`, link/backlink resolution, indexing, `list_tags`, `list_categories`) the note was swallowed as a parse error and silently dropped, making a valid note invisible and unsearchable. Unquoted date-only values (the default shape produced by Obsidian, Jekyll/Hugo, Logseq, and hand-edited notes) are now accepted and promoted to midnight UTC.

## [1.0.34] - 2026-06-20

### Fixed

- **Hybrid search no longer silently drops matching results when `limit` is large.** The post-fusion fetch size scales with the requested limit (3x, to survive post-filtering), but the per-modality prefetch pool was a fixed `rrf_prefetch_limit` (50). RRF fusion only ranks the union of the two prefetch candidate lists, so once the limit approached or exceeded 50 the fusion stage was starved of candidates and returned fewer results than requested even though more notes genuinely matched (e.g. `search_notes(query=..., limit=80)` could return ~73). The prefetch pool now scales to at least the post-fusion fetch size, so fusion can return up to the requested limit. `search_notes`, `search_glossary`, and `search_facts` (which share the hybrid path) now also enforce their documented maximum limit of 100, bounding the prefetch fan-out.

## [1.0.33] - 2026-06-20

### Fixed

- **`restore_note_version` no longer raises an unhandled error for a syntactically valid but unknown commit SHA.** Resolving a 40-character hex SHA that names no object in the repository raises a bare `ValueError` from GitPython, which `get_version_content` did not catch (it caught only malformed-ref errors), so the tool surfaced an internal exception instead of the documented clean error response. It now returns the same `INTERNAL_ERROR` ("Failed to restore version ...") for an unknown valid-hex SHA as it already did for a malformed one, matching the sibling history method.
- **`add_facts_batch` no longer crashes on a non-string field, and reports it as a per-item error instead.** Batch facts arrive as a list of dicts whose values are not type-coerced, so a non-string `subject`, `predicate`, `object`, or type field reached the entity-name validator and raised an `AttributeError`, aborting the whole batch after some facts had already been committed and returning no accounting. The validator now rejects non-strings with a clear error, which the batch loop records in `errors[]` and skips, so valid facts in the same batch are still added and the documented summary is returned.

## [1.0.32] - 2026-06-20

### Fixed

- **Updating a note's tags, title, or category no longer drops its frontmatter-only links.** An update rebuilt the note's links from the inline `[[uuid]]` references in the body, so when a note had a link in its frontmatter `links` list with no matching inline reference (a hand-edited or imported note), any update that did not change the body silently removed that link. Because backlink, orphan, and broken-link resolution treat frontmatter links as real edges, a single `rename_tag`, `merge_tags`, or `move_category` could strip those edges across every note carrying the affected tag, and a note could even flip to "orphan". An update that leaves the body unchanged now preserves the existing frontmatter links alongside any inline ones.

## [1.0.31] - 2026-06-20

### Fixed

- **A force reindex (`reindex_notes`) no longer destroys the glossary and fact indexes.** Notes, chunks, glossary entries, and facts share a single Qdrant collection, but a forced note reindex cleared it by deleting and recreating the whole collection, wiping every glossary and fact point as collateral. The glossary has no rebuild path, so `search_glossary` returned nothing for every query after a reindex (the entries still existed in the database and `lookup_term`/`list_glossary` still worked, but semantic glossary search stayed empty until each entry was individually re-added or updated). The forced reindex now clears only the note and chunk points it owns (a scoped delete by point type), preserving the glossary and fact points, mirroring how the facts indexer already scopes its own clear.

## [1.0.30] - 2026-06-20

### Fixed

- **`update_fact` now re-indexes the fact, so semantic fact search reflects the update.** `update_fact` changed the fact in the database but never re-indexed it, so `search_facts` (which reads straight from the indexed payload) kept returning the fact's old context, confidence, and validity until a full `index_facts(force=True)`. It now re-indexes the updated fact, best-effort so an unavailable index does not fail the update. This completes the fact index synchronization started in 1.0.29 (`delete_fact`), and relies on vector-core v1.2.11 making `index_fact` atomic so a transient re-index failure cannot drop the fact from search.

### Changed

- Bump vector-core to v1.2.11 (atomic `index_fact` re-indexing).

## [1.0.29] - 2026-06-20

### Fixed

- **`delete_fact` now removes the fact from the semantic index.** Fact search (`search_facts`) reads straight from the indexed payload with no existence check against the store, but `delete_fact` only removed the fact from the database, so a deleted fact kept being returned by `search_facts` (the orphaned point lingered until a full `index_facts(force=True)`). `delete_fact` now also deletes the fact's index point, best-effort so an unavailable index does not fail the delete (mirroring how note and glossary deletes keep their indexes in sync).

## [1.0.28] - 2026-06-20

### Fixed

- Bump vector-core to v1.2.10, which fixes `find_connections` (the `find_connections` notes tool) duplicating an entity reachable through several facts at the maximum depth and crowding out other distinct reachable entities at the result limit.

## [1.0.27] - 2026-06-20

### Fixed

- **Deleting a note while a concurrent rename moves it no longer leaves the note committed in git history.** `delete()` removes the note from the search index with an `await`, which is a suspension point. It captured the note's path *before* that await and then committed the deletion against it. If a concurrent `update` that changes the note's category or title git-moved the note while `delete` was parked, the deletion was committed against the stale old path, so `git rm` failed (the old path was no longer tracked), the error was swallowed, and no delete commit was recorded. The note was gone from disk and the index but its blob remained committed at the new path (a lost delete and a divergent working tree, from which a `git checkout` could resurrect it). `delete()` now resolves the path after the index await, just before the synchronous delete and commit, so it always commits against the note's current path.

## [1.0.26] - 2026-06-20

### Changed

- Bumped `vector-core` to `v1.2.9`. This improves fuzzy query-token matching: vector-core no longer caps fuzzy match candidates before scoring, so a typo or rare token in a note search reliably finds its closest vocabulary term instead of occasionally missing it on a large vocabulary (`vectorize_query`, which the search path uses, has fuzzy on by default). v1.2.9 also makes `FactStore.update_source_status` refuse an unscoped (no-selector) status reset; mcp-notes already guards this at its `revalidate_fact_sources` tool, so this is defense in depth. The v1.2.9 query field-prefix parser fix is not exercised here.

## [1.0.25] - 2026-06-20

### Fixed

- **A note large enough to be split by headers no longer indexes each section's header line twice.** When a note exceeds `max_chunk_chars` it is split into sections by H1/H2 headers. Each section recorded its start line as the header's own line, so the slice that became the section body kept the raw header, and the chunk builder then re-emitted the section title as a header on top of it. The result was the header appearing twice at the start of the chunk (for example `## First` immediately followed by `# First`), and that duplicated text was embedded and tokenized into the search index. Sections now start at the line after their header, so the header appears once. Notes small enough to fit in a single chunk were never affected.

## [1.0.24] - 2026-06-20

### Fixed

- **`get_orphan_notes` (and the orphan count in the note health report) no longer treats a note's link to itself as an incoming link.** An orphan is a note with no incoming links. When building the set of linked-to note ids, the scan unioned every note's frontmatter links and inline `[[uuid]]` body links without excluding the note's own id, so a note that referenced itself (an inline `[[<own-uuid>]]` or its own id in frontmatter links) added itself to that set and was excluded from the orphan list even when no other note linked to it. The scan now discards each note's own id from its outgoing links before recording them, mirroring `_find_backlinks`, which already skips self-references. Genuine cross-note links are unaffected.

## [1.0.23] - 2026-06-20

### Fixed

- **Restoring the commit that deleted a note now returns a clear `INVALID_INPUT` error instead of a generic `INTERNAL_ERROR`.** `get_note_history` lists every commit that touched a note, including the "Delete note: ..." commit, and presents each as a restorable version. Restoring that delete commit could never succeed: the note's content is absent from the delete commit's tree, so the restore aborted and the tool reported `INTERNAL_ERROR` ("Failed to restore version <sha>"), which was misleading because the version id was valid and had been advertised by the history tool. `restore_note_version` now detects this case through a new `GitManager.is_note_deleted_at` helper, which recognizes a deletion commit structurally (the note's blob is absent from the commit but present in its first parent) rather than by matching the commit message, and returns `INVALID_INPUT` explaining that the version is a deletion and an earlier version should be restored instead. A genuinely unknown or malformed version id still returns `INTERNAL_ERROR`. No content is changed; this only improves the error.

## [1.0.22] - 2026-06-19

### Fixed

- **Tags read from a note file are now normalized to the same canonical form the write path uses, so a hand-edited or imported note stays matchable by tag filters.** The write path stores a tag as `lower().strip()` with spaces replaced by hyphens (`normalize_tag`), but `parse_note` only lowercased and stripped, omitting the space-to-hyphen step. A note file whose frontmatter contained a spaced tag (e.g. `My Tag`), from a manual edit, external tooling, or a `git restore` of older content, was parsed as `my tag` instead of the canonical `my-tag`. Tag filters (`list_notes(tags=...)`, `search_notes(tag:...)`/`tags=...`) all normalize the filter to `my-tag`, so the note silently failed to match, and `list_tags` reported a stray `my tag` entry. `parse_note` now normalizes through `normalize_tag` and drops empty tags, matching the write path.

## [1.0.21] - 2026-06-19

### Changed

- Bumped `vector-core` to `v1.2.8`. Pure dependency hygiene: v1.2.8 fixes `SparseVectorizer.extend_vocab` IDF recomputation and the `limit=0` semantics of two library list methods, plus two docstring corrections. mcp-notes does not exercise any of these paths (it never passes `limit=0` to the glossary store, and does not use the standalone `SparseVectorizer`), so no behavior of this server changes. This keeps the pin current with the shared library.

## [1.0.20] - 2026-06-19

### Fixed

- **`search_notes` no longer returns glossary entries and facts mixed in with note results.** Notes, glossary entries, and facts share a single Qdrant collection, distinguished by a `type` payload. `search_notes` runs the engine with the default `mode="both"` and no `type_filter`, but the semantic-query path only added a `type` restriction for `mode="note"` and `mode="chunk"`, never for `"both"`. With no type condition the query matched every type, so a semantic query could surface `[Glossary]` and `[Fact]` items among the notes (the dedicated `search_glossary` and `search_facts` tools exist for those). The default `mode="both"` case (no `type_filter`) now restricts results to `note` and `chunk` types, matching the scoping the no-query (filter-only) path already applies. An explicit `type_filter="all"` still returns all types unrestricted, and glossary and facts remain searchable through their own tools, which pass an explicit `type_filter`.

## [1.0.19] - 2026-06-15

### Fixed

- **`move_category` now records a category change as a git move, so a note is no longer left in version history at both its old and new paths.** Changing a note's category moves its file on disk (the category is the folder path), but `move_category` committed the change with a plain update that staged only the new path and never removed the old one. The committed tree ended up with the note duplicated at both the old and new category paths, and the working tree was left dirty with an unstaged deletion of the old path. Because a later `delete_note` only removes the note's current path, the stale duplicate survived deletion, and a subsequent `restore_note_version` could resurrect the note at the old category with its pre-move content. `move_category` now detects the path change and commits a git move that stages the removal of the old path, matching how single-note updates have always been committed.

## [1.0.18] - 2026-06-15

### Fixed

- **Category filters now match notes stored under a non-slug category instead of silently returning nothing.** Categories are slugified before being written to disk and into the search index (for example `"Work & Projects"` becomes `"work-projects"` and `"Finance"` becomes `"finance"`), but the filters compared the caller's raw input against the stored slug, so `list_notes(category="Finance")`, `search_notes(query="...", category="Finance")`, and the `category:Finance` query syntax all returned an empty result for a category that plainly contains notes. Each filter site now normalizes the category through the same `slugify_category_path()` transform used on write, the same way tag filters were fixed in 1.0.15. `move_category` normalizes its `old_path` and `new_path` too, so renaming a category by its human-readable name now finds and moves the notes rather than reporting zero updates.

## [1.0.17] - 2026-06-14

### Fixed

- **`query_facts(subject_type=..., object_type=...)` now matches fact types case-insensitively**, and **`add_fact`/`update_fact` reject an inverted validity range (`valid_from` after `valid_to`)**. Both come from bumping the shared `vector-core` library to v1.2.7. Fact types are stored exactly as given and `add_fact` passes them through unmodified, so a fact added with `subject_type="Person"` was previously invisible to `query_facts(subject_type="person")` while `find_connections`/`get_entity` (which normalize) still found it — the type filters now normalize consistently. An inverted validity interval, which silently made a fact unmatchable by any time-scoped query, is now rejected at creation/update with a clear `INVALID_INPUT` error instead of being stored.

## [1.0.16] - 2026-06-13

### Fixed

- **Semantic fact search now covers every fact, not just the 50 most recently modified.** Bumped the shared `vector-core` library to v1.2.6, which fixes `FactIndexer.index_all()` (and `_train_vocabulary()`) to index the complete fact corpus — both previously read facts via `FactStore.list_summaries()`, whose `limit` defaults to 50, so on a store with more than 50 facts the older ones were never embedded into Qdrant and were invisible to semantic fact search (`search_notes(type_filter="fact")`), and the sparse vocabulary was trained on only 50 facts. mcp-notes drives fact indexing (`add_fact`/`reindex_notes`), so this is user-reachable: after a reindex, all facts are searchable and the facts IDF is computed over the full corpus. v1.2.6 also makes incremental fact indexing register the vocabulary from the whole corpus (incremental runs had dropped the facts document count to the size of the batch), reads the corpus before any destructive delete, and skips individual unreadable/malformed facts while letting systemic DB errors fail loud.

## [1.0.15] - 2026-06-13

### Fixed

- **Tag filters passed explicitly to `search_notes(tags=[...])` are now normalized to their stored form, so a mixed-case or spaced tag matches instead of silently returning nothing.** Tags are persisted lowercased, stripped, and with spaces collapsed to hyphens, and the `tag:` query-string syntax already normalized to match — but the explicit `tags` parameter was passed straight through to the Qdrant filter, so `search_notes(query="...", tags=["Work"])` filtered on a `"Work"` that no note carries and returned an empty result set. Both paths now share a single `normalize_tag()` helper. `list_notes(tags=[...])` previously only lowercased (missing the strip / space-to-hyphen step) and is normalized the same way. An empty tag can no longer produce a match-nothing Qdrant condition.

## [1.0.14] - 2026-06-12

### Fixed

- **`find_connections` `source_type`/`target_type` filters are now case-insensitive (vector-core `1.2.5`); passing a type exactly as facts display it (e.g. `"Person"`) previously returned no paths.** The store's `entity_adjacency` rows are stored lowercased, but the filters compared the caller's raw input against them, so any mixed-case type silently matched nothing. mcp-notes passes `source_type`/`target_type` through to the store unmodified, so this was user-reachable from the `find_connections` tool. This was the runner-up item in #13, fixed upstream as vector-core#18.

### Changed

- Bumped the `vector-core` dependency to `v1.2.5`. Besides the `find_connections` fix above, `v1.2.5` also makes `VectorStore.get_metadata()` round-trip symmetrically with `set_metadata()`; mcp-notes does not read collection metadata, so that fix does not affect notes.

## [1.0.13] - 2026-06-12

### Fixed

- **`find_connections` no longer garbles the `entities` chain when a path traverses an edge backwards.** The underlying graph search is undirected, but the tool rebuilt the entity chain assuming every fact was walked subject→object, so paths like Alice→Carol over facts ("Bob", "manages", "Alice") and ("Carol", "mentors", "Bob") returned `entities=["Bob", "Alice"]` — missing the target and out of order. The chain is now rebuilt direction-aware, walking from the requested source entity and taking the far side of each fact (case-insensitively, matching the search), so the same query returns `["Alice", "Bob", "Carol"]`.

- **`get_note_history` now returns history for deleted notes instead of silently returning `[]`.** After deletion the note's path is no longer known, and the git layer fell back to a legacy flat path that never matches the current nested layout, so the only history-discovery tool came up empty — even though `delete_note` explicitly promises recoverability from git history. The fallback now searches git history for the path the note last existed at (the same UUID-based tree search version restore relies on), so create→delete→`get_note_history` returns the pre-deletion commits. `restore_note_version` was also wired up for the deleted-note case: it restores the file to its last-known path (instead of a legacy flat path) and refreshes the note store's UUID index afterwards, so the restored note is immediately readable again — deleted notes are recoverable end to end.

- **`rename_tag` onto a tag the note already has no longer writes duplicate tags.** Renaming "foo" to "bar" on a note tagged `[foo, bar]` persisted `tags: [bar, bar]` to frontmatter and inflated `list_tags` counts. `rename_tag` now dedupes like its sibling `merge_tags`: the note ends up with exactly one "bar", with the remaining tag order preserved.

## [1.0.12] - 2026-06-12

### Fixed

- **Blank `subject_type` / `object_type` are rejected with `INVALID_INPUT`.** `add_fact` and `add_facts_batch` preflighted `subject`/`predicate`/`object` and `confidence` at the tool layer, but not the type fields — a whitespace-only `subject_type` or `object_type` was silently stored as garbage. After the vector-core `v1.2.4` bump (which makes `FactStore.create()` raise `ValueError` on blank type fields), the failure mode would have shifted from silent garbage to a raw `ValueError`: an unfriendly generic tool error in `add_fact`, and worse in `add_facts_batch`, where `store.create` is wrapped in `try/except DuplicateFactError` only, so the `ValueError` aborted the entire batch mid-way (earlier items committed, later items never processed). Both tools now validate the effective `subject_type`/`object_type` alongside the existing entity-name checks and return the structured `invalid_input` error dict; in the batch case the bad item lands in the per-item `errors` list and the remaining items are still processed.

### Changed

- Bumped the `vector-core` dependency to `v1.2.4`. `FactStore.create()` and `update()` now validate subject/predicate/object, the type fields, and the `confidence` range (0.0-1.0) before any database access, raising `ValueError` on bad input. This is defense-in-depth beneath mcp-notes' tool-layer preflight: with the fix above, no user-reachable path hands the store a blank field, but the store-level validation guards any future code path that skips the preflight.

## [1.0.11] - 2026-06-12

### Fixed

- **Case-only renames and alias-promoting renames of glossary terms no longer fail.** Bumped the `vector-core` dependency to `v1.2.3`, which fixes a bug in `GlossaryStore.update()`: the term-uniqueness check did not exclude the entry being updated, so renaming a term to a different casing of itself (e.g. `"USAF"` → `"Usaf"`) or to one of the entry's own aliases incorrectly raised `TermExistsError`. This bug was reachable through `update_glossary_entry` — mcp-notes' tool-layer preflight validation (added in `1.0.9`) self-excludes the current entry for *alias* collision checks, but the *term* path is validated by the store itself, so these renames were impossible through mcp-notes until now.

## [1.0.10] - 2026-06-12

### Changed

- Bumped the `vector-core` dependency to `v1.2.2`.
- **Defense-in-depth for glossary alias validation.** vector-core `v1.2.2` makes `GlossaryStore.create()` and `update()` validate aliases (cross-entry collisions and case-normalized intra-list duplicates) *before* any row is written, raising `TermExistsError` with the store left fully unchanged, plus a rollback-on-error backstop. mcp-notes' glossary tools call `GlossaryStore` directly and already preflight these checks in their own tool layer (since `1.0.9`), so no user-reachable bug is fixed here — the store-level validation guards against races between the tool-layer preflight and the store mutation, and against any future code path that hits the store without that preflight.

## [1.0.9] - 2026-06-11

### Fixed

- **Blank or duplicate glossary input is rejected with `INVALID_INPUT`.** `add_glossary_entry` accepted whitespace-only `term`/`expansion`/`definition` and stored junk entries; `update_glossary_entry` likewise accepted blank values. Alias lists that collide after normalization (e.g. `["api", " api "]` or `["API", "api"]`) crashed on the database's UNIQUE constraint — on update, after the old aliases were already deleted. All of these now fail fast with a clear error before anything is written, and accepted values are stripped of surrounding whitespace. A blank `domain` is treated as "no domain" and the documented `""`-clears-domain behavior on update now stores a real NULL instead of an empty string.
- **Corrected the 1.0.8 release notes**, which claimed this validation arrived with vector-core v1.2.1. That release added it to vector-core's shared `GlossaryToolHelper`, but mcp-notes' glossary tools call the `GlossaryStore` directly and never gained it; this release implements the validation in mcp-notes' own tool layer.

## [1.0.8] - 2026-06-11

### Changed

- Bumped the `vector-core` dependency to `v1.2.1`.

### Fixed

Inherited from `vector-core` `v1.2.1`:

- **Fact query and list results are ordered most-recently-modified-first again.** `FactStore` batch reads dropped the `ORDER BY modified DESC` ordering, so `query_facts`, `list_facts`, and related tools returned facts in arbitrary order.
- **Glossary alias-only updates no longer leave a stale change-detection hash.** `GlossaryStore.update()` kept the old `entry_hash` when only aliases changed, so subsequent change detection could miss or misreport the update.

## [1.0.7] - 2026-05-31

### Fixed

- **`revalidate_fact_sources` no longer resets every fact source when called with no arguments.** With neither `source_id` nor `source_type`, it issued an unfiltered `UPDATE` that flipped *all* modified/deleted sources back to `active`, silently wiping the integrity-tracking state the tool exists to manage. It now fails fast with `INVALID_INPUT`, requiring at least one filter.
- **`add_fact`, `update_fact`, and `add_facts_batch` now reject out-of-range `confidence`.** The value was passed straight through with no bounds check despite the documented `0.0–1.0` range, so a value like `42.0` was stored and then corrupted `min_confidence` filtering. Out-of-range (or non-numeric, in the batch path) values now return a clear `INVALID_INPUT` error (per-item in the batch). A `None` confidence on `update_fact` still means "unchanged."
- **`rename_tag` and `merge_tags` now match a space-containing source tag.** Tags are stored normalized (lowercased, spaces → hyphens), but these tools normalized the *source* tag with only `lower().strip()`, so `rename_tag(old_tag="my tag", ...)` never matched the stored `my-tag` and silently reported `0` updates. The source tag is now normalized the same way it is stored.

## [1.0.6] - 2026-05-30

### Fixed

- **Orphaned chunks are now actually pruned when a note is re-indexed to fewer chunks.** `_delete_orphan_chunks` called `QdrantStorage.delete_points(...)`, which did not exist in `vector-core` — the resulting `AttributeError` was swallowed by the best-effort `except`, so a note that shrank from N to M chunks left its chunks `M..N-1` behind as stale, still-searchable results. `vector-core` `v1.2.0` adds `delete_points`, and the bump makes the existing cleanup path work. Additionally, the bulk `index_all` incremental path now prunes orphans after each re-index (previously only the single-note `update_note` path did), so a note edited outside the server and picked up by startup/auto-index is cleaned up too. Covered by new regression tests (including a `spec`-checked mock that fails if the method ever disappears again).
- **`index_all` no longer reports success it didn't achieve.** It hard-coded `indexed_notes = total_notes` and `index_healthy = True` even when notes raised during indexing, so `reindex_notes` and startup logs always claimed a perfect index. It now reports the count actually indexed (already-current notes plus this run's successes) and marks the index unhealthy when any note that needed indexing failed.

### Changed

- Bumped the `vector-core` dependency to `v1.2.0` (adds `QdrantStorage.delete_points`).

## [1.0.5] - 2026-05-30

### Fixed

- **`list_notes` now rejects an unsupported `sort_by`** instead of silently returning unsorted results. An invalid value (e.g. `sort_by="date"`) previously matched none of the sort branches and left the results in arbitrary order; it now returns a clear `invalid_input` error listing the valid fields (`modified`, `created`, `title`), matching how `list_documents` validates its enum filters in `mcp-docs`.
- **`get_facts_with_stale_sources` now rejects an unsupported `status`** instead of silently returning an empty list. An invalid value (e.g. `status="active"`) matched neither the `deleted` nor `modified` branch and produced no facts with no explanation; it now returns a clear `invalid_input` error listing the valid values (`deleted`, `modified`, `all`).

## [1.0.4] - 2026-05-30

### Changed

- Bumped the `vector-core` dependency to `v1.1.0`, which adds nested ignore-file support to `FileDiscovery`.

## [1.0.3] - 2026-05-27

### Fixed

- Aligned the runtime package `__version__` constant, project metadata, lockfile package entry, and version regression test.
- Bumped the `vector-core` dependency to `v1.0.5`, where `vector_core.__version__` matches package metadata.

## [1.0.2] - 2026-05-25

### Changed

- Bumped `vector-core` dependency to the reachable `v1.0.4` tag, aligning with corrected Vector Core release metadata.

## [1.0.1] - 2026-05-23

### Changed

- Tagged the first reproducible consumer release after pinning `vector-core` to `v1.0.3`.

## [1.0.0] - 2026-03-20

Initial public release.

### Features

- **38 MCP tools** for note CRUD, search, tagging, linking, glossary, and fact management
- **7 MCP resources** for browsable note and category metadata
- **Markdown notes** with YAML frontmatter, stored as flat files with git version control
- **Hybrid vector search** with dense embeddings + TF-IDF sparse vectors (RRF fusion)
- **Structured fact store** with source tracking, confidence levels, and staleness detection
- **Glossary system** for domain-specific term definitions with vector-indexed search
- **Tag management** with rename, merge, and search operations
- **Note linking** with bidirectional relationship tracking
- **Category organization** with move and rename support
- **Git-backed versioning** with automatic commits and history browsing
- **Incremental indexing** — only re-indexes modified notes
- **POSIX file locking** for safe multi-process access (Linux/macOS)
