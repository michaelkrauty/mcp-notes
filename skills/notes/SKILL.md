---
name: notes
description: Search and maintain Markdown notes, a glossary, and a fact graph from the shell. Use when recalling a decision, finding related notes, looking up a term, or checking the sources for a fact.
---

# notes

Start with `notes QUERY --json`. Search combines keywords and semantic similarity. Read a result with `notes show NOTE_ID` before editing it. IDs are UUIDs, not titles or file paths. Use `notes ls` for a listing without a search query.

## Notes

```bash
notes meeting notes -t planning -n 5          # unquoted words form one query
notes search "release plan" -c work --after 2026-01-01
notes ls -t planning --sort title
notes show NOTE_ID --links --history -n 5
notes similar NOTE_ID -n 3
notes new "Draft" -F draft.md -c work -t planning
printf '%s\n' 'Updated text' | notes edit NOTE_ID -F -
notes edit NOTE_ID --title "Plan" --clear-tags --clear-category
notes restore NOTE_ID VERSION_ID             # git commit SHA from history
notes rm NOTE_ID                             # deletes immediately
```

Use `--content TEXT`, `-F FILE`, or stdin for the Markdown body. Editing replaces only the supplied fields. Metadata-only edits ignore stdin. To pipe a new body while changing metadata, use `notes edit NOTE_ID -t reviewed -F -`. Use `[[uuid]]` in the body to link notes. Repeat `-t` for multiple tags. Search also accepts `tag:`, `-tag:` (exclude), `category:`, `title:`, `after:` and `before:` filters. Use `notes -- status` to search for a command name.

## Organization

`notes tags`, `notes cat`, `notes gloss`, and `notes facts` default to `ls`. The following three bulk commands **only preview** affected titles and IDs. Review them, then repeat the command with `--apply` to write changes.

```bash
notes tags rename draft review
notes tags merge draft todo --into pending
notes cat mv work/plans work/archive
```

## Glossary and facts

```bash
notes gloss lookup API
notes gloss search "public interface"
notes gloss add API "Application Programming Interface" "A software interface" --domain software
notes gloss update API --clear-domain --clear-aliases
notes facts add Project uses Library --source-type note --source-id NOTE_ID
notes facts query --subject Project --predicate uses
notes facts entity Project
notes facts search "project dependencies"
notes facts connections Project --target-entity Library
notes facts neighbors Library
notes facts add-batch facts.json              # or - for stdin
notes integrity stale --status modified
notes integrity check FACT_ID
notes integrity stats
```

Batch input is a JSON array of objects with `subject`, `predicate`, and `object`. Rows commit independently. Check errors before retrying. Only use `notes integrity revalidate --source-id ID` after verifying the source. Run `notes GROUP COMMAND --help` for more options.

## Reports and indexing

- `notes report index|recent|orphans|broken-links|parse-errors|tags|categories` reads a note report.
- `notes status` shows note health and embedding configuration. `notes index` updates the index after external edits. Use `--force` for a full rebuild. `notes facts index` indexes facts.
- `notes mcp` starts the same stdio server as `mcp-notes`.

## Output contract

- Global flags work before or after the command. `--dir PATH` overrides `NOTES_DIR` for note files, not the shared glossary or fact databases.
- `--json` emits a single JSON value on stdout. Zero hits return `[]`. Search results include `note.id`, `note.title`, `score` and `degraded`. A degraded search used keywords only.
- Diagnostics go to stderr. `-q` suppresses informational messages, `-v` increases verbosity, and `--no-color` disables color.
- Exit status: `0` success, `1` runtime or backend failure, `2` invalid usage or input, `130` interrupted. On failure stdout is empty.
