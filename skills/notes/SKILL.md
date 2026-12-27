---
name: notes
description: Search and maintain Markdown notes, a glossary and a fact graph. Use to recall decisions, find notes, look up terms or check the sources of facts.
---

# notes

```bash
notes release plan -t work -n 5       # search; also --similar NOTE
notes ls -c work --sort title
notes show NOTE... --links --history
notes new "Title" -F draft.md -t work
notes edit NOTE --title "New" -t done
notes restore NOTE VERSION            # commit SHA from show --history
notes tags rename old new             # preview; --apply writes
notes cat mv old/path new/path        # same
notes gloss public interface          # --exact for a term; gloss ls lists entries
notes gloss set API "Expansion" "Definition"
notes facts --subject Project         # or QUERY, --entity, --from A --to B; also facts ls
notes facts add Project uses Library --source-type note --source-id ID
notes facts verify                    # stale sources
notes status                          # health, embedding setup
notes index                           # after external edits
```

- `NOTE` is a UUID or file path. Use `--` before words that are command names.
- If you plan to read the notes, `notes QUERY --files -n 3` returns up to three distinct paths without excerpts. `ls` also accepts `--files`.
- Date bounds intersect: `--after` includes the date, `--before` excludes it.
- Search text can hold filters: `tag:`, `-tag:`, `category:`, `title:`, `after:` and `before:`. Quote spaces: `notes 'draft title:"release plan"'`. A category includes its children.
- A hand-written file is a note only as `*.md` below `DIR/notes/`, with `id` (a UUID), `title`, `created` and `modified` in its YAML frontmatter. `notes index` lists the files it leaves out.
- `--dir DIR` selects a notes directory. Run `notes --dir DIR index` after editing its files outside the CLI.
- With `--json`, lists are in `results` and failures in `error`.
- `edit` replaces only what you supply. Metadata-only edits ignore stdin unless you pass `-F -`.
- `rm NOTE...` deletes immediately. Run `notes <cmd> --help` for more.
