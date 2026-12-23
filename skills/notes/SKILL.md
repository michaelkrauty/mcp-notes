---
name: notes
description: Search and maintain Markdown notes, a glossary and a fact graph. Use to recall decisions, find notes, look up terms or check the sources of facts.
---

# notes

```bash
notes release plan -t work -n 5       # search; also --similar ID
notes ls -c work --sort title
notes show ID --links --history
notes new "Title" -F draft.md -t work
notes edit ID --title "New" -t done
notes restore ID VERSION
notes tags rename old new             # preview; --apply writes
notes cat mv old/path new/path        # same
notes gloss public interface          # --exact for a term
notes gloss set API "Expansion" "Definition"
notes facts --subject Project         # or QUERY, --entity, --from A --to B
notes facts add Project uses Library --source-type note --source-id ID
notes facts verify                    # stale sources
notes status                          # health, embedding setup
notes index                           # after external edits
```

- IDs are UUIDs. Use `--json` for scripts and `--` before words that are command names.
- `edit` replaces only what you supply. Metadata-only edits ignore stdin unless you pass `-F -`.
- `rm` deletes immediately. Run `notes <cmd> --help` for more.
