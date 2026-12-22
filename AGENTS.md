# Working in genaipy

- Run `make fix`, `make verify`, `make build`, `go vet ./...`, `make test`, and
  `make test-race` before handing off changes.
- Default tests must remain deterministic and offline: they replay the
  recordings under each package's `testdata` (`internal/recordtest`). Test
  process ownership, HTTP protocols, cancellation, and failures with fakes,
  without installing model packages.
- `RECORD=failure_only go test -p 1 ./<package>` records missing recordings and
  re-records those of failing tests; `RECORD=all` records every one again. Both
  install Python dependencies, download engines and models, and run the real
  servers. **Never use `RECORD=all` to refresh existing recordings**: ask the
  user first, delete the specific recordings, and use `RECORD=failure_only`.
- Keep Python runtime scripts and their embedded Go copies consistent by editing
  the source scripts. Never edit files materialized in a runtime cache.
- Dependency versions are owner-managed; do not silently roll them.
- `.editorconfig` is the source of truth for indentation and width.

## Release notes

When a change affects users or API consumers, update the affected in-repo docs and record
the outcome and any upgrade steps in [RELEASE_NOTES.md](RELEASE_NOTES.md) in the same change.

## Git Hooks

Run `scripts/install-git-hooks.sh` after cloning or whenever Git hooks need to be restored. The hooks reject
dirty worktrees, unexpected binary files, stale `AGENTS.md` indexes, unformatted staged Go files, incomplete
or co-authored commit messages, WIP commits, non-checked-out pushes, and multi-commit pushes to `main`;
pre-push then runs `make verify`.

## Python tools

Run Python tools and repository scripts with `uv run --locked`.
Run `uv lock` after changing Python dependencies.

## File index

[AGENTS_INDEX.md](AGENTS_INDEX.md) maps source files to their topics; nested
`AGENTS_INDEX.md` files cover large subdirectories. Read it to choose which files to open
before you list directories or search the repository.
