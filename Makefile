# Copyright 2026 Marc-Antoine Ruel. All rights reserved.
# Use of this source code is governed under the Apache License, Version 2.0
# that can be found in the LICENSE file.

# Build, test, lint, and format the repository.

.DEFAULT_GOAL := help
.PHONY: help custom-gcl fix verify build test test-race smoke git-hooks

export PYTHONDONTWRITEBYTECODE := 1

# The custom-gcl binary is not byte-reproducible (golangci-lint custom builds
# in a random temp directory and stamps VCS metadata), so staleness is tracked
# by hashing the build inputs instead of comparing mtimes: the plugin config
# plus the pinned golangci-lint version and the Go toolchain. A branch switch
# that recreates .custom-gcl.yml with a fresh timestamp must not trigger a
# rebuild; a version or config change must.
custom-gcl:
	@version=$$(go list -m -f '{{.Version}}' github.com/golangci/golangci-lint/v2) || exit 1; \
	want=$$({ sha256sum .custom-gcl.yml | cut -d" " -f1; echo "$$version"; go env GOVERSION; } | sha256sum | cut -d" " -f1); \
	if [ -x custom-gcl ] && [ "$$want" = "$$(cat .custom-gcl.sha 2>/dev/null)" ]; then exit 0; fi; \
	echo 'Building custom-gcl with the shared project linter plugins (one-off; runs when the config, golangci-lint version, or Go toolchain changes)...'; \
	go tool golangci-lint custom --version "$$version" && echo "$$want" > .custom-gcl.sha

# The one static gate. The gofmt and goimports formatters are checked by
# custom-gcl run itself (formatters section of .golangci.yml) with its warm
# analysis cache; a separate `go tool golangci-lint fmt --diff` pass would re-typecheck
# the whole tree without that cache. Caveat: when another linter fails on the
# same file, run reports the lint error only, so a formatting problem there
# surfaces on the next verify after the lint fix. fix applies the formatters
# through `go tool golangci-lint fmt`.
verify: custom-gcl
	@go tool release check
	@go mod tidy -diff
	@go run github.com/rhysd/actionlint/cmd/actionlint@v1.7.12
	@./custom-gcl run --show-stats=false ./...
	@uv run --locked ruff format --check --quiet .
	@uv run --locked ruff check --quiet .
	@files=$$(git ls-files '*.sh' 'scripts/hooks/*'); [ -z "$$files" ] || go tool shfmt -d $$files
	@files=$$(git ls-files '*.sh' 'scripts/hooks/*'); [ -z "$$files" ] || shellcheck $$files
	@# addlicense does not honor .gitignore; exclude model caches and Python environments.
	@go tool addlicense -ignore '.venv/**' -ignore '.ruff_cache/**' -ignore 'cache/**' -ignore 'venv/**' -ignore 'venv-test/**' -check .
	@uv run --locked python scripts/lint_binaries.py
	@uv run --locked python scripts/update_agents_file_index.py --check

# Order matters: the index refresh runs last so it matches the fixed tree.
fix: custom-gcl
	@go mod tidy
	@./custom-gcl run --show-stats=false ./... --fix
	@go tool golangci-lint fmt
	@uv run --locked ruff check --quiet --fix .
	@uv run --locked ruff format . >/dev/null
	@files=$$(git ls-files '*.sh' 'scripts/hooks/*'); [ -z "$$files" ] || go tool shfmt -w $$files
	@uv run --locked python scripts/update_agents_file_index.py

build:
	@go build ./...

# Default tests are offline; models and Python model packages are not required.
test:
	@go test ./...
	@python3 -m unittest discover -s tests

test-race:
	@go test -race ./...

smoke:
	@GENAIPY_MODEL_SMOKE=1 go test -run '^TestModelSmoke$$' -timeout 20m -v .

git-hooks:
	@./scripts/install-git-hooks.sh

help:
	@echo 'genaipy - Python backends for genai'
	@echo ''
	@echo 'Available targets:'
	@printf '  %-14s - %s\n' 'make fix' 'Apply every autofix, then refresh the file index'
	@printf '  %-14s - %s\n' 'make verify' 'Static gate: release, gofmt, ruff, shfmt, shellcheck, licenses, binaries, docs'
	@printf '  %-14s - %s\n' 'make build' 'Build all Go packages'
	@printf '  %-14s - %s\n' 'make test' 'Run offline Go and Python unit tests'
	@printf '  %-14s - %s\n' 'make test-race' 'Run offline Go tests with the race detector'
	@printf '  %-14s - %s\n' 'make smoke' 'Install dependencies and download a real model (explicit opt-in)'
	@printf '  %-14s - %s\n' 'make git-hooks' 'Install git hooks'
