build:
	@cargo build --workspace

setup-mlx-0325:
	@if [ ! -d vendors/mlx-rs ]; then \
		mkdir -p vendors && \
		git clone --depth 1 https://github.com/oxiglade/mlx-rs.git vendors/mlx-rs && \
		git -C vendors/mlx-rs submodule update --init --depth 1 mlx-sys/src/mlx-c && \
		git -C vendors/mlx-rs/mlx-sys/src/mlx-c fetch --depth 1 origin main && \
		git -C vendors/mlx-rs/mlx-sys/src/mlx-c checkout 663004b70284 && \
		git -C vendors/mlx-rs apply $(CURDIR)/patches/mlx-rs-0.32.5.patch; \
	fi

doctor:
	@cargo run --release -p lipsync-rs-cli -- doctor

check:
	@cargo check --workspace --all-targets --all-features

fmt:
	@cargo +nightly fmt --all

lint:
	@cargo +nightly fmt --all -- --check
	@cargo clippy --workspace --all-targets --all-features -- -D warnings

test:
	@cargo nextest run --workspace --all-features
	@cargo test --workspace --all-features --doc

audit:
	@cargo audit
	@cargo deny check

ci: lint test audit

doc-backend:
	@if command -v clade >/dev/null 2>&1 && clade auth status --json 2>/dev/null | grep -q '"origin"'; then \
		echo clade; \
	elif command -v clade >/dev/null 2>&1; then \
		echo "clade is installed but not logged in: run 'clade login' (or 'clade doctor')" >&2; \
		exit 1; \
	else \
		echo local; \
	fi

check-agent-sync:
	@cmp -s CLAUDE.md AGENTS.md || { \
		echo "AGENTS.md must stay in sync with CLAUDE.md"; \
		echo "Update both files with the same shared project instructions."; \
		exit 1; \
	}
	@tmp_dir=$$(mktemp -d); \
	trap 'rm -rf "$$tmp_dir"' EXIT; \
	cp -R .claude/skills "$$tmp_dir/expected-skills"; \
	find "$$tmp_dir/expected-skills" -name SKILL.md -exec perl -0pi -e 's/CLAUDE\.md/AGENTS.md/g; s/Claude/Codex/g; s/claude/codex/g' {} +; \
	diff -ru --exclude agents "$$tmp_dir/expected-skills" .agents/skills || { \
		echo "Codex skills must stay in sync with Claude skills after Claude-to-Codex renaming."; \
		echo "Update .claude/skills first, then mirror the shared content into .agents/skills."; \
		exit 1; \
	}

VERSION := $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n 1)
RELEASE_TAG := v$(VERSION)
RELEASE_PKG := lipsync-$(RELEASE_TAG)-aarch64-apple-darwin
SIGN_IDENTITY ?= Developer ID Application: Tian Chen (P5YL2MWHJ8)

studio:
	@cargo run --release --bin lipsync -- studio

package-macos:
	@cargo build --release --locked --bin lipsync
	@BIN_PATH=$$(cargo metadata --format-version=1 --no-deps | python3 -c "import json,sys,os; print(os.path.join(json.load(sys.stdin)['target_directory'], 'release', 'lipsync'))"); \
	METALLIB_PATH=$$(strings "$$BIN_PATH" | grep -oE '/[^"'\''[:space:]]+mlx\.metallib' | head -n 1); \
	if [ -z "$$METALLIB_PATH" ] || [ ! -f "$$METALLIB_PATH" ]; then \
		METALLIB_PATH=$$(find "$$(dirname "$$BIN_PATH")/build" -name "mlx.metallib" 2>/dev/null | head -n 1); \
	fi; \
	if [ -z "$$METALLIB_PATH" ] || [ ! -f "$$METALLIB_PATH" ]; then \
		echo "error: could not locate mlx.metallib for $$BIN_PATH" >&2; exit 1; \
	fi; \
	rm -rf "dist/$(RELEASE_PKG)" "dist/$(RELEASE_PKG).tar.gz" "dist/$(RELEASE_PKG).tar.gz.sha256"; \
	mkdir -p "dist/$(RELEASE_PKG)"; \
	cp "$$BIN_PATH" "dist/$(RELEASE_PKG)/lipsync"; \
	cp "$$METALLIB_PATH" "dist/$(RELEASE_PKG)/mlx.metallib"; \
	cp LICENSE.md README.md "dist/$(RELEASE_PKG)/"; \
	chmod +x "dist/$(RELEASE_PKG)/lipsync"; \
	if [ -n "$(SIGN_IDENTITY)" ]; then \
		echo "Signing dist/$(RELEASE_PKG)/lipsync with: $(SIGN_IDENTITY)"; \
		codesign --force --options runtime --timestamp --sign "$(SIGN_IDENTITY)" "dist/$(RELEASE_PKG)/lipsync"; \
		codesign --verify --deep --strict --verbose=2 "dist/$(RELEASE_PKG)/lipsync"; \
	fi; \
	(cd dist && COPYFILE_DISABLE=1 tar -czf "$(RELEASE_PKG).tar.gz" "$(RELEASE_PKG)" && shasum -a 256 "$(RELEASE_PKG).tar.gz" > "$(RELEASE_PKG).tar.gz.sha256"); \
	ls -lh "dist/$(RELEASE_PKG)/lipsync" "dist/$(RELEASE_PKG)/mlx.metallib" "dist/$(RELEASE_PKG).tar.gz" "dist/$(RELEASE_PKG).tar.gz.sha256"

publish-release: package-macos
	@git diff --quiet || { echo "Working tree is dirty; commit changes before publishing a release." >&2; exit 1; }
	@git rev-parse "$(RELEASE_TAG)" >/dev/null 2>&1 && { echo "Tag $(RELEASE_TAG) already exists; bump version first." >&2; exit 1; } || true
	@git tag -a "$(RELEASE_TAG)" -m "Release $(RELEASE_TAG)"
	@git push origin "$(RELEASE_TAG)"
	@gh release create "$(RELEASE_TAG)" \
		"dist/$(RELEASE_PKG).tar.gz" \
		"dist/$(RELEASE_PKG).tar.gz.sha256" \
		"docs/install.sh" \
		--title "$(RELEASE_TAG)" \
		--generate-notes
	@gh api "repos/tyrchen/lipsync-rs/releases?per_page=10" > docs/releases.json
	@echo "Published $(RELEASE_TAG) and refreshed docs/releases.json"

release:
	@cargo release tag --execute
	@git cliff -o CHANGELOG.md
	@git commit -a -n -m "Update CHANGELOG.md" || true
	@git push origin master
	@cargo release push --execute

update-submodule:
	@git submodule update --init --recursive --remote

.PHONY: build check fmt lint test audit ci doc-backend check-agent-sync studio package-macos publish-release release update-submodule
