PIXI_CHECK := $(shell command -v pixi 2> /dev/null)
# When pixi is missing, load site.local.yaml / PIXI_SSM (no absolute default).
PIXI_CMD := $(if $(PIXI_CHECK),pixi,. ./scripts/site_env.sh && : "$${PIXI_SSM:?set PIXI_SSM or pixi_ssm in site.local.yaml}" && . r.load.dot "$${PIXI_SSM}" && pixi)

.PHONY: test conda-build conda-test conda-test-all test-publish test-publish-build index-channel clean help

test:
	@echo "********* Running test target *********"
	$(PIXI_CMD) run -e dev test

conda-build:
	@echo "********* Running conda-build target *********"
	$(PIXI_CMD) install -e packaging
	$(PIXI_CMD) run -e packaging conda-build

conda-test:
	@echo "********* Running conda-test target *********"
	AETHER_PYTHON_VERSIONS="$${AETHER_PYTHON_VERSIONS:-3.12 3.13 3.14}" $(PIXI_CMD) run -e packaging conda-test

conda-test-all:
	@echo "********* Running conda-test for all Python variants *********"
	AETHER_PYTHON_VERSIONS="3.12 3.13 3.14" $(PIXI_CMD) run -e packaging conda-test

# Install from institutional prod channel and run unit suite (not site7/georef).
test-publish:
	@echo "********* test-publish from prod channel *********"
	AETHER_TEST_PUBLISH_SOURCE=prod $(PIXI_CMD) run -e packaging test-publish

# Dress rehearsal: install from build/channel (no prod write).
test-publish-build:
	@echo "********* test-publish dress rehearsal from build/channel *********"
	AETHER_TEST_PUBLISH_SOURCE=build $(PIXI_CMD) run -e packaging test-publish

index-channel:
	@echo "********* Reindexing build/channel *********"
	$(PIXI_CMD) run -e packaging index-channel

clean:
	@if [ -n "$$CI" ]; then \
		echo "CI mode: remove local build dirs only"; \
		rm -rf .pixi .pixi-home .cache build dist; \
	else \
		$(PIXI_CMD) clean; \
		rm -rf build dist conda-recipe/recipe.yaml; \
	fi

help:
	@echo "Available targets:"
	@echo "  test: Run tests (editable development environment)"
	@echo "  conda-build: Build aether conda matrix -> build/channel"
	@echo "  conda-test: Test built .conda with unit tests (not site7/georef)"
	@echo "  conda-test-all: conda-test for Python 3.12-3.14"
	@echo "  test-publish: Install from prod channel + run unit tests"
	@echo "  test-publish-build: Same gate against local build/channel (pre-publish)"
	@echo "  index-channel: Reindex build/channel repodata"
	@echo "  clean: Clean up build artifacts"
	@echo "  help: Show this help message"
	@echo ""
	@echo "Publishing is handled by GitLab CI (CMDS/ci-components/conda-publish@v1.1.0)."
	@echo "Packaging details: see docs/packaging.md / PACKAGING.md"
	@echo "Site roots: copy site.local.yaml.example -> site.local.yaml (gitignored)"
