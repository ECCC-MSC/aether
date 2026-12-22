PIXI_CHECK := $(shell command -v pixi 2> /dev/null)
# When pixi is missing, load site.local.yaml / PIXI_SSM (no absolute default).
PIXI_CMD := $(if $(PIXI_CHECK),pixi,. ./scripts/site_env.sh && : "$${PIXI_SSM:?set PIXI_SSM or pixi_ssm in site.local.yaml}" && . r.load.dot "$${PIXI_SSM}" && pixi)

.PHONY: test conda-build conda-test conda-test-all test-publish test-publish-build publish publish-ssh publish-fortiers index-channel ssm-package ssm-deploy clean help

test:
	@echo "********* Running test target *********"
	$(PIXI_CMD) run test

conda-build:
	@echo "********* Running conda-build target *********"
	$(PIXI_CMD) install -e packaging
	$(PIXI_CMD) run -e packaging conda-build

conda-test:
	@echo "********* Running conda-test target *********"
	AETHER_PYTHON_VERSIONS="$${AETHER_PYTHON_VERSIONS:-3.12 3.13}" $(PIXI_CMD) run -e packaging conda-test

conda-test-all:
	@echo "********* Running conda-test for all Python variants *********"
	AETHER_PYTHON_VERSIONS="3.12 3.13" $(PIXI_CMD) run -e packaging conda-test

# Install from institutional prod channel and run unit suite (not site7/georef).
test-publish:
	@echo "********* test-publish from prod channel *********"
	AETHER_TEST_PUBLISH_SOURCE=prod $(PIXI_CMD) run -e packaging test-publish

# Dress rehearsal: install from build/channel (no prod write).
test-publish-build:
	@echo "********* test-publish dress rehearsal from build/channel *********"
	AETHER_TEST_PUBLISH_SOURCE=build $(PIXI_CMD) run -e packaging test-publish

publish:
	@echo "********* Publishing aether to prod channel + fortiers (if ANACONDA_API_KEY set) *********"
	$(PIXI_CMD) run -e packaging publish

# Preferred local path when the maintainer lacks direct channel write access.
publish-ssh:
	@echo "********* Publishing aether via SSH (AETHER_PUBLISH_SSH_TARGET) *********"
	$(PIXI_CMD) run -e packaging publish-ssh

publish-fortiers:
	@echo "********* Uploading build/channel to anaconda.org/fortiers *********"
	$(PIXI_CMD) run -e packaging publish-fortiers

index-channel:
	@echo "********* Reindexing build/channel *********"
	$(PIXI_CMD) run -e packaging index-channel

ssm-package:
	@echo "********* Building aether SSM package *********"
	$(PIXI_CMD) install -e packaging
	$(PIXI_CMD) run -e packaging python ssm/make_ssm_package.py

ssm-deploy:
	@echo "********* Deploying aether SSM package (no bundle) *********"
	$(PIXI_CMD) install -e packaging
	$(PIXI_CMD) run -e packaging python ssm/deploy_ssm_package.py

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
	@echo "  conda-test-all: conda-test for Python 3.12-3.13"
	@echo "  test-publish: Install from prod channel + run unit tests"
	@echo "  test-publish-build: Same gate against local build/channel (pre-publish)"
	@echo "  publish: Direct prod write (needs channel group; CI/maintainer)"
	@echo "  publish-ssh: Prod write via SSH (set AETHER_PUBLISH_SSH_TARGET)"
	@echo "  publish-fortiers: Upload build/channel to fortiers only"
	@echo "  index-channel: Reindex build/channel repodata"
	@echo "  ssm-package: Build hatch wheel into /tmp/$$USER/aether_*_all.ssm"
	@echo "  ssm-deploy: Build + deploy SSM (set SSM_DEPLOY_SSH_TARGET)"
	@echo "  clean: Clean up build artifacts"
	@echo "  help: Show this help message"
	@echo ""
	@echo "Packaging details: see docs/packaging.md / PACKAGING.md"
	@echo "Site roots: copy site.local.yaml.example -> site.local.yaml (gitignored)"
