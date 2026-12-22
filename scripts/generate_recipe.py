#!/usr/bin/env python3
"""Generate conda-recipe/recipe.yaml from pyproject.toml + hatch version."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from jinja2 import Environment, FileSystemLoader

ROOT = Path(__file__).parent.parent
PYPROJECT_PATH = ROOT / "pyproject.toml"
RECIPE_TEMPLATE_PATH = ROOT / "conda-recipe"
RECIPE_TEMPLATE_NAME = "recipe.yaml.jinja"
OUTPUT_RECIPE_PATH = ROOT / "conda-recipe/recipe.yaml"

with open(PYPROJECT_PATH, "rb") as f:
    pyproject_data = tomllib.load(f)

project_data = pyproject_data["project"]

result = subprocess.run(
    [sys.executable, "-m", "hatch", "version"],
    capture_output=True,
    text=True,
    check=True,
)
version = result.stdout.strip()


def conda_build_number(version_str: str) -> int:
    """Derive conda recipe build number from hatch / calver versions."""
    parts = version_str.split(".")
    for idx in (2, 1):
        if len(parts) > idx:
            match = re.match(r"^(\d+)", parts[idx])
            if match:
                return int(match.group(1))
    return 0


build_number = conda_build_number(version)

name = project_data["name"]
summary = project_data.get("description", "")
homepage = project_data.get("urls", {}).get("Homepage", "")
license_str = project_data.get("license", "")
if isinstance(license_str, dict):
    license_str = license_str.get("text") or license_str.get("file") or ""
SPDX_LICENSE_MAP = {
    "GPL-3.0": "GPL-3.0-only",
    "LGPL-3.0": "LGPL-3.0-only",
}
license_str = SPDX_LICENSE_MAP.get(license_str, license_str) or "MIT"


def pep508_to_conda(spec: str) -> str:
    """Turn a PEP 508 project dep into a conda match spec."""
    spec = spec.strip()
    match = re.match(r"^([A-Za-z0-9_.-]+)\s*(.*)$", spec)
    if not match:
        return spec
    dep_name, rest = match.group(1), match.group(2).strip()
    if not rest:
        return dep_name
    if rest[0] in "=><!":
        return f"{dep_name} {rest}"
    return f"{dep_name}{rest}"


run_dependencies = sorted(pep508_to_conda(d) for d in project_data.get("dependencies", []))
# Mojo .so dlopens libKGENCompilerRTShared.so from the max package (py312 already has it).
run_dependencies = sorted(set(run_dependencies) | {"max ==26.8.0.dev2026111105"})

env = Environment(
    loader=FileSystemLoader(RECIPE_TEMPLATE_PATH),
    trim_blocks=True,
    lstrip_blocks=True,
)
template = env.get_template(RECIPE_TEMPLATE_NAME)

context = {
    "name": name,
    "version": version,
    "build_number": build_number,
    "summary": summary,
    "homepage": homepage,
    "license": license_str,
    "dependencies": run_dependencies,
}

rendered_recipe = template.render(context)

with open(OUTPUT_RECIPE_PATH, "w") as f:
    f.write(rendered_recipe)

print(f"Successfully generated {OUTPUT_RECIPE_PATH}")
print(f"Version: {version}")
print(f"Run deps: {run_dependencies}")
