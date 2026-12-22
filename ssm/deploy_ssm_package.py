#!/usr/bin/env python3
"""
Deploy aether SSM package (no dependency bundle).

Load order for consumers:
  . r.load.dot eccc/cmd/cmds/env/python/py312_2025.9.0_all
  . r.load.dot eccc/cmd/cmds/apps/aether/<X.Y>/<Z>
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_version import extract_semver, pin_hatch_from_release_tag

class SSMDeploymentError(Exception):
    pass


class SSMPackageDeployer:
    def __init__(self) -> None:
        self.package_name = None
        self.package_path = None
        self.public_dir = None
        self.version = None
        self.version_dir = None
        self.temp_files: list[str] = []
        self.ssm_domain_root = os.environ.get("AETHER_SSM_ROOT", "").strip()
        self.deploy_ssh_target = os.environ.get("SSM_DEPLOY_SSH_TARGET", "")
        # Prefer CI file variable SSM_DEPLOY_SSH_KEY. Set SSM_DEPLOY_SSH_TARGET.
        self.ssh_options = [
            "-o",
            "BatchMode=yes",
            "-o",
            "PreferredAuthentications=publickey",
            "-o",
            "PubkeyAuthentication=yes",
            "-o",
            "GSSAPIAuthentication=no",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
        ]
        key = os.environ.get("SSM_DEPLOY_SSH_KEY") or os.environ.get("AETHER_SSM_DEPLOY_SSH_KEY")
        if key and os.path.isfile(key):
            # GitLab file vars are often 0644 and may omit the trailing newline.
            fd, key_use = tempfile.mkstemp(prefix="ssm_deploy_key_")
            os.close(fd)
            data = Path(key).read_bytes()
            if not data.endswith(b"\n"):
                data += b"\n"
            Path(key_use).write_bytes(data)
            os.chmod(key_use, 0o600)
            self.temp_files.append(key_use)
            self.ssh_options.extend(["-i", key_use])
        else:
            ssh_dir = Path.home() / ".ssh"
            for name in ("id_rsa", "id_ed25519", "id_ecdsa"):
                cand = ssh_dir / name
                if cand.is_file():
                    self.ssh_options.extend(["-i", str(cand)])

    def log(self, message: str, level: str = "INFO") -> None:
        print(f"[{level}] {message}")

    def confirm(self, message: str) -> bool:
        if os.environ.get("SSM_DEPLOY_CI") == "1":
            self.log(f"Auto-confirm (SSM_DEPLOY_CI): {message}")
            return True
        while True:
            response = input(f"{message} (y/n): ").lower().strip()
            if response in ("y", "yes"):
                return True
            if response in ("n", "no"):
                return False
            print("Please enter 'y' or 'n'")

    def run_command(self, command, shell=True, capture_output=True, check=True):
        self.log(f"Running: {command}")
        try:
            if shell and isinstance(command, list):
                command = " ".join(command)
            if capture_output:
                result = subprocess.run(
                    command,
                    shell=shell,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                    check=check,
                )
            else:
                result = subprocess.run(command, shell=shell, universal_newlines=True, check=check)
            if capture_output:
                if result.stdout:
                    self.log(f"STDOUT:\n{result.stdout}")
                if result.stderr:
                    self.log(f"STDERR:\n{result.stderr}")
            return result
        except subprocess.CalledProcessError as e:
            error_msg = (
                f"Command failed: {command}\nReturn code: {e.returncode}\n"
                f"STDOUT: {e.stdout}\nSTDERR: {e.stderr}"
            )
            self.log(error_msg, "ERROR")
            raise SSMDeploymentError(error_msg) from e

    def cleanup(self) -> None:
        self.log("Cleaning up temporary files...")
        for temp_file in self.temp_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                    self.log(f"Removed temporary file: {temp_file}")
            except OSError as e:
                self.log(f"Failed to remove {temp_file}: {e}", "WARNING")

    def get_version_from_hatch(self) -> str:
        pinned = pin_hatch_from_release_tag()
        if pinned:
            self.log(f"Pinned hatch version to {pinned} (release tag)")
        try:
            result = subprocess.run(
                ["pixi", "run", "-e", "packaging", "hatch", "version"],
                capture_output=True,
                text=True,
                check=True,
                cwd=Path(__file__).resolve().parent.parent,
            )
            version = result.stdout.strip().splitlines()[-1].strip()
            self.log(f"Found version from hatch: {version}")
            return version
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raise SSMDeploymentError(f"Failed to get version using hatch: {e}") from e

    def parse_version_to_dir(self, version: str) -> str:
        """Convert ``YYYY.M.N`` to directory ``YYYY.M/N``."""
        major, minor, patch = extract_semver(version).split(".")
        version_dir = f"{major}.{minor}/{patch}"
        self.log(f"Version directory: {version_dir}")
        return version_dir

    def build_package(self) -> None:
        self.log("=" * 50)
        self.log("STEP 1: Building SSM package")
        self.log("=" * 50)

        if not self.confirm("Build SSM package with 'make ssm-package'?"):
            raise SSMDeploymentError("User cancelled operation")

        if not os.path.exists("Makefile"):
            raise SSMDeploymentError("Makefile not found in current directory")

        pin_hatch_from_release_tag()
        self.version = extract_semver(self.get_version_from_hatch())
        self.version_dir = self.parse_version_to_dir(self.version)
        self.package_name = f"aether_{self.version}_all"

        result = self.run_command("make ssm-package", capture_output=True)
        output = (result.stdout or "") + (result.stderr or "")
        match = re.search(r"Package is here: ([^\s]+)", output)
        if match:
            self.package_path = match.group(1)
            self.log(f"Package created at: {self.package_path}")
        else:
            username = os.environ.get("USER", "unknown")
            self.package_path = f"/tmp/{username}/{self.package_name}.ssm"
            self.log(f"Using expected package path: {self.package_path}")

        if not os.path.exists(self.package_path):
            raise SSMDeploymentError(f"Package not found at: {self.package_path}")
        self.log("Package build completed successfully")

    def move_package_to_public(self) -> None:
        self.log("=" * 50)
        self.log("STEP 2: Moving package to ~/public/")
        self.log("=" * 50)

        public_dir = os.path.expanduser("~/public")
        if not os.path.exists(public_dir):
            if self.confirm("~/public/ directory doesn't exist. Create it?"):
                os.makedirs(public_dir)
                self.log(f"Created directory: {public_dir}")
            else:
                raise SSMDeploymentError("~/public/ directory required but doesn't exist")

        destination = os.path.join(public_dir, os.path.basename(self.package_path))
        if not self.confirm(f"Move package to {destination}?"):
            raise SSMDeploymentError("User cancelled operation")

        self.run_command(["mv", self.package_path, destination], shell=False)
        self.package_path = destination
        self.public_dir = public_dir
        self.log(f"Package moved to: {self.package_path}")

    def _execute_remote_script(self, script_path: str) -> None:
        with open(script_path, "r", encoding="utf-8") as f:
            script_content = f.read()

        ssh_cmd = ["ssh"] + self.ssh_options + [self.deploy_ssh_target, "bash -l -s"]
        self.log(f"Executing deployment on {self.deploy_ssh_target}...")
        env = os.environ.copy()
        env.pop("SSH_AUTH_SOCK", None)
        env.pop("SSH_AGENT_PID", None)
        try:
            result = subprocess.run(
                ssh_cmd,
                input=script_content,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                env=env,
            )
            if result.stdout:
                self.log(f"STDOUT:\n{result.stdout}")
            if result.stderr:
                self.log(f"STDERR:\n{result.stderr}")
        except subprocess.CalledProcessError as e:
            error_msg = f"SSH deploy failed ({self.deploy_ssh_target}): {e.stderr or ''}".strip()
            raise SSMDeploymentError(error_msg) from e

    def ssh_and_deploy(self) -> None:
        self.log("=" * 50)
        self.log("STEP 3: SSH to remote server and deploy (no bundle)")
        self.log("=" * 50)

        if not self.deploy_ssh_target:
            raise SSMDeploymentError("Set SSM_DEPLOY_SSH_TARGET")
        if not self.confirm(f"SSH to {self.deploy_ssh_target} and deploy package?"):
            raise SSMDeploymentError("User cancelled operation")

        remote_script = self._create_remote_script()
        try:
            self._execute_remote_script(remote_script)
            self.log("Remote deployment completed successfully")
        finally:
            if os.path.exists(remote_script):
                os.remove(remote_script)

    def _create_remote_script(self) -> str:
        if not self.ssm_domain_root:
            raise SSMDeploymentError("Set AETHER_SSM_ROOT")
        public_dir = self.public_dir or os.path.dirname(self.package_path)
        script_content = f"""#!/bin/bash
# Match sibling SSM deploys (cmcdict): avoid `set -u` — internal conda login
# profiles can reference unset vars (e.g. SINGULARITY_NAME) under bash -l.
set -e

echo "=== Starting remote aether SSM deployment ==="

if [ -f ~/.profile ]; then
    # shellcheck disable=SC1090
    source ~/.profile
fi

DOMAIN_ROOT="{self.ssm_domain_root}"
mkdir -p "$DOMAIN_ROOT"
cd "$DOMAIN_ROOT"
echo "Current directory: $(pwd)"

# First-time domain bootstrap
if [ ! -d "master" ]; then
    echo "Creating SSM master domain at $DOMAIN_ROOT/master"
    ssm created -d master
fi

if [ -d "{self.version_dir}" ]; then
    echo "Removing existing {self.version_dir} for stable redeploy..."
    rm -rf "{self.version_dir}"
fi

cd master
echo "In master directory: $(pwd)"

echo "Installing package {self.package_name}..."
ssm uninstall -d "$(pwd -P)" -p {self.package_name} 2>/dev/null || true
ssm install -d "$(pwd -P)" -p {self.package_name} -r {public_dir}

cd ..
echo "Back in: $(pwd)"

SSM_PACKAGES_DIR="$DOMAIN_ROOT/ssm_packages"
mkdir -p "$SSM_PACKAGES_DIR"
SOURCE_PACKAGE="{public_dir}/{self.package_name}.ssm"
DEST_PACKAGE="$SSM_PACKAGES_DIR/{self.package_name}.ssm"
if [ -f "$SOURCE_PACKAGE" ]; then
    echo "Copying $SOURCE_PACKAGE to $DEST_PACKAGE"
    cp "$SOURCE_PACKAGE" "$DEST_PACKAGE"
else
    echo "WARNING: Source package not found at $SOURCE_PACKAGE"
fi

echo "Creating directory {self.version_dir}..."
mkdir -p {self.version_dir}
ssm created -d {self.version_dir}

echo "Publishing package..."
ssm publish --verbose -pp all -d "$(pwd -P)/master" -p {self.package_name} -P "$(pwd -P)/{self.version_dir}"

echo "=== Remote deployment completed successfully ==="
echo "Load with:"
echo "  . r.load.dot eccc/cmd/cmds/env/python/py312_2025.9.0_all"
echo "  . r.load.dot eccc/cmd/cmds/apps/aether/{self.version_dir}"
"""
        fd, script_path = tempfile.mkstemp(suffix=".sh", prefix="ssm_deploy_aether_")
        self.temp_files.append(script_path)
        with os.fdopen(fd, "w") as f:
            f.write(script_content)
        os.chmod(script_path, 0o755)
        self.log(f"Created remote deployment script: {script_path}")
        return script_path

    def run_deployment(self) -> None:
        try:
            self.log("Starting aether SSM package deployment (no bundle)")
            self.log(f"Working directory: {os.getcwd()}")
            if not self.ssm_domain_root:
                raise SSMDeploymentError("Set AETHER_SSM_ROOT")
            self.build_package()
            self.move_package_to_public()
            if self._can_deploy_locally():
                self.local_deploy()
            else:
                self.ssh_and_deploy()
            self.log("=" * 50)
            self.log("DEPLOYMENT COMPLETED SUCCESSFULLY!")
            self.log("=" * 50)
            self.log(f"Package: {self.package_name}")
            self.log(f"Version: {self.version}")
            self.log(f"Deployed to: {self.ssm_domain_root}/{self.version_dir}")
            self.log("No bundle file (load py312 then aether SSM directly)")
        except (SSMDeploymentError, KeyboardInterrupt) as e:
            self.log(f"Deployment failed: {e}", "ERROR")
            self.cleanup()
            sys.exit(1)
        except Exception as e:
            self.log(f"Unexpected error: {e}", "ERROR")
            self.cleanup()
            sys.exit(1)
        finally:
            self.cleanup()

    def _can_deploy_locally(self) -> bool:
        """Only when this uid owns the domain — SSM install requires ownership."""
        try:
            if not self.ssm_domain_root or not os.path.isdir(self.ssm_domain_root):
                return False
            return os.stat(self.ssm_domain_root).st_uid == os.getuid()
        except OSError:
            return False

    def local_deploy(self) -> None:
        self.log("=" * 50)
        self.log("STEP 3: Local SSM deploy (domain writable; no SSH)")
        self.log("=" * 50)
        if not self.confirm(f"Deploy locally into {self.ssm_domain_root}?"):
            raise SSMDeploymentError("User cancelled operation")
        remote_script = self._create_remote_script()
        try:
            self.run_command(["bash", remote_script], shell=False, capture_output=True)
            self.log("Local deployment completed successfully")
        finally:
            if os.path.exists(remote_script):
                os.remove(remote_script)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    SSMPackageDeployer().run_deployment()


if __name__ == "__main__":
    main()
