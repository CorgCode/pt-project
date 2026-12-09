"""Start a complete Codebook service with verified weights and automatic provisioning."""
import argparse
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "a1c4bfa15ed0c227aefd981f59b87769aece146efb232da90617e4f561b10211"
SOURCE_ARCHIVE = "434e19dbc111ef746df9f9fb26ab0e2d2e47e866e81aa9727deb0ad12352f6a5"


def verify_models(directory):
    directory = directory.resolve()
    raw = (directory / "manifest.json").read_bytes()
    record = json.loads(raw)
    if record.get("version") != "multiday-codebook-v1" or set(record.get("files", {})) != {"model.pkl", "model_code.tar"}:
        raise ValueError("Expected the complete verified Codebook release")
    if record["files"]["model.pkl"] != CHECKPOINT:
        raise ValueError("Checkpoint is not the original Codebook")
    if record["files"]["model_code.tar"] != SOURCE_ARCHIVE:
        raise ValueError("Frozen model source differs from the verified original archive")
    for name, expected in record["files"].items():
        path = directory / name
        if not path.resolve().is_relative_to(directory):
            raise ValueError("Model artifact escapes its directory")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Artifact SHA-256 mismatch: {name}")
    return hashlib.sha256(raw).hexdigest()


def provision(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    names = {"pg-admin", "pg-owner", "pg-app", "migration-url", "runtime-url"}
    existing = {name for name in names if (directory / name).exists()}
    if existing == names:
        return
    if existing:
        raise ValueError("Partial secret set; restore the original secrets rather than rotating a live database")
    admin, owner, runtime = (secrets.token_hex(32) for _ in range(3))
    values = {"pg-admin": admin, "pg-owner": owner, "pg-app": runtime,
              "migration-url": f"postgresql+psycopg://pt_owner:{owner}@postgres:5432/pt",
              "runtime-url": f"postgresql+psycopg://pt_app:{runtime}@postgres:5432/pt"}
    for name, value in values.items():
        path = directory / name
        with path.open("x") as stream:
            stream.write(value + "\n")
        # Compose bind-secrets must be readable by the non-root container UID.
        # The parent remains 0700, preventing other host users from reaching them.
        path.chmod(0o444)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("command", choices=["start", "check", "status", "stop", "backup"])
    parser.add_argument("--state-dir", type=Path, default=ROOT / ".state/codebook")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--domain")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--port", type=int, default=8850)
    parser.add_argument("--project", default="pt-codebook")
    parser.add_argument("--user", default="analyst")
    parser.add_argument("--password-file", type=Path)
    parser.add_argument("--no-build", action="store_true", help="Use already built or loaded release images")
    parser.add_argument("--site-image")
    parser.add_argument("--inference-image")
    args = parser.parse_args()
    state = args.state_dir.resolve()
    settings = state / "settings.json"
    if args.command == "start":
        if not args.local and not args.domain and not settings.exists():
            parser.error("Pass --domain example.com for HTTPS, or --local for loopback testing")
        if args.domain and not re.fullmatch(r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+", args.domain):
            parser.error("Invalid DNS hostname")
        if not 1024 <= args.port <= 65535 or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", args.project):
            parser.error("Invalid port or project name")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,63}", args.user):
            parser.error("Invalid account name")
        subprocess.run(["docker", "compose", "version"], check=True)
        memory = int(subprocess.check_output(["docker", "info", "--format", "{{.MemTotal}}"], text=True))
        if memory < 8_000_000_000:
            raise ValueError("Live Codebook and concurrent SHAP require at least 8 GB available to Docker")
        release_file = ROOT / "release.json"
        release = json.loads(release_file.read_text()) if release_file.exists() else None
        if release and release.get("images"):
            args.no_build = True
        if release and release.get("images") and not settings.exists():
            architecture = subprocess.check_output(["docker", "info", "--format", "{{.Architecture}}"], text=True).strip()
            architecture = {"aarch64": "arm64", "x86_64": "amd64"}.get(architecture, architecture)
            if any(image["architecture"] != architecture for image in release["images"].values()):
                raise ValueError("Release image architecture differs from this server; use a matching release or build from source")
            for name, expected in release["files_sha256"].items():
                path = ROOT / name
                if not path.resolve().is_relative_to(ROOT):
                    raise ValueError("Release entry escapes its directory")
                with path.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected:
                    raise ValueError(f"Release file changed: {name}")
            subprocess.run(["docker", "load", "-i", str(ROOT / "images.tar")], check=True)
            for image in release["images"].values():
                actual = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", image["tag"]], text=True).strip()
                if actual != image["id"]:
                    raise ValueError("Loaded release image does not match its expected ID")
            args.site_image = args.site_image or release["images"]["site"]["tag"]
            args.inference_image = args.inference_image or release["images"]["inference"]["tag"]
            args.no_build = True
        if settings.exists():
            config = json.loads(settings.read_text())
            if args.domain and config["PT_DOMAIN"] != args.domain:
                raise ValueError("Existing state belongs to another domain; use a separate --state-dir")
        else:
            digest = verify_models(args.models)
            state.mkdir(mode=0o700, parents=True, exist_ok=True)
            provision(state / "secrets")
            if release:
                commit = release["git_commit"]
            else:
                commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
            config = {"PT_SOURCE_DIR": str(ROOT), "PT_MODEL_DIR": str(args.models.resolve()),
                      "PT_MODEL_MANIFEST_SHA256": digest, "PT_SECRETS_DIR": str(state / "secrets"),
                      "PT_PUBLIC_ORIGIN": "https://" + args.domain if args.domain else f"http://127.0.0.1:{args.port}",
                      "PT_DOMAIN": args.domain or "", "PT_PORT": str(args.port), "PT_PROJECT": args.project,
                      "PT_BUILD_COMMIT": commit, "PT_SITE_IMAGE": args.site_image or "pt-network-site:ready",
                      "PT_INFERENCE_IMAGE": args.inference_image or "pt-network-codebook:ready", "PT_INITIAL_USER": args.user}
            settings.write_text(json.dumps(config, indent=2) + "\n")
            settings.chmod(0o600)
    else:
        config = json.loads(settings.read_text())
    # Recheck the complete package on every start, even when provisioning already exists.
    if args.command == "start":
        if verify_models(Path(config["PT_MODEL_DIR"])) != config["PT_MODEL_MANIFEST_SHA256"]:
            raise ValueError("The configured model manifest changed")
        provision(Path(config["PT_SECRETS_DIR"]))
    command = ["docker", "compose", "--project-name", config["PT_PROJECT"],
               "--project-directory", str(ROOT), "-f", str(ROOT / "compose.codebook.release.yaml")]
    if config["PT_DOMAIN"]:
        command += ["--profile", "https"]
    env = {**os.environ, **config}

    def compose(*arguments, **kwargs):
        return subprocess.run([*command, *arguments], env=env, check=True, **kwargs)

    if args.command == "start":
        if not args.no_build:
            compose("build", "site", "inference")
        compose("up", "-d", "--wait", "--wait-timeout", "600")
        if not (state / "account-provisioned").exists():
            password = args.password_file.read_text().rstrip("\n") if args.password_file else getpass("Initial account password: ")
            if not args.password_file and getpass("Confirm password: ") != password:
                raise ValueError("Passwords do not match")
            if not 8 <= len(password) <= 256:
                raise ValueError("Password must contain 8–256 characters")
            compose("run", "--rm", "--no-deps", "-T", "site", "python", "-m", "deploy.bootstrap_user",
                    config["PT_INITIAL_USER"], input=password, text=True)
            (state / "account-provisioned").write_text(config["PT_INITIAL_USER"] + "\n")
        check(config)
        print(f"Ready: {config['PT_PUBLIC_ORIGIN']}/demo/; sign in at /lab/ as {config['PT_INITIAL_USER']}")
    elif args.command == "check":
        check(config)
    elif args.command == "status":
        compose("ps")
    elif args.command == "stop":
        compose("down")  # Database and certificate volumes are preserved.
    else:
        destination = state / "backups"
        destination.mkdir(mode=0o700, exist_ok=True)
        from datetime import datetime, timezone
        target = destination / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".dump")
        with target.open("xb") as stream:
            compose("exec", "-T", "postgres", "pg_dump", "-U", "postgres", "-d", "pt", "-Fc", stdout=stream)
        target.chmod(0o600)
        print(target)


def check(config):
    origin = config["PT_PUBLIC_ORIGIN"]
    for route in ["/api/ready", "/demo/", "/model/assets/leader-day90-pair.json",
                  "/model/assets/leader-day90-service.json", "/model/assets/examples/index.json"]:
        with urlopen(origin + route, timeout=15) as response:
            if response.status != 200:
                raise ValueError(f"Readiness failed: {route}")
        print("HTTP 200", route)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print("Startup failed: " + str(error), file=sys.stderr)
        sys.exit(1)
