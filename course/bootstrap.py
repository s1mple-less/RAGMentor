import argparse
import hashlib
import json
from pathlib import Path
import secrets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    assets = (args.assets_dir or project.parent / "RAGAssets").resolve()
    for name in (
        "runtime/storage/documents", "runtime/storage/direct-uploads",
        "runtime/storage/vector-cache", "runtime/storage/assets", "runtime/storage/comkey",
        "runtime/collector/hotdir", "runtime/collector/tmp", "runtime/logs",
        "data", "downloads", "sources",
    ):
        (assets / name).mkdir(parents=True, exist_ok=True)

    env_path = assets / "runtime" / "app.env"
    previous = env_path.read_bytes() if env_path.exists() else b""
    existing = {}
    for line in previous.decode("utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            existing[key.strip()] = value.strip().strip("\"").strip("'")

    template = (project / "course" / "app.env.example").read_text(encoding="utf-8")
    storage = assets / "runtime" / "storage"
    template = template.replace("ASSET_STORAGE_DIR", storage.as_posix())
    template = template.replace("ASSET_DATABASE_URL", "file:" + (storage / "anythingllm.db").as_posix())
    for key, length in (("JWT_SECRET", 48), ("SIG_KEY", 32), ("SIG_SALT", 32)):
        value = existing.get(key)
        if not value or value == "GENERATE_RANDOM_VALUE":
            value = secrets.token_urlsafe(length)
        template = template.replace(key + "=GENERATE_RANDOM_VALUE", key + "=" + value)
    content = template.encode("utf-8")
    if content != previous:
        if previous:
            backups = assets / "runtime" / "config-backups"
            backups.mkdir(exist_ok=True)
            backup = backups / ("app-" + hashlib.sha256(previous).hexdigest()[:16] + ".env")
            if not backup.exists():
                backup.write_bytes(previous)
        env_path.write_bytes(content)

    metadata_path = assets / "project.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metadata.update({
        "application": "AnythingLLM",
        "application_version": "1.20.0",
        "application_commit": "160afa00ac0eca6315aabe662b2e7673c8c96172",
        "application_source": "https://github.com/Mintplex-Labs/anything-llm",
        "runtime_mode": "local_source",
        "dataset": "CMRC 2018",
        "dataset_commit": "c0eb1b6ba219847457e6af3180da722bbeb656af",
        "dataset_source": "https://github.com/ymcui/cmrc2018",
        "dataset_license": "CC-BY-SA-4.0",
    })
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Assets: " + str(assets))
    print("Local-source configuration ready; existing secrets preserved and changed configuration backed up.")


if __name__ == "__main__":
    main()
