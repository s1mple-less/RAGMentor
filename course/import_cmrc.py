import argparse
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request


BASE_URL = "http://127.0.0.1:3001/api"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--workspace", required=True)
    args = parser.parse_args()
    assets = (args.assets_dir or Path(__file__).resolve().parents[2] / "RAGAssets").resolve()
    data_dir = assets / "data" / "cmrc2018"
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    api_key = (assets / "runtime" / "course-api-key.txt").read_text(encoding="utf-8").strip()
    state_path = assets / "runtime" / "cmrc-smoke-import.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "workspace": args.workspace, "documents": {}
    }
    if state["workspace"] != args.workspace:
        raise RuntimeError("The saved import belongs to another workspace")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    entries = [(source_id, item) for source_id, item in manifest["file_mapping"].items() if "smoke" in item]
    for index, (source_id, item) in enumerate(entries, 1):
        file_path = data_dir / item["smoke"]
        content = file_path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if source_id in state["documents"]:
            if state["documents"][source_id]["sha256"] != digest:
                raise RuntimeError("Previously imported source changed: " + source_id)
            continue
        payload = {
            "textContent": content.decode("utf-8"),
            "addToWorkspaces": args.workspace,
            "metadata": {
                "title": item["title"] + " [" + source_id + "]",
                "docAuthor": "CMRC2018 contributors",
                "docSource": source_id,
                "description": "CMRC2018 context-only adaptation; CC-BY-SA-4.0",
            },
        }
        request = urllib.request.Request(
            BASE_URL + "/v1/document/raw-text",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
        )
        try:
            with opener.open(request, timeout=300) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise RuntimeError(error.read().decode("utf-8")) from error
        if not result.get("success"):
            raise RuntimeError(result.get("error") or "Document import failed")
        state["documents"][source_id] = {
            "sha256": digest,
            "locations": [document["location"] for document in result["documents"]],
        }
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(state_path)
        print("Imported {}/{}: {}".format(index, len(entries), source_id), flush=True)
    print("Imported documents: {}".format(len(state["documents"])))


if __name__ == "__main__":
    main()
