from pathlib import Path
from tempfile import NamedTemporaryFile

import requests


# Define project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Base URL of Kubernetes documentation
BASE_URL = "https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs"


# Dictionary containing filenames and their GitHub paths
DOCUMENTS = {
    "images.md": "concepts/containers/images.md",
    "pod-lifecycle.md": "concepts/workloads/pods/pod-lifecycle.md",
    "deployments.md": "concepts/workloads/controllers/deployment.md",
    "debug-pods.md": "tasks/debug/debug-application/debug-pods.md",
    "debug-running-pod.md": "tasks/debug/debug-application/debug-running-pod.md",
    "debug-service.md": "tasks/debug/debug-application/debug-service.md",
    "resources.md": "concepts/configuration/manage-resources-containers.md",
    "memory.md": "tasks/configure-pod-container/assign-memory-resource.md",
}


# Function to download an individual document
def download_document(session, filename, source_path):

    url = f"{BASE_URL}/{source_path}"

    response = session.get(url, timeout=30)
    response.raise_for_status()

    content = response.content

    # Validate Kubernetes Markdown content
    if not content.startswith(b"---") or b"\ntitle:" not in content[:1000]:
        raise ValueError("Expected a Kubernetes Markdown page with a title")

    target = RAW_DIR / filename

    # Avoid rewriting unchanged documents
    if target.exists() and target.read_bytes() == content:
        return "Unchanged"

    # Safely save the downloaded document
    temp = NamedTemporaryFile(dir=RAW_DIR, delete=False)
    temp_path = Path(temp.name)

    try:
        with temp:
            temp.write(content)

        temp_path.replace(target)

    finally:
        temp_path.unlink(missing_ok=True)

    return "Saved"


# Main function
def main():

    try:
        RAW_DIR.mkdir(parents=True, exist_ok=True)

    except OSError as error:
        raise SystemExit(
            f"Cannot create {RAW_DIR}. Check that data/raw is a folder. {error}"
        )

    failed = 0

    with requests.Session() as session:

        for filename, source_path in DOCUMENTS.items():

            try:
                status = download_document(
                    session, filename, source_path
                )

                print(f"[{status}] {filename}")

            except (requests.RequestException, OSError, ValueError) as error:

                failed += 1
                print(f"[Failed] {filename} - {error}")

    total = len(DOCUMENTS)

    print(f"\nSuccessful: {total - failed}/{total} | Failed: {failed}")
    print(f"Folder: {RAW_DIR}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())