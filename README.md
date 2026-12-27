InfraMind AI
A local Kubernetes troubleshooting assistant that shows the documentation behind each answer.

InfraMind uses hybrid retrieval-augmented generation (RAG) to answer questions from Kubernetes guides. Ask in plain English, add an error message if needed, and check the numbered citations against the source sections.

In development · The Python CLI reads local Markdown files and runs both models through Ollama. It has no access to your live cluster.
An example investigation
Why can't Kubernetes pull the container image for my pod?

A wrong image name and a private registry can both cause a pull failure. Add Failed to pull image: unauthorized: authentication required. as a follow-up to focus the search on registry access.

Here are three BM25 keyword searches from a run over 8 guides and 477 passages. You can reproduce them without installing a model.
Search input	First BM25 match	Why it helps
The question above	debug-pods.md · My pod stays waiting	Lists checks for the image name and registry.
ImagePullBackOff	images.md · ImagePullBackOff	Explains why Kubernetes waits between retries.
imagePullSecrets	images.md · Referring to imagePullSecrets on a Pod	Shows where the Pod references registry credentials.
The full assistant also searches by meaning. Results and passage counts may change when the Kubernetes guides change.
Quick start
1. Set up Python
Start with Git and Python 3.10 or newer. If your system uses python3, use it to create the environment.
git clone https://github.com/BurremNandiniGoud/InfraMind-AI.git
cd InfraMind-AI
python -m venv .venv
Activate the environment, then install the Python dependency.
- Windows PowerShell — .\.venv\Scripts\Activate.ps1
- macOS or Linux — source .venv/bin/activate
python -m pip install requests
python backend/download_docs.py
python backend/chunking.py
python backend/bm25_search.py "Why can't Kubernetes pull the container image for my pod?"
The downloader saves eight Markdown guides in data/raw/. The chunker preserves section headings and writes passages to data/processed/chunks.json. Try replacing the question with ImagePullBackOff or imagePullSecrets to compare the top matches.
2. Enable hybrid search and cited answers
Install Ollama and start it locally. The Python scripts expect it at http://127.0.0.1:11434.
ollama pull all-minilm
ollama pull qwen2.5:1.5b
python backend/update_index.py --apply
python backend/rag.py --show-context "Why can't Kubernetes pull the container image for my pod?"
At the optional detail prompt, paste the error from the example or press Enter to finish. Remove secrets from any error text you share. Use --once to skip the follow-up prompt.

The first build saves vectors in data/processed/embeddings.json. After downloading the guides and models, you can search and generate answers offline.
How a question becomes an answer
```mermaid
flowchart TD
    Q["Question and optional detail"] --> E["Original query and optional Qwen expansions"]
    E --> B["BM25 keyword search"]
    E --> S["MiniLM semantic search"]
    B --> F["Reciprocal rank fusion"]
    S --> F
    F --> R["Select evidence lines"]
    R --> A["Qwen answer with source references"]
    R --> U["Report insufficient evidence"]
```
- Query expansion keeps the original question and can add up to two search phrases. The combined weight of those phrases equals the weight of the original query.
- Hybrid retrieval uses BM25 for exact terms and cosine similarity over 384-dimensional MiniLM vectors for related wording. Reciprocal rank fusion combines the positions in each list, so the scores need no common scale.
- Evidence selection narrows the results to a small set of numbered lines. The assistant checks citation IDs and can decline to answer if the documents do not support a response. Use --show-context to inspect the evidence.
Update the documents
Add, edit, or remove .md files directly in data/raw/. To refresh the upstream guides, rerun python backend/download_docs.py first. Keep personal notes in separately named files so a download cannot overwrite them.
Command	Effect
python backend/update_index.py	Preview changes and count reusable vectors without writing files.
python backend/update_index.py --apply	Update both JSON files and embed only new or changed text.
python backend/update_index.py --watch	Check local files every 10 seconds and apply changes until Ctrl+C.
Run one updater at a time. The watcher monitors local files. It does not poll GitHub.
Inspect and evaluate
python backend/hybrid_search.py "ImagePullBackOff"
python backend/rag.py --once --no-expand "Why can't Kubernetes pull the container image for my pod?"
python backend/evaluate_rag.py --debug
Compare the keyword, semantic, and combined rankings with hybrid_search.py. Use --no-expand to see what changes without generated search phrases.

The [evaluation script](backend/evaluate_rag.py) checks image pulls, registry authentication, memory limits, repeated restarts, and an unknown error where the assistant should abstain. It flags missing terms, invalid citations, and possible truncation. Read the cited passages to judge factual accuracy.

For an offline demonstration of how search results change when a file is added, edited, or removed, run python backend/check_updates.py --demo. It uses temporary files and leaves the project index untouched.
Development status
The [retrieval pipeline](backend/rag.py) and [incremental indexer](backend/update_index.py) are available in this repository. A separate local FastAPI prototype exposes GET /documents for indexed filenames and passage counts. The public main branch currently contains the CLI only.
