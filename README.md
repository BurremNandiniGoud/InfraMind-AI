# InfraMind AI

**Ask about a Kubernetes error. Follow the answer back to the docs.**

[Try a case](#try-a-case) · [Explore the pipeline](#explore-the-pipeline) · [Run locally](#run-locally) · [Update the index](#update-the-index) · [Test the answers](#test-the-answers)

InfraMind is a Python command-line assistant for Kubernetes troubleshooting. It uses **hybrid retrieval-augmented generation (RAG)** to combine keyword matches with passages that match the meaning of your question. Qwen runs locally through Ollama and cites the evidence behind each answer.

| Kubernetes guides | Indexed passages | MiniLM dimensions | Evaluation cases |
| :---: | :---: | :---: | :---: |
| **8** | **477** | **384** | **5** |

The passage count comes from one run on the [Kubernetes documentation](https://github.com/kubernetes/website/tree/main/content/en/docs). It can change when the guides change. InfraMind reads local files and has no access to a live cluster.

## Try a case

> **Your Pod is failing. What do you see in the event or status?**

Open a case to reveal the search results. These examples use recorded BM25 matches from the 477-passage index. To ask your own questions, [run the assistant locally](#run-locally).

<details>
<summary><strong>01 · ImagePullBackOff</strong> — The container image will not download</summary>

**Start with a question**

> Why can't Kubernetes pull the container image for my pod?

| Rank | Source section | BM25 score |
| ---: | --- | ---: |
| 1 | [Debug Pods](https://kubernetes.io/docs/tasks/debug/debug-application/debug-pods/) · My pod stays waiting | 12.3691 |
| 2 | [Images](https://kubernetes.io/docs/concepts/containers/images/) · ImagePullBackOff | 10.3728 |

The first section suggests checking the image name and whether the image was pushed. The second explains the growing delay between retries.

<details>
<summary><strong>Reveal the next event</strong> — What changes if the registry says “unauthorized”?</summary>

```text
Failed to pull image: unauthorized: authentication required.
```

This detail makes registry access worth investigating. A keyword search for `imagePullSecrets` brings up **Referring to imagePullSecrets on a Pod**. That section shows where a Pod references credentials for a private registry.

**Replay the follow-up** after [setup](#run-locally). This command supplies both the question and the new detail.

```sh
python backend/rag.py --show-context --detail "Failed to pull image: unauthorized: authentication required." "Why can't Kubernetes pull the container image for my pod?"
```

</details>

</details>

<details>
<summary><strong>02 · OOMKilled</strong> — The container stopped after using memory</summary>

**Best keyword match** · [Assign Memory Resources](https://kubernetes.io/docs/tasks/configure-pod-container/assign-memory-resource/) → Exceed a Container's memory limit

The guide shows how a termination record can reveal an out-of-memory event. Compare the container's memory usage with its configured limit. The event alone cannot establish whether the application has a memory leak.

```sh
python backend/rag.py --show-context --detail "OOMKilled" "Why is my Pod failing?"
```

</details>

<details>
<summary><strong>03 · CrashLoopBackOff</strong> — The container keeps restarting</summary>

**Best keyword match** · [Pod Lifecycle](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/) → Configurable container restart delay

The highest-ranked passage shows restart timing settings. A lower-ranked passage explains the status itself. This is a useful retrieval test because a passage can contain the exact error name and still miss the user's question.

```sh
python backend/hybrid_search.py "CrashLoopBackOff"
```

Compare the keyword, semantic, and combined rankings. Which passage would you use to explain the symptom?

</details>

<details>
<summary><strong>04 · UnknownProblemXYZ999</strong> — Can the assistant admit it lacks evidence?</summary>

This invented error returned **zero keyword matches**. Semantic search can still surface passages about failing Pods. The evaluation expects the assistant to withhold a diagnosis when the new detail has no support.

```sh
python backend/rag.py --show-context --detail "UnknownProblemXYZ999" "Why is my Pod failing?"
```

[Inspect the test case](backend/evaluate_rag.py) · [Run the checks](#test-the-answers)

</details>

## Explore the pipeline

```mermaid
flowchart TD
    Q["Question and optional detail"] --> E["Original query plus optional expansions"]
    E --> B["BM25 keyword search"]
    E --> S["MiniLM semantic search"]
    B --> R["Reciprocal rank fusion"]
    S --> R
    R --> C{"Supporting evidence?"}
    C -->|Yes| A["Qwen answer with citations"]
    C -->|No| U["Report insufficient evidence"]
```

<details>
<summary><strong>How do the two search methods complement each other?</strong></summary>

[BM25](backend/bm25_search.py) ranks exact terms such as `OOMKilled`. [Semantic search](backend/semantic_search.py) compares the question and passage embeddings using cosine similarity. This helps when someone writes “my container ran out of memory” without the exact status.

Qwen can suggest up to two additional search phrases. The original wording stays in the search, and the expansions share a combined weight equal to one original query.

</details>

<details>
<summary><strong>Why can a passage ranked second twice beat a first-place result?</strong></summary>

[Reciprocal rank fusion](backend/hybrid_search.py) scores a passage by its position in each list. For a single query, each appearance contributes `1 / (60 + rank)`.

| Illustrative passage | Keyword rank | Semantic rank | Combined score |
| --- | ---: | ---: | ---: |
| A | 1 | Outside the results | 0.0164 |
| B | 2 | 2 | **0.0323** |

Passage B appears near the top of both lists, so it receives two contributions. The full [RAG pipeline](backend/rag.py) also retains selected matches for the original wording and distinctive follow-up clues.

</details>

<details>
<summary><strong>Where does a citation come from?</strong></summary>

The [chunker](backend/chunking.py) keeps the filename, heading, and ID with each passage. The assistant selects evidence lines and assigns numbers. Each answer point must reference a valid number. Use `--show-context` to compare the generated text with the source. A valid citation ID alone cannot guarantee the interpretation is correct.

</details>

[Back to the cases](#try-a-case) · [Browse the Python source](backend/)

## Run locally

**Fastest demo** · With Git and Python 3.10 or newer, clone the project and run the offline demo. It uses temporary files to show how search results change when a document is added, edited, and removed. No model download is needed for this demo.

```sh
git clone https://github.com/BurremNandiniGoud/InfraMind-AI.git
cd InfraMind-AI
python backend/check_updates.py --demo
```

If your system uses `python3`, substitute it for `python` until you activate the environment. Run the remaining commands from the repository root.

<details>
<summary><strong>Step 1 · Set up Python on Windows</strong></summary>

In PowerShell, run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install requests
```

</details>

<details>
<summary><strong>Step 1 · Set up Python on macOS or Linux</strong></summary>

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install requests
```

</details>

<details>
<summary><strong>Step 2 · Download the guides and reproduce the keyword search</strong></summary>

```sh
python backend/download_docs.py
python backend/chunking.py
python backend/bm25_search.py "Why can't Kubernetes pull the container image for my pod?"
```

The [downloader](backend/download_docs.py) saves eight guides to `data/raw/`. The chunker writes `data/processed/chunks.json`. Look for **My pod stays waiting** in the results. Try a second search using only `ImagePullBackOff` and compare the first match.

</details>

<details>
<summary><strong>Step 3 · Enable hybrid search and ask a question</strong></summary>

Install [Ollama](https://ollama.com/download) and start it locally. The scripts expect the service at `http://127.0.0.1:11434`.

```sh
ollama pull all-minilm
ollama pull qwen2.5:1.5b
python backend/update_index.py --apply
python backend/rag.py --show-context
```

Type a question, then enter an optional error message or press Enter to finish. Remove secrets from error messages. Once the models and guides are downloaded, the assistant can run offline.

| Option | What you see |
| --- | --- |
| `--show-context` | Search phrases and numbered evidence lines |
| `--show-queries` | Search phrases without the full evidence |
| `--no-expand` | Results without Qwen-generated search phrases |
| `--once` | A single answer without a follow-up prompt |

</details>

## Update the index

Place Markdown files directly in `data/raw/`. Give personal notes unique filenames. To refresh the upstream guides, rerun `python backend/download_docs.py` before indexing.

| Action | Command |
| --- | --- |
| Preview changes and reusable vectors | `python backend/update_index.py` |
| Apply changes once | `python backend/update_index.py --apply` |
| Watch local files every 10 seconds | `python backend/update_index.py --watch` |
| Test changes on a temporary copy | `python backend/update_index.py --demo` |

The [indexer](backend/update_index.py) reuses matching vectors, embeds new text, and removes deleted passages. It updates `chunks.json` and `embeddings.json` in `data/processed/`. Run one updater at a time. Press Ctrl+C to stop the watcher.

## Test the answers

After setup, run the same five cases with and without query expansion.

```sh
python backend/evaluate_rag.py --debug
python backend/evaluate_rag.py --no-expand
```

<details>
<summary><strong>What do the five checks cover?</strong></summary>

| Case | Expected behaviour |
| --- | --- |
| Initial image pull failure | Explain the status and identify a relevant check. |
| Registry authentication | Connect the follow-up to registry access and `imagePullSecrets`. |
| Memory limit | Link `OOMKilled` to memory usage. |
| Repeated restarts | Identify the restart pattern behind `CrashLoopBackOff`. |
| Unknown error | Withhold an unsupported answer. |

The [evaluation script](backend/evaluate_rag.py) checks expected terms, citation references, and possible truncation. Read the answers alongside the cited passages to judge factual accuracy.

</details>

**Development status** · The public repository contains the CLI. A separate local FastAPI prototype exposes `GET /documents` to list indexed filenames and passage counts.

[Back to top](#inframind-ai) · [Try another case](#try-a-case) · [Explore the pipeline](#explore-the-pipeline)
