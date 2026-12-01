# Trace Diagnosis — User Guide

This guide describes the supported datasets, execution methods, public parameters and their accepted values, output files, and evaluation procedures. Users can normally run experiments from the command line or the accompanying Jupyter Notebook without modifying the source code.

## 1. Supported Datasets

| Dataset ID | Dataset | Input data |
|---|---|---|
| `who_when_algorithm` | Who&When Algorithm-Generated | JSON directory for end-to-end use; JSON/JSONL files for conversion only |
| `who_when_handcrafted` | Who&When Hand-Crafted | JSON directory for end-to-end use; JSON/JSONL files for conversion only |
| `trail_gaia` | TRAIL GAIA | Parquet / JSON / JSONL |
| `trail_swe_bench` | TRAIL SWE-bench | Parquet / JSON / JSONL |
| `maadbench` | MAADBench | Directory of MAADBench trace JSON files |

Each benchmark uses graph conversion, diagnosis, and evaluation procedures appropriate to its data format. Select the dataset ID corresponding to your input data. Do not reuse a graph or checkpoint from a different dataset.

### 1.1 Dataset Preparation

The source datasets are not distributed with this repository. Obtain them from their original providers, following their access terms:

- **Who&When:** [official code and dataset](https://github.com/ag2ai/Agents_Failure_Attribution). Copy the original JSON directories `Who&When/Algorithm-Generated/` and `Who&When/Hand-Crafted/`. Use the labeled JSON directories for diagnosis and evaluation.
- **TRAIL:** [Hugging Face dataset](https://huggingface.co/datasets/PatronusAI/TRAIL) and [official benchmark code](https://github.com/patronus-ai/trail-benchmark). Download the GAIA and SWE-bench Parquet files (or use a compatible JSON/JSONL input supported by the converter). Use `--input` or `INPUT_OVERRIDE` if the downloaded filenames differ from the defaults below.
- **MAADBench:** [official benchmark repository](https://github.com/LeiMa0324/MAADBench) and [MAADBench-Full dataset](https://huggingface.co/datasets/hww123/MAADBench-full). Place the original GPT-4.1 trace files, preserving their directory structure, under `Data/gpt-4.1/`. Obtain a compatible checkout of the official benchmark utilities, including `benchmark_AD/utils.py`, and set `MAAD_OFFICIAL_ROOT` or `--maadbench-official-root` if automatic discovery fails. Install any additional dependencies required by that checkout.

Default input layout (relative to the project root):

```text
Trace-diagnosis/
├── Who&When/
│   ├── Algorithm-Generated/
│   └── Hand-Crafted/
├── gaia-00000-of-00001-33a2e72d362d688a.parquet
├── swe_bench-00000-of-00001-91aa04220f7198b4.parquet
├── Data/
│   └── gpt-4.1/
├── independent_apps/
├── main.py
└── trace_diagnosis_independent_run_and_evaluate.ipynb
```

For data stored elsewhere, use `--input "path/to/data"` in the CLI or `INPUT_OVERRIDE = Path("path/to/data")` in the Notebook. Keep the labeled source data available for evaluation.

For reproducible experiments, record the dataset revisions and split settings used.

## 2. Environment and API Configuration

### 2.1 Python Environment

Python 3.10 is recommended. From the repository root, create and activate a clean environment, then install the dependencies:

```bash
conda create -n trace-diagnosis python=3.10 -y
conda activate trace-diagnosis
python -m pip install -r requirements.txt
python -m ipykernel install --user --name trace-diagnosis --display-name "Python (trace-diagnosis)"
```

Alternatively, use an existing Python environment with the same dependencies. Record the installed package versions and Python version for reproducible experiments. For MAADBench official evaluation, also install the dependencies of the matching official benchmark checkout.

Start Jupyter with `jupyter lab` and select the `Python (trace-diagnosis)` kernel.

### 2.2 API Configuration JSON

Copy `api_config.example.json` to a private `api_config.json` file and fill in your own credentials. A file at the project root is convenient for the Notebook and is excluded by `.gitignore`; storing it outside the repository is also supported. Never commit actual credentials or paste them into the Notebook. Use an OpenAI-compatible endpoint supporting your chosen model and structured-output requests. Specify `--api-config` explicitly when running diagnosis.

```json
{
  "api_key": "<YOUR_API_KEY>",
  "base_url": "https://api.openai.com/v1",
  "model": "gpt-5-mini"
}
```

- `api_key`: Required API key for the model service.
- `base_url`: Required model service API endpoint.
- `model`: Optional model identifier. An explicit `--llm-model` command-line argument or `MODEL_ID` Notebook setting takes precedence. Otherwise, the model from the configuration file or the project default is used.

Specify the configuration file with `--api-config` in the CLI or `API_CONFIG` in the Notebook. Use `--proxy` / `PROXY` to configure an HTTP proxy.

Graph conversion and evaluation do not call an LLM. Diagnosis makes model requests and may incur API charges.

## 3. Command-Line Usage

Run the following commands from the project root containing `main.py`. Multi-line examples use Bash line continuations (`\`); in Windows Anaconda Prompt, put each command on one line or use `^` instead.

### 3.1 View Help

```bash
python main.py --help
python main.py --dataset who_when_algorithm --help
python main.py --dataset trail_gaia --help
python main.py --dataset maadbench --help
```

`--dataset` selects the dataset for the current run. The available dataset-specific arguments depend on that selection.

### 3.2 Graph Conversion

Convert the input data without calling a model:

```bash
python main.py --dataset trail_gaia \
  --input "gaia-00000-of-00001-33a2e72d362d688a.parquet" \
  --convert-only \
  --graph-path "outputs/gaia_graphs.jsonl"
```

The output is typically a JSONL file containing one graph record per line.

### 3.3 Diagnosis

Run diagnosis using an existing graph:

```bash
python main.py --dataset trail_gaia \
  --input "gaia-00000-of-00001-33a2e72d362d688a.parquet" \
  --skip-convert \
  --graph-path "outputs/gaia_graphs.jsonl" \
  --checkpoint-file "outputs/gaia_predictions.json" \
  --llm-model "gpt-5-mini" \
  --api-config "api_config.json" \
  --end 5
```

- `--skip-convert`: Reuse an existing graph.
- `--end 5`: Diagnose only the first five records for a small-scale test.
- Omit `--end` to diagnose all records in the selected scope.

Without `--skip-convert`, the launcher converts the input data before running diagnosis. For Who&When and TRAIL, `--end` also limits graph conversion when conversion is run. To convert all traces and diagnose a subset, run conversion separately without `--end`.

### 3.4 Evaluation

Evaluate saved predictions without calling a model:

```bash
python main.py --dataset trail_gaia \
  --input "gaia-00000-of-00001-33a2e72d362d688a.parquet" \
  --skip-convert \
  --graph-path "outputs/gaia_graphs.jsonl" \
  --checkpoint-file "outputs/gaia_predictions.json" \
  --evaluation-output "outputs/gaia_evaluation.json" \
  --evaluate-only
```

Evaluation requires the graph and original reference data corresponding to the checkpoint. MAADBench also requires access to its official evaluation utilities.

### 3.5 Run Multiple Stages Together

- `--convert-only`: Run graph conversion only.
- Default execution: Convert the input data, unless `--skip-convert` is specified, and then run diagnosis.
- `--evaluate`: Run evaluation after diagnosis.
- `--evaluate-only`: Evaluate an existing checkpoint only.
- Do not combine `--convert-only` with `--evaluate` or `--evaluate-only`.

## 4. Common Parameters

The following parameters are available across multiple datasets.

| Parameter | Accepted values / default | Purpose |
|---|---|---|
| `--dataset` | One of the five dataset IDs | Required dataset selection. |
| `--input` | Path; dataset default if omitted | Original input file or directory. |
| `--graph-path` | File or directory path | Graph JSONL location. |
| `--checkpoint-file` | File or directory path | Prediction and resumption checkpoint location. |
| `--end` | Positive integer; all records if omitted | Limit diagnosis records; also limits conversion for Who&When and TRAIL when conversion is enabled. |
| `--skip-convert` | Flag | Skip graph conversion and reuse an existing graph. |
| `--convert-only` | Flag | Convert graphs without calling a model. |
| `--evaluate` | Flag | Run evaluation after diagnosis. |
| `--evaluate-only` | Flag | Evaluate existing predictions without calling a model. |
| `--evaluation-output` | File or directory path | Evaluation JSON output location. |
| `--llm-model` | Model ID | Diagnosis model identifier. |
| `--api-config` | JSON file path | External API configuration. |
| `--proxy` | HTTP proxy URL | Override proxy settings. |
| `--no-cascade` | Flag | Disable cascade inspection and use local-only diagnosis. |
| `--cascade-call-mode` | `combined` / `separate` | Select how local and cascade inspections are called. |
| `--no-ground-truth` | Flag | Exclude the top-level `ground_truth` field from model-visible graph data. |
| `--include-eval-labels` | Flag | Save evaluation labels in the prediction/checkpoint record for auditing; these top-level labels are still removed before diagnosis. |
| `--max-causes` | Positive integer; default 8 | Limit retained and propagated candidate causes. |
| `--traversal-mode` | `auto` / `bfs` / `dfs` | Select graph traversal mode. |
| `--max-prompt-upstream-chars` | Non-negative integer | Character budget for upstream context. |

### 4.1 `combined` and `separate`

The two modes differ in the way model calls are organized:

| Mode | Execution |
|---|---|
| `combined` | A joint model call performs local inspection and cascade attribution and returns both results. |
| `separate` | Local inspection and cascade attribution are performed in separate model calls. |

These call patterns refer to the local and cascade portions of node inspection, not the total number of requests for an entire trace. Other stages, such as final-hypothesis initialization, may require additional calls.

All three benchmarks support `--separate-order` to select the order in separate mode:

| Value | Order |
|---|---|
| `local_then_cascade` | Local inspection, then cascade attribution. |
| `cascade_then_local` | Cascade attribution, then local inspection. |

Who&When defaults to `local_then_cascade`; TRAIL and MAADBench default to `cascade_then_local`. Either order can be selected explicitly. The `--no-cascade` flag disables the cascade stage.

### 4.2 Traversal Mode

- `bfs`: Breadth-first traversal.
- `dfs`: Depth-first traversal.
- `auto`: Use the benchmark's default traversal setting. Who&When defaults to DFS, while TRAIL and MAADBench default to BFS.

### 4.3 Prompt Context Policy

The available policies depend on the dataset:

- `legacy`: Use the dataset-specific default upstream-context policy: direct predecessors for Who&When (Combined), priority-based edge groups for TRAIL, and up to three distinct upstream nodes for MAADBench.
- `ranked_budget`: Select upstream context within the `--max-prompt-upstream-chars` character budget.
- `prioritized_two_kinds`: TRAIL only. Select up to two non-empty edge-type groups in the priority order `data_flow`, `execution_flow`, `parent`, `other`, subject to the character budget.

| Dataset | Supported prompt context policies |
|---|---|
| Who&When | `legacy`, `ranked_budget` |
| TRAIL | `legacy`, `ranked_budget`, `prioritized_two_kinds` |
| MAADBench | `legacy`, `ranked_budget` |

## 5. Graph Edge Types

`EDGE_TYPES=None` in the Notebook uses the full default edge set for the selected dataset. All three benchmarks also support selecting a non-empty subset of their allowed edge types.

| Edge type | Meaning |
|---|---|
| `sequential_flow` | Temporal order between adjacent steps or events. |
| `execution_flow` | Execution or control dependencies, such as reasoning to action or a parent action to a tool call. |
| `data_flow` | A data dependency between the output of an earlier node and the input of a later node. |
| `contains` | Containment between parent and child spans. |

| Dataset | Full default edge set | Custom edge selection |
|---|---|---|
| Who&When | `sequential_flow`, `execution_flow`, `data_flow` | Any non-empty subset of these three types. |
| TRAIL | `contains`, `execution_flow`, `data_flow` | Any non-empty subset of these three types. |
| MAADBench | `sequential_flow`, `execution_flow`, `data_flow` | Any non-empty subset of these three types. |

Command-line option (all three benchmarks):

```bash
--edge-types execution_flow data_flow
```

Equivalent Notebook setting:

```python
EDGE_TYPES = ("execution_flow", "data_flow")
```

Changing the edge set changes the graph structure. Use distinct graph files and checkpoints for different edge configurations.

## 6. Who&When-Specific Parameters

| Parameter | Accepted values / default | Purpose |
|---|---|---|
| `--max-stage2-candidates` | Positive integer; Notebook default 20 | Maximum number of root-cause candidate nodes considered during Stage 2 selection. |
| `--include-full-analysis` | Flag | Include complete analysis details in prediction records. |
| `--prompt-context-policy` | `legacy` / `ranked_budget` | Select the upstream prompt context construction policy. |

The two Who&When dataset IDs correspond to the Algorithm-Generated and Hand-Crafted subsets.

For Who&When, `--max-causes`, `--max-prompt-upstream-chars`, `--prompt-context-policy`, and `--max-stage2-candidates` apply only to `combined`. `--separate-order` applies only to `separate` with cascade enabled. `--edge-types` applies to both modes.

## 7. TRAIL-Specific Parameters

### 7.1 Cause State: H0 / H1

`--trail-cause-state-mode` / `TRAIL_CAUSE_STATE`:

| Value | Meaning |
|---|---|
| `H0` | Conventional cause state. Causes are merged primarily by cause ID, so the same cause arriving from different branches may share a state. |
| `H1` | Path-aware cause state. States are maintained separately by `(Cause ID, Incoming Path)`, so the same cause can be tracked independently along different paths without one branch overwriting another. Cause propagation uses `execution_flow` and `data_flow` dependency edges. |

H0/H1 controls how cause states are organized, rather than which physical edges are constructed by `--edge-types`. H1 can use a graph containing `contains` edges while restricting cause-state propagation to dependency edges.

### 7.2 Scheduling and Final Hypotheses

| Parameter | Accepted values | Meaning |
|---|---|---|
| `--trail-schedule-scope` | `legacy` / `all_nodes` | `legacy` schedules nodes reachable by reverse traversal from final nodes; `all_nodes` includes every graph node in the diagnosis schedule. |
| `--trail-final-hypothesis-policy` | `gated` / `retain_candidates` | `gated` initializes upstream cause candidates only when the final output is judged to have failed; `retain_candidates` retains trace-supported upstream candidates even if the final output is not judged to have failed. |

In the Notebook, `TRAIL_SCHEDULE_SCOPE=None` uses the default `legacy`, and `TRAIL_FINAL_HYPOTHESIS_POLICY=None` uses the default `gated`. The H1 cause-path state limit is 8; it is not a CLI or Notebook setting.

### 7.3 Request and Token Budgets

| Parameter | Meaning |
|---|---|
| `--trail-max-completion-tokens` | Maximum completion tokens for a single model response. |
| `--trail-api-request-limit` | Maximum number of API requests allowed in a run; no explicit client-side request-count cap if omitted. |
| `--trail-request-token-budget` | Enable request token-budget management. |
| `--trail-request-context-limit` | Request context token limit. |
| `--trail-request-hard-projected-limit` | Hard limit on projected tokens before a request is sent. |
| `--trail-request-completion-reserve` | Completion tokens reserved for the model output. |
| `--trail-request-safety-factor` | Safety multiplier for token estimates, allowing additional headroom. |
| `--trail-request-tokenizer` | Tokenizer used for token estimation; uses the project default if omitted. |
| `--enable-scoring` | Enable optional TRAIL scoring output. |
| `--use-llm-error-synthesis` | Enable an additional LLM-based error synthesis step. |

The corresponding Notebook variables use the `TRAIL_REQUEST_*` prefix and related TRAIL settings. If unsure about request budgets, retain the project defaults rather than increasing limits arbitrarily.

## 8. MAADBench-Specific Parameters

### 8.1 Diagnosis Scope

`--maadbench-diagnosis-scope` / Notebook `MAAD_SCOPE`:

| Value | Meaning |
|---|---|
| `all` | Diagnose all traces in the graph index. Evaluation still matches test actions using the official test manifest. |
| `official_test` | Diagnose only traces in the official test split. |
| `official_dev` | Diagnose the development split constructed from the official training portion by grouping rooms; evaluate using the corresponding development manifest. |

MAADBench graph conversion builds a full graph index of the source data. `MAAD_SCOPE` selects which traces are actually diagnosed. `END` limits diagnosis, not the construction of the full graph index.

### 8.2 Cause State: legacy / path

`--maadbench-cause-state-mode` / `MAAD_CAUSE_STATE`:

| Value | Meaning |
|---|---|
| `legacy` | Conventional cause-state management, merging and updating states by cause ID. |
| `path` | Path-aware cause-state management, maintaining independent states by `(Cause ID, Incoming Path)` and retaining evidence and states from different paths. |

`path` requires cascade inspection. `--maadbench-max-cause-path-states` / `MAAD_MAX_CAUSE_PATH_STATES` limits the number of cause-path states retained (default 4096). Some paths may be truncated when this limit is reached; inspect path coverage.

### 8.3 Evaluation Profile

`--maadbench-evaluation-profile` / `MAAD_EVALUATION_PROFILE`:

| Value | Meaning |
|---|---|
| `legacy` | Include only complete prediction records with `SUCCESS` / `OK` status. |
| `local_complete_cause_partial` | Additionally include path-mode records whose local predictions are complete but whose cause-path coverage is `PARTIAL`. Every action must have a valid local prediction; not all partial records qualify. |

When using `local_complete_cause_partial`, report the profile and the numbers of included and excluded partial records.

### 8.4 Score Source and Threshold Policy

`--maadbench-evaluation-score-source` / `MAAD_EVALUATION_SCORE_SOURCE`:

- `final`: Use the final action-level `anomaly_score`.
- `local`: Use the saved local anomaly score when available. Use `final` for routine evaluation. This option does not change the diagnosis mode.

`--maadbench-threshold-policy` / `MAAD_THRESHOLD_POLICY`:

- `fixed`: Use the official fixed-anomaly-fraction rule. `MAAD_ANOMALY_FRACTION` sets the target anomaly fraction (default 0.1, or 10%), not a score cutoff.
- `oracle`: Use test-set ground-truth labels to determine the top-k threshold as an oracle comparison. This is not an unlabeled threshold available at deployment time and must not be confused with the primary `fixed` results.

### 8.5 Data Filtering and Official Splits

| Notebook / CLI parameter | Accepted values / purpose |
|---|---|
| `MAAD_DOMAIN` / `--maadbench-domain` | `gsm-hard` or `livecodebench`; select the official evaluation domain. |
| `MAAD_TRACE_TYPE` / `--maadbench-trace-type` | `tool` or `no_tool`; select the tool-use condition. |
| `MAAD_SOURCE_MODELS` / `--maadbench-source-model` | Filter by the model that generated the original traces; repeat the CLI option for multiple models. Defaults to the model corresponding to the input directory. |
| `MAAD_SOURCE_TEMPERATURES` / `--maadbench-source-temperature` | Filter by the temperature used to generate the original traces; repeat for multiple values. Defaults to 0.0 if omitted. |
| `--maadbench-seed` | Random seed for the official test split. |
| `--maadbench-test-size` | Official test split fraction; default 0.2. |
| `--maadbench-unknown-status` | Handle unknown labels: `error` raises an error, `anomaly` treats them as anomalous, and `drop` excludes them. |
| `MAAD_DEV_SIZE` / `--maadbench-dev-size` | Development split fraction taken from the official training portion. |
| `MAAD_DEV_SEED` / `--maadbench-dev-seed` | Development split random seed. |
| `MAAD_DEV_TRACE_LIMIT` / `--maadbench-dev-trace-limit` | Maximum number of room groups for a development pilot; `None` uses the full development split. |
| `MAAD_DEV_PILOT_SEED` / `--maadbench-dev-pilot-seed` | Random seed for selecting development pilot room groups. Specify an integer when using `official_dev` (Notebook default 107). |
| `MAAD_OFFICIAL_ROOT` / `--maadbench-official-root` | Official MAADBench repository root containing `benchmark_AD/utils.py` or a discoverable `utils.py`. By default, discovery starts from the input path. |
| `MAAD_DUMP_VISIBLE_CONTEXT` / `--maadbench-dump-visible-context` | Export model-visible context for debugging; disabled by default. |

## 9. Using the Jupyter Notebook

Accompanying Notebook:

[`trace_diagnosis_independent_run_and_evaluate.ipynb`](trace_diagnosis_independent_run_and_evaluate.ipynb)

### 9.1 Location and Paths

Place the Notebook in the project root containing `independent_apps/`. If it is located elsewhere, set `PROJECT_ROOT_OVERRIDE` in Section 1.

### 9.2 Recommended Execution Order

1. **Section 1:** Check the project path and Python kernel.
2. **Section 2:** Select `DATASET`, the model, API configuration, input/output paths, and common parameters.
3. **Section 3:** Configure the selected dataset's specific parameters.
4. **Sections 4–5:** Construct graph, checkpoint, and evaluation paths and validate the parameters.
5. **Section 6:** Enable `RUN_CONVERSION=True` if a new graph is needed.
6. **Section 7:** Inspect graph counts, nodes, edges, and edge types.
7. **Section 8:** Enable `RUN_DIAGNOSIS=True` to diagnose traces. This stage makes model API requests.
8. **Section 9:** Inspect checkpoint status and failed records.
9. **Section 10:** Enable `RUN_EVALUATION=True` to evaluate saved predictions.
10. **Section 11:** View evaluation metrics and previous results for the same dataset.

`RUN_CONVERSION`, `RUN_DIAGNOSIS`, and `RUN_EVALUATION` are all `False` by default. Run the configuration and validation cells before enabling the required stages individually to avoid unintended model requests.

### 9.3 Common Notebook Variables

| Variable | Purpose |
|---|---|
| `DATASET` | Select one of the five dataset IDs. |
| `MODEL_ID` | Diagnosis model ID; `None` uses the API configuration or project default. |
| `API_CONFIG` | External API configuration JSON path. |
| `PROXY` | HTTP proxy; `None` uses the default setting, and an empty string clears the explicit proxy. |
| `INPUT_OVERRIDE` | Override the default dataset input path. |
| `OUTPUT_ROOT` | Notebook output root directory. |
| `GRAPH_OVERRIDE` | Override the graph path. |
| `CHECKPOINT_OVERRIDE` | Specify an existing checkpoint path. |
| `EVALUATION_OVERRIDE` | Override the evaluation JSON path. |
| `EXPERIMENT_TAG` | Experiment label; use different labels for different experiment conditions. |
| `END` | Number of records to diagnose; `None` uses the full selected scope. |
| `GRAPH_BUILD_LIMIT` | Graph conversion record limit, distinct from `END`. MAADBench builds a full graph index. |
| `REBUILD_GRAPH` | Rebuild an existing graph. Do not rebuild at the same path when a corresponding checkpoint exists. |
| `RUN_CONVERSION` | Enable graph conversion. |
| `RUN_DIAGNOSIS` | Enable diagnosis. |
| `RUN_EVALUATION` | Enable evaluation. |
| `CASCADE_ENABLED` | Enable cascade inspection. |
| `CASCADE_CALL_MODE` | `combined` / `separate`. |
| `SEPARATE_ORDER` | Separate-mode call order for all three benchmarks; see Section 4.1. |
| `TRAVERSAL_MODE` | `auto` / `bfs` / `dfs`. |
| `PROMPT_CONTEXT_POLICY` | Upstream prompt context selection policy. |
| `MAX_CAUSES` | Maximum number of candidate causes retained. |
| `MAX_PROMPT_UPSTREAM_CHARS` | Upstream context character budget. |
| `NO_GROUND_TRUTH` | When `True`, exclude the top-level graph `ground_truth` field from model-visible data. |
| `INCLUDE_EVAL_LABELS` | Save evaluation labels in the prediction/checkpoint record for auditing; disabled by default. |
| `EDGE_TYPES` | Select graph edge types; see Section 5 for the available subsets. |

### 9.4 Output Paths

The Notebook uses the following default structure:

```text
outputs/
└── notebook_independent/
    ├── graphs/
    │   └── <dataset>/
    │       └── <graph-configuration>.jsonl
    └── runs/
        └── <dataset>/
            └── <experiment-id>/
                ├── predictions.json
                └── evaluation.json
```

`predictions.json` is the diagnosis checkpoint, and `evaluation.json` is the evaluation report. MAADBench also produces official evaluation directories, manifests, and action-level detail files.

## 10. Checkpoints, Resumption, and Result Interpretation

- Resume from an existing checkpoint only when the model, graph, and diagnosis configuration match.
- Use a new checkpoint path when changing the model, graph edge set, cause state, diagnosis mode, separate order, or MAADBench split. Verify the experiment settings before reusing a manually selected checkpoint.
- Partial runs such as `END=2` are intended for workflow checks, not full-dataset results.
- Inspect `coverage`, `evaluation_status`, the evaluated sample count, and the split during evaluation.
- `SUCCESS`, `PARTIAL`, and `FAILED` are execution statuses, not measures of diagnostic accuracy.

## 11. Evaluation Metrics

| Dataset | Main metrics | Description |
|---|---|---|
| Who&When | Agent Accuracy, Step Accuracy | Accuracy of agent and step localization, respectively. |
| TRAIL | Category F1, Location Accuracy, Joint | Error category, location, and joint diagnosis performance, respectively. |
| MAADBench | F1, Accuracy, AUC, Balanced Accuracy | Action-level anomaly detection metrics, with additional direct error localization and threshold-policy comparisons. |

Evaluation units and metric definitions differ across datasets. Compare numerical results only under matching dataset, split, threshold policy, score source, and coverage conditions, where applicable.

## 12. Usage Notes

1. Start with a small `END` value to verify graph, checkpoint, and evaluation paths.
2. Regenerate the graph and use a separate checkpoint when changing the graph edge set.
3. Set `NO_GROUND_TRUTH=True` to exclude the top-level task reference answer (`ground_truth`). Keep `INCLUDE_EVAL_LABELS=False` unless labels are needed in saved records. This option does not remove references embedded in raw trace text.
4. `MAAD_SCOPE=all` diagnoses all graph records. Use `official_test` to diagnose only the official test split.
5. The `oracle` threshold uses evaluation labels to select the threshold and is suitable only as an oracle comparison. Explicitly report the threshold policy used for primary results.
6. Set `MAAD_OFFICIAL_ROOT` if the official MAADBench evaluation utilities cannot be located automatically.
7. After changing `EDGE_TYPES` or `SEPARATE_ORDER`, rerun Sections 4–5 of the Notebook. Do not manually reuse checkpoints from a different configuration.

## 13. Offline Tests

Run the included CLI and configuration tests without
benchmark data, API credentials, or model requests:

```sh
python -m unittest discover -s tests -v
```

These tests validate CLI arguments and configuration without running diagnosis.

## 14. Full Benchmark Runner (API-Config-Driven)

The repository includes a Python runner for executing the selected benchmark datasets with one or more model configurations. A separate `.sh` launcher is not required; the same Python script can be used on Linux and Windows.

Place `run_all_benchmarks_api_config.py` in the project root, beside `independent_apps/`.

### 14.1 Model Selection Through API Config Files

The runner reads the `model`, `api_key`, and `base_url` fields from each API configuration file using the project's API-config loader.

By default, the runner automatically discovers these filenames in the project root:

```text
api_config.json
api_config1.json
api_config2.json
api_config3.json
...
```

`api_config.example.json` is not selected. Each discovered configuration file represents one complete pass over the datasets listed in `RUN_DATASETS`:


Automatic discovery can be replaced with an explicit selection near the top of the runner:

```python
# Default: automatically discover api_config.json and numbered variants.
API_CONFIG_FILES = None

# Alternatively, uncomment ONE of the following assignments:
# API_CONFIG_FILES = ["api_config2.json"]
# API_CONFIG_FILES = ["api_config1.json", "api_config2.json"]
```

Relative paths are resolved from the project root. Absolute paths are also accepted. If the files are stored outside the project root, specify their absolute paths in `API_CONFIG_FILES`.

### 14.2 API Config Format

Each file must contain all three fields:

```json
{
  "api_key": "<YOUR_API_KEY>",
  "base_url": "https://your-api-endpoint/v1",
  "model": "your-model-id"
}
```

- `api_key`: API credential used by the diagnosis process.
- `base_url`: API-compatible endpoint used by the diagnosis process.
- `model`: Model identifier passed to the diagnosis CLI for this run.

The `model` field is required by this batch runner. The underlying CLI may support a default model in other usage modes, but this runner needs an explicit model in each file to identify and separate the corresponding experiment.

The API key is loaded from the file but is never printed in the console or included in output-directory names. Do not commit real API configuration files; `.gitignore` excludes `api_config*.json`.

### 14.3 Dataset Selection and Paths

By default, `RUN_DATASETS` contains all five dataset splits:

```python
RUN_DATASETS = [
    "who_when_algorithm",
    "who_when_handcrafted",
    "trail_gaia",
    "trail_swe_bench",
    "maadbench",
]
```

Edit this list if only a subset of datasets is required. The per-dataset diagnosis and evaluation settings remain defined in `DATASET_CONFIGS`; adding another API config does not change those settings.

The script should be placed in the project root. The default data root is also the project root. If the benchmark data is stored elsewhere, set `DATA_ROOT_OVERRIDE` near the top of the script, or set the environment variable before execution:

```bash
export TRACE_DIAGNOSIS_DATA_ROOT="/path/to/benchmark-data"
```

That directory should contain the expected `Who&When/`, TRAIL Parquet files, and `Data/gpt-4.1/` layout. If the Python runner is stored outside the project root, set `PROJECT_ROOT_OVERRIDE` to the directory containing `independent_apps/`.

### 14.4 Dry Run and Full Execution

`DRY_RUN = True` is the default. A dry run validates the API config files, dataset paths, and dataset-specific CLI arguments, and prints the planned commands. It does not make model API requests or create graph, checkpoint, or evaluation files. The API config files and input datasets must still exist.

After checking the printed model identifiers, endpoints, paths, and commands, change:

```python
DRY_RUN = False
```

Then run from the project root:

```bash
conda activate trace-diagnosis
python run_all_benchmarks_api_config.py
```

The runner converts a dataset to graphs if its expected graph file is missing, runs diagnosis with the API config assigned to that model, and evaluates the saved predictions when `RUN_EVALUATION = True`. Diagnosis makes model API requests and may incur charges.

### 14.5 Proxy

No proxy is assumed by default. If the machine requires an HTTP proxy, set it before launching:

```bash
export TRACE_DIAGNOSIS_PROXY="http://127.0.0.1:7890"
```

Alternatively, assign the proxy URL to `PROXY` near the top of the Python script. Use the address and port of a proxy running on the machine executing the script.

### 14.6 Outputs and Resumption

Graph files are shared across model runs because graph conversion is dataset-dependent rather than model-dependent. Prediction checkpoints and evaluation reports are isolated by dataset, model identifier, API-config filename, endpoint fingerprint, experiment tag, and diagnosis settings.

The output structure is:

```text
outputs/
└── notebook_independent/
    ├── graphs/
    │   └── <dataset>/
    │       └── all_edges__full.jsonl
    └── runs/
        └── <dataset>/
            └── <experiment-tag>_<model>_<api-config>_<run-id>/
                ├── predictions.json
                └── evaluation.json
```

Re-running the same configuration resumes its matching checkpoint. Different API config files have separate run directories, even if they specify the same model identifier. Keep the experiment tag and dataset settings unchanged when resuming an interrupted run. Change `EXPERIMENT_TAG` when starting a new experiment that should not reuse previous checkpoints.

Before reporting results, inspect `coverage`, `evaluation_status`, and the evaluated sample count in each `evaluation.json`.
