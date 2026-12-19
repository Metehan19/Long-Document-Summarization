# Long Document Summarization with Local Qwen

**NLP Project III · Metehan Durakoğlugil · Çukurova University**

[Notebook](notebooks/Summarization_Clean.ipynb) · [Technical report (3 pages)](reports/report.pdf) · [Results](csv/results.csv) · [Fact checks](csv/facts.csv)

I compared three ways to summarize *Lost in the Middle* with a 3,072-token context window. The paper contains 6,632 tokens. The authors’ abstract is held out for evaluation. The prefix baseline scored highest on all three ROUGE measures. Map-Reduce with a 1,500-token limit retained four of the nine selected facts, one more than either alternative.

## Review the experiment

The notebook contains saved outputs. Sections 1–5 cover the input, paragraph boundaries, scores, summaries and evidence. Sections 6 and 7 compare two chunk limits on the same introduction. Section 8 changes the order of the Map notes. Section 9 contains the ten selected defense questions with tables and examples.

The Python scripts in [src](src) read the source and reference from [data](data). All inference runs through Ollama on the local machine. The repository contains the results and inputs. It does not include model weights.

## Run locally

Use Python 3.12 and install the Ollama model listed below. The tokenizer reads the local model file even when replaying saved results.

### Windows PowerShell

Run from the directory containing this README. Skip installation if the selected environment already has these packages and the model.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama list
# Only if the tag is missing
ollama pull qwen3:4b-instruct
.\.venv\Scripts\python.exe src/check.py
```

In VS Code use Select Kernel → Python Environments → the environment above. No PowerShell activation is needed. The regular Ollama application must be running for new generations. The default address is 127.0.0.1:11434. If necessary, launch `ollama serve` in another terminal when no server is running. For a nonstandard local port set P3_PORT before starting Python. For a custom model store set OLLAMA_MODELS to the models folder containing manifests and blobs.


### Notebook modes

- **Live inference** is the submitted setting. With `LIVE = True`, sections 6 and 7 generate summaries for the same introduction at limits of 350 and 600 tokens. Run section 6 before section 7. Section 8 makes one fresh Reduce call using the stored full-paper notes.
- **Saved replay** uses `LIVE = False` in the first code cell. Rerun the setup cell and execute the notebook in order. It recomputes ROUGE for stored responses without contacting a running Ollama server. Section 9 is a static record of the original experiments.
- **Full reproduction** runs with `python src/run.py` from the project root. It makes one warm-up request and 22 generation calls, then writes JSON and CSV files to a new timestamped directory under `results/`. Existing results remain unchanged.

## Results

| Input | Method | Pieces | ROUGE-1 | ROUGE-2 | ROUGE-L | Seconds |
|---|---|---:|---:|---:|---:|---:|
| Opening only | Prefix | 1 | 41.78 | 17.93 | 23.97 | 3.139 |
| All sections | MR 1500 | 5 | 27.84 | 5.90 | 14.65 | 14.786 |
| All sections | MR 2500 | 3 | 36.43 | 17.23 | 23.79 | 10.394 |
| Introduction | MR 350 | 5 | 31.76 | 6.12 | 16.22 | 9.547 |
| Introduction | MR 600 | 3 | 34.72 | 6.99 | 18.06 | 7.449 |

The opening contains the authors’ overview, which helps lexical overlap. MR 1500 retained four checklist items, while the prefix and MR 2500 retained three each. In both full runs, the first note incorrectly attached 56.1% to middle-position accuracy. This was the closed-book score. The final summaries inherited the error. These are unedited model outputs.

The order experiment reuses MR 1500 notes in order 4, 2, 3, 5, 1. The new Reduce call took 3.470 s. Its scores are 29.72, 4.98 and 15.48. Its runtime excludes generating the original five notes.

### Why introduction scores and times vary

The table above and the report’s main comparison use the warmed run in [results.json](results/results.json). The notebook displays a separate run on the same introduction. Both runs use the same paragraph boundaries and reference abstract.

| Recorded run | MR 350 ROUGE-1 | MR 600 ROUGE-1 | MR 350 seconds | MR 600 seconds |
|---|---:|---:|---:|---:|
| Main experiment | 31.76 | 34.72 | 9.547 | 7.449 |
| [Repeat](results/live_repeat.json) | 33.94 | 39.72 | 57.090 | 7.024 |
| Notebook sections 6–7 | 33.94 | 39.72 | 16.946 | 8.401 |

The first request in the repeat includes loading the model. The notebook and the repeat produced identical introduction summaries, but their measured times differ. New runs may vary with software, hardware and model state. The shuffled order produced 30.11, 6.50 and 17.92 on repeat. This variation limits what we can conclude about order from a single comparison.

## Code walkthrough

- **src/project.py** holds all prompts, generation settings, chunking, baseline, Map, Reduce and the shuffle experiment. A greedy split preserves complete blocks, with no overlap. The code raises a clear error if one block exceeds the selected cap. For this source the longest block is 311 tokens. If combined notes exceed the budget, use a staged reduction for a future larger input.
- **src/qwen_tokens.py** reads the local Qwen GGUF v3 byte-pair merge list and applies Qwen pre-tokenization to ordinary text. No model weights are copied. The measured prompt count exceeded the plain text count by eight template tokens on every scored request. A conservative 32-token allowance and the generation budget are reserved before inference.
- **src/metrics.py** implements ROUGE-1, ROUGE-2 and ROUGE-L. Lowercase alphanumeric words, no stemming. F1 × 100 equals 200 times clipped matches divided by the combined number of units. For ROUGE-L the match count is the longest common subsequence length. This is sentence-independent ROUGE-L over the two complete strings.
- **src/display_results.py** formats notebook tables and the chart. **src/run.py** creates the complete experiment. **src/check.py** tests the split, stored scores, token counts, budgets and known scoring examples.
- **results/results.json** contains settings, input hash, intermediate notes, final texts, timings, prompt counts and scores. **csv/results.csv** is the compact comparison.
- **csv/facts.csv** is an AI-assisted qualitative review. Each location is a supporting paragraph, counted from one in data/document.txt. Thirds use the token offsets of these paragraphs. A one requires the stated meaning, including required numbers. A range of 10–30 does not name the 20 condition. A score for query placement requires the contrast between retrieval and QA. For each Map column, the complete set of notes is checked. A repeated result can be recovered from the introduction. This is not a controlled test of position or a human gold annotation.

## Run configuration

Python 3.12.5, Ollama 0.40.5, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), qwen3:4b-instruct Q4_K_M. Local model layer SHA-256 `85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9`.

The model metadata reports 262,144 tokens. This experiment intentionally uses num_ctx 3072 on every call. Seed 42, temperature 0.1, top_p 0.9, top_k 40, min_p 0.0, repeat_penalty 1.0, num_predict 380 for Map and 340 for the prefix and Reduce. A warm-up with a five-token limit is excluded. Other sampling options use the installed Ollama defaults. Word counts in the prompts are soft targets. A 190-token Map pilot hit its cap and was discarded. Only complete responses from the final configuration are reported.

## Source and attribution

Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni and Percy Liang (2024). [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/). Transactions of the Association for Computational Linguistics, 12, 157–173. [DOI](https://doi.org/10.1162/tacl_a_00638). © 2024 Association for Computational Linguistics. Article text distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**data/document.txt** adapts the English prose in sections 1–7 of the [published PDF](https://aclanthology.org/2024.tacl-1.9.pdf). It excludes front matter, the abstract, page furniture, footnotes, graphics, tables, captions, acknowledgments, references and appendices. PDF line breaks, selected hyphenation and paragraph boundaries were normalized. **data/reference.txt** contains the authors’ abstract with normalized line breaks. It was used only for evaluation. In the introduction test the same abstract is a proxy, since there is no separate reference for the excerpt.

AI assistance supported data preparation, programming, testing, interpretation and writing. The local model generated all summaries evaluated here.
