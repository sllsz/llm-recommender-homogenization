# Do Zero-Shot LLM Recommenders Homogenize Users?

A feedback-loop study of prompted LLM rankers. Shuzhou (Shirley) Li, SI 671 Data Mining, University of Michigan, Fall 2026.

Simulated users with preferences learned from real Amazon Books ratings interact with five recommenders for 10 cycles: a random reference, a popularity recommender, matrix factorization retrained every cycle, a zero-shot LLM ranker (Llama 3.1 8B Instruct), and the same LLM with a diversity instruction. After each cycle the notebook measures intra-user diversity, inter-user similarity, catalog coverage, exposure concentration, accuracy, popularity bias, and prompt-position bias.

Section 8 of the notebook adds three experiments: a single-round check against users' real next books, an order-averaged Llama ranker (three shuffled prompts per decision, combined by Borda count), and the two LLM conditions repeated with Mistral 7B Instruct v0.3 and Gemma 2 9B Instruct. It ends with a candidate-level test of whether each ranker favors the genres in the user's history. Section 9 draws simplified versions of the main figures for the presentation.

## Models

All models are called through DeepInfra's OpenAI-compatible API at temperature 0.

| Model | Model ID |
|---|---|
| Llama 3.1 8B Instruct | `meta-llama/Meta-Llama-3.1-8B-Instruct` |
| Mistral 7B Instruct v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` |
| Gemma 2 9B Instruct | `google/gemma-2-9b-it` |

Qwen 2.5 7B Instruct was planned as one of the additional models, but in a format test on December 11, 2026 it returned empty answers to every test prompt through the API, so Gemma 2 9B was used instead.

**Course submission.** The version submitted for SI 671 is the commit linked in the final report (December 11, 2026). Later commits are continued work after the course.

## Files

| File | What it does |
|---|---|
| `prep_amazon_books.py` | Reduces the Amazon Reviews 2023 Books files to a 3,000-book catalog and writes `data_books/` |
| `SI671_LLM_Homogenization.ipynb` | Fits the ground-truth model, runs every simulation, computes the metrics, and draws the figures for the report and for the presentation (`results/figs/slides/`) |
| `results/` | Metrics tables, figures, simulation logs, and the cache of every LLM response from the reported run (the cache stores only the model's answers, keyed by a hash of the prompt) |
| `requirements.txt` | Python packages |

## Inspect without running

You do not need to run anything to check the results. `SI671_LLM_Homogenization.html` is the executed notebook with every output and figure, and `results/` holds all metrics tables, figures, and simulation logs from the reported run.

## How to run

1. Download two files from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io) (McAuley Lab, UC San Diego) into this folder. Do not unzip them. Both are listed in `.gitignore`, so they are never committed.
   - 5-core rating-only Books ratings (`Books.csv.gz`): https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Books.csv.gz
   - Books item metadata (`meta_Books.jsonl.gz`, several GB): https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Books.jsonl.gz
2. Set up Python 3.10 or later:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Prepare the data (about one minute on a laptop). This writes `data_books/` (also ignored by git) and prints a summary of every filtering step:
   ```
   python prep_amazon_books.py
   ```
4. Set the API key variable before starting Jupyter. **To reproduce the reported results, no API account or payment is needed.** The finished simulation runs in `results/logs/` are reused and every LLM answer used for the reported results is in the cache, so any placeholder value works and the notebook makes no API calls:
   ```
   export DEEPINFRA_API_KEY="cache-only"
   ```
   A real key is only needed for prompts that are not in the cache, for example after changing the models, the prompt, or the number of users, or after deleting `results/logs/` to re-simulate from scratch. The model, endpoint, and key variable are set in the `CFG` dictionary at the top of the notebook. The notebook prints "LLM calls made this session: 0" when everything came from the cache.
5. Open the notebook and run all cells:
   ```
   jupyter notebook SI671_LLM_Homogenization.ipynb
   ```

Every LLM response is cached in `results/llm_cache.jsonl`, keyed by the model and the exact prompt. With the cache from this repository in place, re-running the notebook reproduces every reported result without any API calls, even if a model is later updated or retired. Finished simulation runs are saved under `results/logs/` and skipped on a re-run.

Running everything from scratch makes about 317,000 LLM calls (80,000 for the main study and the robustness runs, and 237,000 for Section 8) and took about two hours on a laptop.

## Data

The Amazon review data is not redistributed here. Please download it from the McAuley Lab and cite:

Hou, Y., Li, J., Fu, X., He, Z., Yan, A., Chen, X., and McAuley, J. (2024). Bridging Language and Items for Retrieval and Recommendation: Benchmarking LLMs as Semantic Encoders. arXiv:2403.03952.
