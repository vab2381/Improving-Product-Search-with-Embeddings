# Semantic Product Search

[Русская версия](README_RU.md) · [Russian notebook](semantic_product_search_RU.ipynb) · [English notebook](semantic_product_search_EN.ipynb)

## Business objective

The project aims to improve search relevance in a clothing and footwear catalog. It compares lexical, vector, and hybrid retrieval for short queries, including requests that specify a brand or color. The primary criterion, **NDCG@10**, accounts for both graded relevance and position in the results.

## Machine learning task

This is retrieval and ranking of product cards for a text query. NDCG@10 uses graded relevance from 0 through 3. Binary metrics treat grades 2 and 3 as relevant.

## Data and evaluation design

The 200,000-row source was prepared into **48,376 clothing and footwear cards**. Variants are grouped by card identifier because judgments attach to the card. The controlled comparison uses **4,256 cards** in the assessor pool. This reduces the share of returned items treated as nonrelevant because they lack labels. Model selection uses **140 validation queries**, followed by a separate 300-query test. Relevance grades 2–3 count as positive for binary metrics, and NDCG retains the graded 0–3 scale.

## Experiments

1. **Lexical and vector baselines.** TF-IDF, BGE-M3, and EmbeddingGemma 2 were compared on the same pool. BGE-M3 reached validation NDCG@10 of 0.4058 versus 0.3875 for TF-IDF.
2. **Attribute enrichment.** Brand was added to lexical representation and color to vector inputs. Each was evaluated separately with examples where the attribute affected ranking. Paired bootstrap resampling over queries quantified the uncertainty of the gains.
3. **Hybrid ranking.** RRF combines card positions from the two rankings. The enriched hybrid led nine configurations at validation NDCG@10 of 0.5195 and was fixed before the test. Experiment parameters and metrics were recorded in MLflow, and retrieval logic is available in a separate module.

## Held-out results

On **300 test queries**, the leading configuration was a Reciprocal Rank Fusion (RRF) hybrid combining **brand-enriched TF-IDF** with **color-enriched BGE-M3**.

| Configuration | Test NDCG@10 |
| --- | ---: |
| Original TF-IDF | 0.3976 |
| Original BGE-M3 | 0.4277 |
| Original RRF hybrid | 0.4485 |
| BGE-M3 with color attributes | 0.4777 |
| RRF with brand-aware TF-IDF and color-aware BGE-M3 | **0.5371** |

The chosen hybrid reached **Recall@10 of 0.6522** and **HitRate@10 of 0.7500** in the labeled evaluation area.

The notebooks include saved aggregate results from the original runs. Source records and private environment details are omitted.

![Evaluation metrics for the search configurations](results.png)

## Interpretation

The observed result favors the hybrid as a candidate for broader evaluation. The queries are synthetic, judgments are incomplete, and the evaluation pool is smaller than the prepared catalog. A practical assessment would use live queries and judgments across the full catalog. Retrieved cards can also represent multiple variants, so card relevance does not establish color availability.

**Tools.** TF-IDF, BGE-M3, EmbeddingGemma 2, scikit-learn, MLflow, and Streamlit.

## Running the interface locally

Install dependencies from `requirements-app.txt`. Artifact preparation requires the raw and deduplicated Parquet catalogs, the BGE-M3 color embedding cache, and the JSON evaluation protocol. The script validates these inputs and exports the catalog, embeddings, TF-IDF matrix, vectorizer, and manifest.

```bash
python prepare_app_artifacts.py --data-dir data --output-dir data/app
streamlit run app.py
```

`CALMFRUITS_ARTIFACT_DIR` points to the prepared bundle, and `OLLAMA_URL` points to an Ollama instance serving the BGE-M3 model. Obtain the input artifacts separately.

## Project materials

- [English notebook](semantic_product_search_EN.ipynb)
- [search_pipeline.py](search_pipeline.py)
- [app.py](app.py)
- [App artifact preparation](prepare_app_artifacts.py), [experiment settings](models_config.json), and [UI dependencies](requirements-app.txt).
- [MLflow experiment checker](check_mlflow.py) reads tracking settings from the environment or a local `.env` file.
