"""Экспорт готового гибрида из локальных данных, без Ollama/S3/Jupyter/test-оценки."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from search_pipeline import (
    METHOD_NAME, SearchError, SearchPipeline, build_brand_text, build_color_text,
    catalog_signature, clean_text, file_sha256,
)


PROJECT_DIR = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise SearchError(message)


def build_catalog(raw_path, pool_path):
    """Воспроизводит очистку и объединение вариантов из тетради."""
    raw = pd.read_parquet(raw_path)
    fields = ["imt_name", "description", "subj_root_name", "subj_name", "brand_name"]
    required = {"imt_id", "nm_id", "nm_colors_names", *fields}
    require(required.issubset(raw.columns), "В исходном каталоге не хватает колонок.")
    require(raw[["imt_id", "nm_id"]].notna().all().all(), "Пропуски идентификаторов в raw.")
    roots = raw["subj_root_name"].astype("string").fillna("").str.strip()
    mask = roots.isin(["Одежда", "Обувь"])
    variants = raw.loc[mask].copy()
    variants["_source_position"] = np.flatnonzero(mask.to_numpy())
    for column in fields:
        variants[column] = variants[column].astype("string").fillna("").map(clean_text)
    variants["colors"] = variants["nm_colors_names"].map(
        lambda value: sorted({
            color.strip() for color in clean_text(value).casefold().replace("ё", "е").split(",")
            if color.strip()
        })
    )
    variants["_description_length"] = variants["description"].str.len()
    require(
        variants.groupby("imt_id")["subj_root_name"].nunique().le(1).all(),
        "У карточки обнаружены разные корневые категории.",
    )
    ranked = variants.sort_values(
        ["imt_id", "_description_length", "nm_id", "_source_position"],
        ascending=[True, False, True, True],
    )
    values = ranked[["imt_id", *fields]].copy()
    values[fields] = values[fields].replace("", pd.NA)
    cards = values.groupby("imt_id", sort=True)[fields].first().fillna("")
    attributes = ranked.groupby("imt_id", sort=True).agg(
        variants_count=("nm_id", "nunique"),
        source_rows_count=("nm_id", "size"),
        colors=("colors", lambda lists: sorted({color for colors in lists for color in colors})),
    )
    cards = cards.join(attributes).reset_index()
    cards["has_description"] = cards["description"].ne("")
    cards = cards.loc[~(cards["imt_name"].eq("") & cards["description"].eq(""))].copy()

    def product_text(row):
        parts, seen = [], set()
        for column in ["imt_name", "subj_name", "description"]:
            text = row[column]
            if text and text.casefold() not in seen:
                parts.append(text)
                seen.add(text.casefold())
        return ". ".join(parts)

    cards["product_text"] = cards.apply(product_text, axis=1)
    # Из файла пула берём исключительно идентификаторы.
    pool = pd.read_parquet(pool_path, columns=["imt_id"])
    require(pool["imt_id"].notna().all(), "Пустой идентификатор в пуле.")
    cards = cards.loc[cards["imt_id"].isin(set(pool["imt_id"]))].sort_values(
        "imt_id"
    ).reset_index(drop=True)
    cards["product_text_brand"] = [
        build_brand_text(text, brand)
        for text, brand in zip(cards["product_text"], cards["brand_name"])
    ]
    cards["product_text_colors"] = [
        build_color_text(text, colors)
        for text, colors in zip(cards["product_text"], cards["colors"])
    ]
    return cards


def prepare(data_dir, output_dir):
    sources = {
        "raw": data_dir / "wb_products_raw_sample.parquet",
        "pool": data_dir / "wb_products_dedup.parquet",
        "color_cache": data_dir / "embeddings" / "bge_m3_colors_catalog.npz",
        "protocol": data_dir / "evaluation" / "final_test" / "evaluation_protocol.json",
    }
    for path in sources.values():
        require(path.is_file(), f"Нет локального файла: {path}")
    protocol = json.loads(sources["protocol"].read_text(encoding="utf-8"))
    require(protocol["primary_method"] == METHOD_NAME, "В протоколе выбрана другая модель.")
    require(protocol["rrf_rank_constant"] == 60, "Константа RRF отличается от выбранной.")
    require(protocol["rrf_weights"] == {"lexical": 1.0, "semantic": 1.0}, "Изменены веса RRF.")
    source_checksums = {key: file_sha256(path) for key, path in sources.items()}
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        existing = SearchPipeline.load(output_dir)
        require(existing.metadata["source_sha256"] == source_checksums,
                "Исходники изменились. Сохраните прежний комплект перед новым экспортом.")
        print(f"Готовый комплект проверен: {output_dir}")
        return existing
    require(not output_dir.exists() or not any(output_dir.iterdir()),
            f"Каталог {output_dir} не пуст, но не содержит завершённого комплекта.")
    print("Подготовка каталога из raw и идентификаторов пула…", flush=True)
    catalog = build_catalog(sources["raw"], sources["pool"])
    require(len(catalog) == protocol["catalog_size"], "Изменился размер каталога.")
    signatures = {
        column: catalog_signature(catalog, column)
        for column in ["product_text", "product_text_brand", "product_text_colors"]
    }
    require(signatures["product_text"] == protocol["catalog_signature"],
            "Исходные тексты не совпадают с зафиксированными в тетради.")
    require(signatures["product_text_colors"] == protocol["color_catalog_signature"],
            "Тексты с цветами не совпадают с зафиксированными.")
    with np.load(sources["color_cache"], allow_pickle=False) as cache:
        bge = json.loads(cache["metadata"].item())
        require(np.array_equal(cache["imt_id"], catalog["imt_id"].to_numpy()),
                "Порядок карточек не совпадает с порядком эмбеддингов.")
        embeddings = cache["embeddings"].copy()
    for key, value in protocol["bge"].items():
        if key != "product_text_template":
            require(bge.get(key) == value, f"Параметр модели {key} отличается от протокола.")
    require(bge["product_text_template"] == protocol["color_text_template"],
            "Не совпадает семантический шаблон.")
    require(bge["catalog_signature"] == signatures["product_text_colors"],
            "Кэш относится к другим текстам.")
    params = dict(protocol["lexical_params"])
    params["dtype"] = np.dtype(params["dtype"]).type
    params["ngram_range"] = tuple(params["ngram_range"])
    vectorizer = TfidfVectorizer(**params)
    matrix = vectorizer.fit_transform(catalog["product_text_brand"]).tocsr()
    metadata = {
        "schema_version": 1,
        "method": METHOD_NAME,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_size": len(catalog),
        "lexical_feature_count": matrix.shape[1],
        "sklearn_version": sklearn.__version__,
        "lexical_params": protocol["lexical_params"],
        "brand_text_template": protocol["brand_text_template"],
        "bge": bge,
        "rrf_rank_constant": protocol["rrf_rank_constant"],
        "rrf_weights": protocol["rrf_weights"],
        "tie_break": "imt_id_ascending",
        "text_signatures": signatures,
        "source_sha256": source_checksums,
    }
    # Полный комплект сначала готовится во временной папке.
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=output_dir) as staging_name:
        staging = Path(staging_name)
        catalog.to_parquet(staging / "catalog.parquet", index=False)
        np.save(staging / "catalog_embeddings.npy", embeddings, allow_pickle=False)
        sparse.save_npz(staging / "tfidf_matrix.npz", matrix)
        joblib.dump(vectorizer, staging / "tfidf_vectorizer.joblib", compress=3)
        metadata["files"] = {
            name: file_sha256(staging / name)
            for name in ["catalog.parquet", "catalog_embeddings.npy", "tfidf_matrix.npz", "tfidf_vectorizer.joblib"]
        }
        (staging / "manifest.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pipeline = SearchPipeline.load(staging)
        require(np.array_equal(pipeline.embeddings, embeddings), "Изменились экспортированные векторы.")
        restored = pipeline.vectorizer.transform(pipeline.catalog["product_text_brand"])
        difference = (restored - matrix).tocsr()
        require(
            not difference.nnz or np.max(np.abs(difference.data)) <= 1e-7,
            "Изменились веса TF-IDF после экспорта.",
        )
        for name in metadata["files"]:
            (staging / name).replace(output_dir / name)
        (staging / "manifest.json").replace(manifest_path)
    print(f"Сохранён комплект: {output_dir}")
    print(f"Карточек: {len(catalog)}; признаков TF-IDF: {matrix.shape[1]}")
    print(f"Размер комплекта: {sum(f.stat().st_size for f in output_dir.iterdir() if f.is_file()) / 1024**2:.2f} МиБ")
    print("Ollama, S3 и MLflow не вызывались. Метрики test не пересчитывались.")
    return SearchPipeline.load(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "data" / "app")
    args = parser.parse_args()
    try:
        prepare(args.data_dir.resolve(), args.output_dir.resolve())
    except (SearchError, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Ошибка подготовки: {error}\n")


if __name__ == "__main__":
    main()
