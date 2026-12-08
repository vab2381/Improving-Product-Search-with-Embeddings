"""Загрузка артефактов и поиск TF-IDF brand + BGE-M3 colors через Ollama."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from html import unescape
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
import sklearn


DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "data" / "app"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
METHOD_NAME = "RRF: TF-IDF brand + BGE-M3 colors"


class SearchError(RuntimeError):
    """Ошибка подготовки или выполнения поиска, понятная пользователю."""


def clean_text(value):
    """Та же очистка HTML и пробелов, что в исследовательской тетради."""
    if pd.isna(value):
        return ""
    text = unescape(str(value))
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(
        r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>",
        " ", text, flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return re.sub(r"\s+", " ", text).strip()


def build_brand_text(product_text, brand_name):
    """Добавляет бренд по тому же правилу нормализованного совпадения."""
    def normalized(value):
        return re.sub(
            r"[\W_]+", " ", clean_text(value).casefold().replace("ё", "е")
        ).strip()

    brand = clean_text(brand_name)
    key = normalized(brand)
    if not key or f" {key} " in f" {normalized(product_text)} ":
        return product_text
    return f"{product_text}. {brand}"


def build_color_text(product_text, colors):
    return f"{product_text}. Цвета: {', '.join(colors)}" if len(colors) else product_text


def catalog_signature(catalog, text_column):
    records = [
        [int(item_id), text]
        for item_id, text in catalog[["imt_id", text_column]].itertuples(
            index=False, name=None
        )
    ]
    return hashlib.sha256(json.dumps(
        records, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_scores(scores):
    scores = np.asarray(scores).ravel()
    if not np.isfinite(scores).all() or np.any(np.abs(scores) > 1 + 1e-5):
        raise SearchError("Получены некорректные значения сходства.")
    return np.clip(scores, -1.0, 1.0)


def ranks_from_scores(scores):
    """Ранги 1..N; при ничьей сохраняет порядок каталога по imt_id."""
    positions = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[positions] = np.arange(1, len(scores) + 1)
    return ranks


@dataclass(frozen=True)
class SearchPipeline:
    catalog: pd.DataFrame
    vectorizer: object
    lexical_matrix: sparse.csr_matrix
    embeddings: np.ndarray
    metadata: dict

    @classmethod
    def load(cls, artifact_dir=DEFAULT_ARTIFACT_DIR):
        """Читает только локальные артефакты, без fit и без сетевых запросов."""
        directory = Path(artifact_dir).resolve()
        manifest = directory / "manifest.json"
        if not manifest.is_file():
            raise SearchError(
                "Артефакты приложения не подготовлены. Выполните "
                "python prepare_app_artifacts.py из папки проекта."
            )
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if metadata.get("schema_version") != 1 or metadata.get("method") != METHOD_NAME:
            raise SearchError("Неподдерживаемая конфигурация артефактов приложения.")
        if (
            metadata.get("rrf_rank_constant") != 60
            or metadata.get("rrf_weights") != {"lexical": 1.0, "semantic": 1.0}
            or metadata.get("tie_break") != "imt_id_ascending"
        ):
            raise SearchError("Параметры RRF отличаются от выбранной конфигурации.")
        if metadata.get("sklearn_version") != sklearn.__version__:
            raise SearchError(
                "Версия scikit-learn отличается от версии экспорта. "
                "Используйте окружение проекта."
            )
        expected_files = {
            "catalog.parquet", "catalog_embeddings.npy",
            "tfidf_vectorizer.joblib", "tfidf_matrix.npz",
        }
        if set(metadata.get("files", {})) != expected_files:
            raise SearchError("Неполный список файлов в manifest.json.")
        # joblib загружаем только из доверенного локального комплекта проекта.
        for name, checksum in metadata["files"].items():
            path = directory / name
            if not path.is_file() or file_sha256(path) != checksum:
                raise SearchError(f"Отсутствует или изменён артефакт: {name}.")

        catalog = pd.read_parquet(directory / "catalog.parquet")
        required = {
            "imt_id", "imt_name", "description", "subj_name", "brand_name",
            "colors", "product_text", "product_text_brand", "product_text_colors",
        }
        if not required.issubset(catalog.columns):
            raise SearchError("В каталоге отсутствуют необходимые поля.")
        if (
            not catalog["imt_id"].is_unique
            or not catalog["imt_id"].is_monotonic_increasing
            or catalog["imt_id"].isna().any()
            or len(catalog) != metadata["catalog_size"]
        ):
            raise SearchError("Нарушены уникальность или порядок карточек каталога.")
        for column in ["product_text", "product_text_brand", "product_text_colors"]:
            if catalog_signature(catalog, column) != metadata["text_signatures"][column]:
                raise SearchError(f"Подпись текстов {column} не совпадает с экспортом.")

        embeddings = np.load(directory / "catalog_embeddings.npy", allow_pickle=False)
        matrix = sparse.load_npz(directory / "tfidf_matrix.npz").tocsr()
        vectorizer = joblib.load(directory / "tfidf_vectorizer.joblib")
        if (
            embeddings.shape != (len(catalog), metadata["bge"]["dimension"])
            or embeddings.dtype != np.float32
            or not np.isfinite(embeddings).all()
            or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5)
        ):
            raise SearchError("Некорректная матрица эмбеддингов.")
        if (
            matrix.shape != (len(catalog), metadata["lexical_feature_count"])
            or not np.isfinite(matrix.data).all()
            or matrix.dtype != np.float32
            or len(vectorizer.get_feature_names_out()) != matrix.shape[1]
        ):
            raise SearchError("Некорректный TF-IDF-индекс.")
        embeddings.setflags(write=False)
        return cls(catalog, vectorizer, matrix, embeddings, metadata)

    def rank_with_embedding(self, query, query_embedding, top_k=10):
        """Гибридный поиск с готовым вектором запроса; также для проверки экспорта."""
        if not isinstance(query, str) or not clean_text(query):
            raise ValueError("Введите непустой поисковый запрос.")
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
            raise ValueError("Число результатов должно быть положительным целым.")
        vector = np.asarray(query_embedding, dtype=np.float32)
        if (
            vector.shape != (self.metadata["bge"]["dimension"],)
            or not np.isfinite(vector).all()
            or not np.isclose(np.linalg.norm(vector), 1, atol=1e-5)
        ):
            raise SearchError("Некорректный эмбеддинг запроса.")
        lexical_query = self.vectorizer.transform([clean_text(query)])
        lexical_scores = checked_scores(
            (self.lexical_matrix @ lexical_query.T).toarray()
        )
        semantic_scores = checked_scores(np.einsum(
            "ij,j->i", self.embeddings, vector,
            dtype=np.float64, optimize=False,
        ))
        lexical_ranks = ranks_from_scores(lexical_scores)
        semantic_ranks = ranks_from_scores(semantic_scores)
        constant = self.metadata["rrf_rank_constant"]
        scores = 1.0 / (constant + lexical_ranks) + 1.0 / (constant + semantic_ranks)
        positions = np.argsort(-scores, kind="stable")[:min(top_k, len(self.catalog))]
        result = self.catalog.iloc[positions][[
            "imt_id", "imt_name", "subj_name", "brand_name", "colors", "description",
        ]].copy().reset_index(drop=True)
        result.insert(0, "rank", np.arange(1, len(result) + 1))
        result["score"] = scores[positions]
        result["lexical_rank"] = lexical_ranks[positions]
        result["semantic_rank"] = semantic_ranks[positions]
        return result

    def search(self, query, top_k=10, ollama_url=DEFAULT_OLLAMA_URL):
        """Проверяет модель и кодирует только новый пользовательский запрос."""
        if not isinstance(query, str) or not clean_text(query):
            raise ValueError("Введите непустой поисковый запрос.")
        if len(query) > 1000:
            raise ValueError("Сократите запрос до 1 000 символов.")
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
            raise ValueError("Число результатов должно быть положительным целым.")
        client = OllamaClient(ollama_url)
        client.verify(self.metadata["bge"])
        vector = client.embed(clean_text(query), self.metadata["bge"])
        client.verify(self.metadata["bge"])
        return self.rank_with_embedding(query, vector, top_k)


@lru_cache(maxsize=1)
def _load_hybrid_pipeline(artifact_dir, manifest_modified_ns):
    """Повторно использует индекс до изменения комплекта артефактов."""
    return SearchPipeline.load(artifact_dir)


def search_hybrid(query, top_k=10):
    """Возвращает DataFrame с результатами TF-IDF brand + BGE-M3 colors.

    Каталог и индексы загружаются при первом вызове и кэшируются.
    Ollama кодирует запрос. Пути и адрес сервиса можно задать через
    CALMFRUITS_ARTIFACT_DIR и OLLAMA_URL, как в Streamlit-приложении.
    """
    directory = Path(
        os.environ.get("CALMFRUITS_ARTIFACT_DIR", str(DEFAULT_ARTIFACT_DIR))
    ).expanduser().resolve()
    manifest = directory / "manifest.json"
    modified_ns = manifest.stat().st_mtime_ns if manifest.is_file() else 0
    pipeline = _load_hybrid_pipeline(str(directory), modified_ns)
    return pipeline.search(
        query,
        top_k=top_k,
        ollama_url=os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL),
    )


class OllamaClient:
    def __init__(self, base_url=DEFAULT_OLLAMA_URL):
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Некорректный адрес Ollama.")
        self.base_url = base_url.rstrip("/")

    def request(self, endpoint, payload=None, timeout=10):
        request = Request(
            self.base_url + endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None,
            headers={"Content-Type": "application/json"},
            method="POST" if payload is not None else "GET",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                result = json.load(response)
        except HTTPError as error:
            raise SearchError(f"Ollama вернул HTTP {error.code}. Проверьте сервис и модель.") from error
        except (URLError, TimeoutError, OSError) as error:
            raise SearchError(
                f"Нет соединения с Ollama по адресу {self.base_url}. "
                "Запустите установленный сервис и повторите поиск."
            ) from error
        except (ValueError, UnicodeError) as error:
            raise SearchError("Ollama вернул некорректный ответ.") from error
        if not isinstance(result, dict) or result.get("error"):
            raise SearchError("Ollama не смог обработать запрос.")
        return result

    def verify(self, metadata):
        available = {
            model["name"]: model
            for model in self.request("/api/tags").get("models", [])
        }
        model = available.get(metadata["model"])
        if model is None:
            raise SearchError(f"В Ollama не найдена модель {metadata['model']}.")
        if model.get("digest") != metadata["digest"]:
            raise SearchError("Веса BGE-M3 отличаются от весов сохранённого каталога.")
        version = self.request("/api/version").get("version")
        if version != metadata["ollama_version"]:
            raise SearchError(
                f"Версия Ollama {version} отличается от зафиксированной "
                f"{metadata['ollama_version']}. Требуется отдельная проверка совместимости."
            )

    def embed(self, query, metadata):
        response = self.request("/api/embed", {
            "model": metadata["model"],
            "input": [metadata.get("query_prefix", "") + query],
            "truncate": False,
            "keep_alive": "2m",
            "options": {"num_ctx": metadata["num_ctx"]},
        }, timeout=300)
        vectors = np.asarray(response.get("embeddings", []), dtype=np.float32)
        if vectors.shape != (1, metadata["dimension"]) or not np.isfinite(vectors).all():
            raise SearchError("Ollama вернул эмбеддинг неверной формы или значения.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms <= 0).any():
            raise SearchError("Ollama вернул нулевой эмбеддинг.")
        return (vectors / norms)[0]
