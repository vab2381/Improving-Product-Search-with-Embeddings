"""Локальная демонстрация выбранного гибридного поиска CalmFruits."""

from pathlib import Path
import os

import streamlit as st

from search_pipeline import (
    DEFAULT_ARTIFACT_DIR, DEFAULT_OLLAMA_URL, SearchError, SearchPipeline,
)


st.set_page_config(page_title="CalmFruits — поиск товаров", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Загружаем поисковый каталог…")
def load_pipeline(directory, manifest_modified_ns):
    """Модель TF-IDF и матрицы загружаются один раз на комплект артефактов."""
    return SearchPipeline.load(directory)


st.title("CalmFruits")
st.write("Поиск одежды и обуви по названию, бренду и описанию.")

artifact_dir = Path(os.environ.get("CALMFRUITS_ARTIFACT_DIR", str(DEFAULT_ARTIFACT_DIR))).expanduser()
ollama_url = os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL)

try:
    manifest = artifact_dir / "manifest.json"
    pipeline = load_pipeline(str(artifact_dir.resolve()), manifest.stat().st_mtime_ns if manifest.exists() else 0)
except (SearchError, OSError, ValueError, KeyError) as error:
    st.error(str(error))
    st.info("Подготовьте локальные файлы командой: python prepare_app_artifacts.py")
    st.stop()

with st.sidebar:
    st.header("О поиске")
    st.write(f"В каталоге: {len(pipeline.catalog):,} карточек".replace(",", " "))
    st.write("TF-IDF с брендом + BGE-M3 с цветами")
    st.caption("Результаты объединяются методом RRF. Поиск работает локально через Ollama.")
    st.caption("Цвета относятся к карточке в целом. Наличие конкретного варианта не проверяется.")

with st.form("search_form"):
    query = st.text_input(
        "Что ищем?", placeholder="Например: брюки cop copine или бежевые футболки",
        max_chars=1000,
    )
    top_k = st.slider("Количество результатов", min_value=1, max_value=20, value=10)
    submitted = st.form_submit_button("Найти", type="primary")

if submitted:
    try:
        with st.spinner("Ищем подходящие товары…"):
            results = pipeline.search(query, top_k=top_k, ollama_url=ollama_url)
    except (SearchError, ValueError) as error:
        st.error(str(error))
    else:
        st.subheader(f"Результаты поиска: {len(results)}")
        st.caption("Скор RRF служит для ранжирования и не является вероятностью релевантности.")
        for item in results.itertuples(index=False):
            with st.container(border=True):
                st.markdown(f"**{item.rank}.**")
                st.write(item.imt_name or "Без названия")
                st.write(f"Категория: {item.subj_name or 'не указана'} · Бренд: {item.brand_name or 'не указан'}")
                colors = ", ".join(item.colors) if len(item.colors) else "не указаны"
                st.caption(f"Цвета: {colors} · imt_id: {item.imt_id} · RRF: {item.score:.6f}")
                if item.description:
                    preview = item.description[:320]
                    st.write(preview + ("…" if len(item.description) > 320 else ""))
                with st.expander("Позиции в компонентах поиска"):
                    st.write(f"TF-IDF: {item.lexical_rank}; BGE-M3: {item.semantic_rank}")
