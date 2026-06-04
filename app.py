#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Анализатор энтропии текста - Веб-версия (Streamlit)
Автор: Веркина Анастасия

Полный порт программы v11.4 со всеми функциями:
- Одиночный анализ (весь текст, скользящее окно, начало/середина/конец)
- Сравнение 2-3 текстов
- Совместная энтропия H(A,B)
- Условная энтропия H(A|B), H(B|A)
- ПОДРОБНЫЕ данные по каждому окну (отдельные таблицы)
- Сводная статистика после окон
- Графики (энтропия, скорость, частоты, разность)
- Экспорт в Excel с графиками (ZIP-архив)

Запуск: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import chardet
import os
import tempfile
import math
import io
import zipfile
from collections import Counter, defaultdict
from docx import Document
import pypdf

# ============================================================================
# НАСТРОЙКИ СТРАНИЦЫ
# ============================================================================

st.set_page_config(page_title="Анализатор энтропии текста", page_icon="📊", layout="wide")

# ============================================================================
# КОНСТАНТЫ
# ============================================================================

LANGUAGE_MODES = {"Только русский": "russian", "Только английский": "english", "Смешанный (сохранять оба)": "mixed"}
ANALYSIS_MODES = {"Весь текст": "full_text", "Скользящее окно": "sliding_window", "Начало/середина/конец": "three_points"}

# ============================================================================
# КЛАССЫ ДЛЯ РАСЧЁТА ЭНТРОПИИ
# ============================================================================

class EntropyCalculator:
    @staticmethod
    def shannon(text):
        if not text:
            return 0
        freq = Counter(text)
        total = len(text)
        return -sum((c/total) * math.log2(c/total) for c in freq.values())
    
    @staticmethod
    def internal_conditional(text):
        if len(text) < 2:
            return 0
        pairs = [text[i:i+2] for i in range(len(text)-1)]
        pair_freq = Counter(pairs)
        char_freq = Counter(text[:-1])
        total = len(pairs)
        entropy = 0
        for pair, cnt in pair_freq.items():
            p_pair = cnt / total
            p_cond = cnt / char_freq[pair[0]]
            if p_cond > 0:
                entropy -= p_pair * math.log2(p_cond)
        return entropy
    
    @staticmethod
    def bigram(text):
        if len(text) < 2:
            return 0
        bigrams = [text[i:i+2] for i in range(len(text)-1)]
        freq = Counter(bigrams)
        total = len(bigrams)
        return -sum((c/total) * math.log2(c/total) for c in freq.values())
    
    @staticmethod
    def joint(text1, text2):
        if not text1 or not text2:
            return 0
        min_len = min(len(text1), len(text2))
        if min_len == 0:
            return 0
        pairs = [(text1[i], text2[i]) for i in range(min_len)]
        freq = Counter(pairs)
        total = len(pairs)
        return -sum((cnt/total) * math.log2(cnt/total) for cnt in freq.values())
    
    @staticmethod
    def conditional_external(joint_entropy, marginal_entropy):
        result = joint_entropy - marginal_entropy
        return max(0, result)
    
    @staticmethod
    def sliding_window(text, etype, skip, window, max_windows=200):
        if len(text) < window:
            val = EntropyCalculator.calculate(text, etype)
            return [0], [val], [f"Весь текст (0-{len(text)})"], [len(text)]
        
        positions, values, labels, sizes = [], [], [], []
        pos, num = 0, 1
        
        while pos + window <= len(text) and num <= max_windows:
            sample = text[pos:pos+window]
            val = EntropyCalculator.calculate(sample, etype)
            positions.append(pos)
            values.append(val)
            sizes.append(window)
            labels.append(f"Окно {num}: {pos}-{pos+window}" + (f" (шаг {skip})" if skip else ""))
            pos += window if skip == 0 else skip
            num += 1
        
        return positions, values, labels, sizes
    
    @staticmethod
    def calculate(text, etype):
        if etype == "shannon":
            return EntropyCalculator.shannon(text)
        if etype == "internal_conditional":
            return EntropyCalculator.internal_conditional(text)
        if etype == "bigram":
            return EntropyCalculator.bigram(text)
        return EntropyCalculator.shannon(text)


class TextProcessor:
    @staticmethod
    def detect_language(char):
        if not char.isalpha():
            return 'other'
        if 'а' <= char <= 'я' or char == 'ё':
            return 'russian'
        if 'a' <= char <= 'z':
            return 'english'
        return 'other'
    
    @staticmethod
    def preprocess(text, lang_mode, handle_yo, count_spaces, count_punct, count_digits):
        text = text.lower()
        result = []
        stats = defaultdict(int)
        
        lang_key = LANGUAGE_MODES[lang_mode]
        
        for ch in text:
            lang = TextProcessor.detect_language(ch)
            
            if lang_key == "russian" and lang != 'russian':
                continue
            if lang_key == "english" and lang != 'english':
                continue
            
            if lang == 'russian' and ch == 'ё':
                if handle_yo == "to_e":
                    ch = 'е'
                elif handle_yo == "remove":
                    continue
            
            if ch.isspace() and not count_spaces:
                continue
            if not count_punct and not ch.isalnum() and not ch.isspace():
                continue
            if not count_digits and ch.isdigit():
                continue
            
            result.append(ch)
            stats['space' if ch.isspace() else lang] += 1
        
        processed = ''.join(result)
        return processed, stats, {}


class FileReader:
    @staticmethod
    def detect_encoding(file_bytes):
        result = chardet.detect(file_bytes)
        return result['encoding'] or 'utf-8'
    
    @staticmethod
    def read_text(file_bytes):
        encoding = FileReader.detect_encoding(file_bytes)
        try:
            return file_bytes.decode(encoding)
        except:
            return file_bytes.decode('utf-8', errors='replace')
    
    @staticmethod
    def read_word(file_bytes):
        with tempfile.NamedTemporaryFile(delete=False, suffix='.docx') as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        doc = Document(tmp_path)
        os.unlink(tmp_path)
        return '\n'.join(p.text for p in doc.paragraphs)
    
    @staticmethod
    def read_pdf(file_bytes):
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        text = ""
        try:
            with open(tmp_path, 'rb') as f:
                pdf = pypdf.PdfReader(f)
                for page in pdf.pages:
                    pg = page.extract_text()
                    if pg:
                        text += pg + "\n"
        except:
            pass
        os.unlink(tmp_path)
        return text
    
    @staticmethod
    def read(file_bytes, filename):
        ext = os.path.splitext(filename)[1].lower()
        if ext == '.txt':
            return FileReader.read_text(file_bytes)
        if ext == '.docx':
            return FileReader.read_word(file_bytes)
        if ext == '.pdf':
            return FileReader.read_pdf(file_bytes)
        return FileReader.read_text(file_bytes)


# ============================================================================
# ФУНКЦИИ ДЛЯ ГРАФИКОВ
# ============================================================================

def calculate_speed(values):
    if len(values) < 2:
        return []
    return [values[i+1] - values[i] for i in range(len(values)-1)]


def plot_entropy_graph(positions, values, title, avg_value=None):
    fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
    
    if len(positions) > 1:
        ax.plot(positions, values, color='blue', marker='o', linestyle='-', 
                linewidth=2.5, markersize=6, label='Энтропия')
        if avg_value:
            ax.axhline(y=avg_value, color='red', linestyle='--', linewidth=2, 
                       label=f'Hср = {avg_value:.4f}')
            ax.legend(fontsize=11, loc='best')
    else:
        ax.bar(positions, values, color='skyblue', edgecolor='navy', width=0.6, alpha=0.8)
        for bar, val in zip(ax.patches, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                   f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_xlabel('Номер окна/позиции', fontsize=12, fontweight='bold')
    ax.set_ylabel('Энтропия (бит/символ)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.tick_params(axis='both', labelsize=10)
    
    plt.tight_layout()
    return fig


def plot_speed_graph(positions, values, title, avg_value=None):
    fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
    
    ax.plot(positions, values, color='orange', marker='o', linestyle='-', 
            linewidth=2.5, markersize=6, label='Скорость изменения')
    
    if avg_value:
        ax.axhline(y=avg_value, color='red', linestyle='--', linewidth=2, 
                   label=f'Средняя скорость: {avg_value:.4f}')
        ax.legend(fontsize=11, loc='best')
    
    ax.set_xlabel('Номер перехода', fontsize=12, fontweight='bold')
    ax.set_ylabel('Скорость изменения (бит/символ)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.tick_params(axis='both', labelsize=10)
    
    plt.tight_layout()
    return fig


def plot_frequency_graph(chars, freqs, title):
    fig, ax = plt.subplots(figsize=(14, 7), dpi=100)
    bars = ax.bar(range(len(chars)), freqs, color='skyblue', edgecolor='navy', alpha=0.8, linewidth=1.5)
    ax.set_xticks(range(len(chars)))
    ax.set_xticklabels(chars, rotation=45, ha='right', fontsize=10)
    ax.set_xlabel('Символы', fontsize=12, fontweight='bold')
    ax.set_ylabel('Количество вхождений (частота)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.8)
    
    for bar, val in zip(bars, freqs):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), str(val),
                   ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_comparison_line_graph(values_list, labels, title):
    fig, ax = plt.subplots(figsize=(14, 7), dpi=100)
    
    colors = ['blue', 'red', 'purple']
    markers = ['o', 's', '^']
    linestyles = ['-', '--', ':']
    
    for i, (values, label) in enumerate(zip(values_list, labels)):
        if len(values) > 1:
            positions = list(range(1, len(values)+1))
            ax.plot(positions, values, 
                   color=colors[i % len(colors)], 
                   marker=markers[i % len(markers)],
                   linestyle=linestyles[i % len(linestyles)], 
                   linewidth=2.5, markersize=6, label=label)
        else:
            ax.bar(i+1, values[0], color=colors[i % len(colors)], alpha=0.7, edgecolor='black', width=0.6)
            ax.text(i+1, values[0] + 0.05, f'{values[0]:.4f}', ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Номер окна/текста', fontsize=12, fontweight='bold')
    ax.set_ylabel('Энтропия (бит/символ)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.legend(fontsize=11, loc='best')
    ax.tick_params(axis='both', labelsize=10)
    
    plt.tight_layout()
    return fig


def plot_diff_graph(positions, values, title):
    fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
    
    if len(positions) > 1:
        ax.plot(positions, values, color='green', marker='o', linestyle='-', 
                linewidth=2.5, markersize=6, label='Разность')
        ax.legend(fontsize=11, loc='best')
    else:
        ax.bar(positions, values, color='green', edgecolor='darkgreen', width=0.6, alpha=0.7)
        for bar, val in zip(ax.patches, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                   f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Номер окна/позиции', fontsize=12, fontweight='bold')
    ax.set_ylabel('Разность (бит/символ)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.tick_params(axis='both', labelsize=10)
    
    plt.tight_layout()
    return fig


# ============================================================================
# ФУНКЦИИ ДЛЯ ЭКСПОРТА
# ============================================================================

def export_to_zip_with_charts(excel_data, charts_data):
    output = io.BytesIO()
    
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as zipf:
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
            for sheet_name, data in excel_data.items():
                sheet_name_clean = sheet_name[:31]
                if isinstance(data, pd.DataFrame):
                    data.to_excel(writer, sheet_name=sheet_name_clean, index=False)
                elif isinstance(data, dict):
                    pd.DataFrame([data]).to_excel(writer, sheet_name=sheet_name_clean, index=False)
                elif isinstance(data, list):
                    pd.DataFrame(data).to_excel(writer, sheet_name=sheet_name_clean, index=False)
                else:
                    pd.DataFrame([{"Значение": str(data)}]).to_excel(writer, sheet_name=sheet_name_clean, index=False)
        
        excel_buffer.seek(0)
        zipf.writestr("entropy_analysis.xlsx", excel_buffer.getvalue())
        
        for chart_name, fig in charts_data.items():
            if fig is not None:
                img_buffer = io.BytesIO()
                fig.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
                img_buffer.seek(0)
                zipf.writestr(f"charts/{chart_name}.png", img_buffer.getvalue())
    
    output.seek(0)
    return output.getvalue()


# ============================================================================
# ОСНОВНОЕ ПРИЛОЖЕНИЕ
# ============================================================================

st.title("📊 Анализатор энтропии текста")
st.markdown("---")

# ========== БОКОВАЯ ПАНЕЛЬ ==========
with st.sidebar:
    st.header("⚙️ Настройки")
    
    compare_mode = st.radio("Режим работы", ["Одиночный анализ", "Сравнение 2 текстов", "Сравнение 3 текстов"])
    
    st.markdown("---")
    
    st.subheader("Язык")
    language_mode = st.selectbox("Режим обработки", list(LANGUAGE_MODES.keys()))
    handle_yo = st.radio("Ё", ["→Е", "Оставить", "Удалить"], index=0)
    handle_yo_map = {"→Е": "to_e", "Оставить": "keep", "Удалить": "remove"}
    
    st.markdown("---")
    
    st.subheader("Тип энтропии")
    entropy_type = st.selectbox("", ["Шеннона", "Внутренняя H(след|пред)", "Биграммная"])
    
    st.markdown("---")
    
    st.subheader("Режим анализа")
    analysis_mode = st.selectbox("", list(ANALYSIS_MODES.keys()))
    
    skip_size = 10
    window_size = 400
    fixed_size = 1000
    three_points_mode = "Разделить на 3 равные части"
    
    if analysis_mode == "Скользящее окно":
        col1, col2 = st.columns(2)
        with col1:
            skip_size = st.number_input("Пропускать", min_value=0, value=10)
        with col2:
            window_size = st.number_input("Окно", min_value=100, value=400)
    elif analysis_mode == "Начало/середина/конец":
        three_points_mode = st.radio("", ["Разделить на 3 равные части", "Фиксированный размер"])
        if three_points_mode == "Фиксированный размер":
            fixed_size = st.number_input("Размер", min_value=100, value=1000)
    
    st.markdown("---")
    
    st.subheader("Дополнительно")
    count_spaces = st.checkbox("Учитывать пробелы", value=True)
    count_punct = st.checkbox("Учитывать знаки препинания", value=False)
    count_digits = st.checkbox("Учитывать цифры", value=False)
    
    st.markdown("---")
    
    sample_size = st.number_input("Размер выборки (символов)", min_value=100, max_value=1000000, value=1000)

# Загрузка файлов
if compare_mode == "Одиночный анализ":
    uploaded_files = st.file_uploader(
        "📁 Загрузите текстовый файл (.txt, .docx, .pdf)",
        type=['txt', 'docx', 'pdf'],
        accept_multiple_files=False
    )
    if uploaded_files:
        uploaded_files = [uploaded_files]
else:
    num_files = 3 if compare_mode == "Сравнение 3 текстов" else 2
    uploaded_files = st.file_uploader(
        f"📁 Загрузите {num_files} текстовых файла",
        type=['txt', 'docx', 'pdf'],
        accept_multiple_files=True
    )
    
    if uploaded_files and len(uploaded_files) != num_files:
        st.warning(f"Загрузите {num_files} файла. Сейчас: {len(uploaded_files)}")
        uploaded_files = None

if not uploaded_files:
    st.info("👆 Загрузите один или несколько файлов для анализа")
    st.stop()

# ========== ОБРАБОТКА ФАЙЛОВ ==========
with st.spinner("Чтение и обработка файлов..."):
    texts = []
    file_names = []
    
    for file in uploaded_files:
        file_bytes = file.read()
        original_text = FileReader.read(file_bytes, file.name)
        processed, _, _ = TextProcessor.preprocess(
            original_text, language_mode, handle_yo_map[handle_yo],
            count_spaces, count_punct, count_digits
        )
        
        if sample_size and len(processed) > sample_size:
            processed = processed[:sample_size]
        
        texts.append(processed)
        file_names.append(file.name)
    
    if len(texts) > 1:
        min_len = min(len(t) for t in texts)
        texts = [t[:min_len] for t in texts]

# ========== ПЕРЕМЕННЫЕ ДЛЯ ЭКСПОРТА ==========
excel_export_data = {}
charts_export_data = {}

# ========== ОДИНОЧНЫЙ АНАЛИЗ ==========
if compare_mode == "Одиночный анализ":
    st.header("🔍 Одиночный анализ текста")
    
    text = texts[0]
    total_len = len(text)
    unique_chars = len(set(text))
    
    h_full = EntropyCalculator.shannon(text)
    
    etype_map = {"Шеннона": "shannon", "Внутренняя H(след|пред)": "internal_conditional", "Биграммная": "bigram"}
    etype = etype_map[entropy_type]
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📏 Длина текста", f"{total_len:,} символов")
    col2.metric("🔤 Уникальных символов", unique_chars)
    col4.metric("📈 Hmax", f"{math.log2(unique_chars):.4f}" if unique_chars > 0 else "0")
    
    if analysis_mode == "full_text" or analysis_mode == "Весь текст":
        h = EntropyCalculator.calculate(text, etype)
        internal_cond = EntropyCalculator.internal_conditional(text)
        
        col3.metric(f"📊 {entropy_type}", f"{h:.4f} бит/символ")
        st.metric("🔄 Внутренняя условная H(след|пред)", f"{internal_cond:.4f} бит/символ")
        
        excel_export_data["Результаты"] = pd.DataFrame([
            {"Параметр": "Файл", "Значение": file_names[0]},
            {"Параметр": "Длина текста", "Значение": total_len},
            {"Параметр": "Уникальных символов", "Значение": unique_chars},
            {"Параметр": f"{entropy_type}", "Значение": h},
            {"Параметр": "Внутренняя условная H(след|пред)", "Значение": internal_cond},
            {"Параметр": "Hmax", "Значение": math.log2(unique_chars) if unique_chars > 0 else 0},
        ])
        
        st.subheader("📊 Количество символов (частоты)")
        freq = Counter(text)
        freq_sorted = sorted(freq.items(), key=lambda x: x[0])[:50]
        chars = ['[пробел]' if c == ' ' else c for c, _ in freq_sorted]
        freqs = [cnt for _, cnt in freq_sorted]
        fig_freq = plot_frequency_graph(chars, freqs, f"Частоты символов - {file_names[0]}")
        st.pyplot(fig_freq)
        charts_export_data["Частоты_символов"] = fig_freq
        excel_export_data["Частоты_символов"] = pd.DataFrame([{"Символ": chars[i], "Количество": freqs[i]} for i in range(len(chars))])
    
    elif analysis_mode == "three_points" or analysis_mode == "Начало/середина/конец":
        if three_points_mode == "Разделить на 3 равные части":
            third = len(text) // 3
            start_t = text[:third]
            mid_t = text[third:2*third]
            end_t = text[2*third:]
            mode_text = "3 равные части"
        else:
            size = fixed_size
            half = len(text) // 2
            start_t = text[:size]
            mid_t = text[max(0, half-size//2):max(0, half-size//2)+size]
            end_t = text[-size:] if len(text) >= size else text
            mode_text = f"Фиксированный размер ({size} символов)"
        
        h_start = EntropyCalculator.calculate(start_t, etype)
        h_mid = EntropyCalculator.calculate(mid_t, etype)
        h_end = EntropyCalculator.calculate(end_t, etype)
        avg = (h_start + h_mid + h_end) / 3
        
        col3.metric("Hср", f"{avg:.4f} бит/символ")
        
        st.subheader("📊 Результаты по частям текста")
        results_df = pd.DataFrame([
            {"Часть": "Начало", "Энтропия": f"{h_start:.4f} бит/символ"},
            {"Часть": "Середина", "Энтропия": f"{h_mid:.4f} бит/символ"},
            {"Часть": "Конец", "Энтропия": f"{h_end:.4f} бит/символ"},
        ])
        st.dataframe(results_df, use_container_width=True)
        
        fig_entropy = plot_entropy_graph([1, 2, 3], [h_start, h_mid, h_end], 
                                         f"Энтропия по частям текста - {file_names[0]}", avg)
        st.pyplot(fig_entropy)
        
        excel_export_data["Результаты"] = pd.DataFrame([
            {"Параметр": "Файл", "Значение": file_names[0]},
            {"Параметр": "Режим", "Значение": mode_text},
            {"Параметр": "Энтропия всего текста H(вся выборка)", "Значение": h_full},
            {"Параметр": "Начало", "Значение": h_start},
            {"Параметр": "Середина", "Значение": h_mid},
            {"Параметр": "Конец", "Значение": h_end},
            {"Параметр": "Среднее", "Значение": avg},
        ])
        charts_export_data["Энтропия_по_частям"] = fig_entropy
    
    elif analysis_mode == "sliding_window" or analysis_mode == "Скользящее окно":
        skip = skip_size
        window = window_size
        
        positions, values, labels, sizes = EntropyCalculator.sliding_window(text, etype, skip, window)
        
        if values:
            avg_val = sum(values) / len(values)
            std_val = np.std(values) if len(values) > 1 else 0
            min_val = min(values)
            max_val = max(values)
            
            col3.metric("Hср (по окнам)", f"{avg_val:.4f} бит/символ")
            
            # ========== СВОДНАЯ СТАТИСТИКА ==========
            st.subheader("📊 СВОДНАЯ СТАТИСТИКА")
            
            st.markdown("### 📈 Общая энтропия")
            stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
            stat_col1.metric("H (весь текст)", f"{h_full:.4f} бит/символ")
            stat_col2.metric("Hср (по окнам)", f"{avg_val:.4f} бит/символ")
            stat_col3.metric("Стд. отклонение", f"{std_val:.4f}")
            stat_col4.metric("Размах (max-min)", f"{max_val - min_val:.4f}")
            
            st.markdown("### 📉 Экстремумы")
            ext_col1, ext_col2 = st.columns(2)
            ext_col1.metric("Максимальная энтропия", f"{max_val:.4f} бит/символ", 
                           help=f"Окно с максимальной энтропией: позиция {positions[values.index(max_val)]}")
            ext_col2.metric("Минимальная энтропия", f"{min_val:.4f} бит/символ", 
                           help=f"Окно с минимальной энтропией: позиция {positions[values.index(min_val)]}")
            
            # ========== ТАБЛИЦА РЕЗУЛЬТАТОВ ПО ОКНАМ ==========
            st.subheader("📋 Результаты скользящего окна")
            results_df = pd.DataFrame([
                {"Окно": i+1, "Позиция": positions[i], "Энтропия": f"{values[i]:.4f} бит/символ"}
                for i in range(len(positions))
            ])
            st.dataframe(results_df, use_container_width=True)
            
            # ========== ГРАФИК ЭНТРОПИИ ==========
            fig_entropy = plot_entropy_graph(list(range(1, len(positions)+1)), values, 
                                            f"Скользящее окно (шаг {skip}, окно {window}) - {file_names[0]}", avg_val)
            st.pyplot(fig_entropy)
            charts_export_data["Энтропия_скользящее_окно"] = fig_entropy
            
            # ========== ГРАФИК СКОРОСТИ ==========
            speed_vals = calculate_speed(values)
            if speed_vals:
                avg_speed = sum(speed_vals) / len(speed_vals)
                
                st.subheader("📈 Скорость изменения энтропии")
                st.metric("Средняя скорость изменения", f"{avg_speed:.4f} бит/символ на окно")
                
                fig_speed = plot_speed_graph(list(range(1, len(speed_vals)+1)), speed_vals,
                                            f"Скорость изменения - {file_names[0]}", avg_speed)
                st.pyplot(fig_speed)
                charts_export_data["Скорость_изменения"] = fig_speed
                
                excel_export_data["Скорость_изменения"] = pd.DataFrame([
                    {"Переход": i+1, "Скорость": speed_vals[i]} for i in range(len(speed_vals))
                ])
            
            # ========== ДАННЫЕ ДЛЯ ЭКСПОРТА ==========
            excel_export_data["Результаты_по_окнам"] = pd.DataFrame([
                {"Окно": i+1, "Позиция": positions[i], "Энтропия": values[i]}
                for i in range(len(positions))
            ])
            
            excel_export_data["Сводная_статистика"] = pd.DataFrame([
                {"Параметр": "Энтропия всего текста H(вся выборка)", "Значение": h_full},
                {"Параметр": "Средняя энтропия по окнам Hср", "Значение": avg_val},
                {"Параметр": "Стандартное отклонение", "Значение": std_val},
                {"Параметр": "Минимальная энтропия", "Значение": min_val},
                {"Параметр": "Максимальная энтропия", "Значение": max_val},
                {"Параметр": "Количество окон", "Значение": len(values)},
                {"Параметр": "Размер окна", "Значение": window},
                {"Параметр": "Шаг окна", "Значение": skip},
            ])
            
            # ========== ГРАФИК ЧАСТОТ ==========
            st.subheader("📊 Количество символов (частоты)")
            freq = Counter(text)
            freq_sorted = sorted(freq.items(), key=lambda x: x[0])[:50]
            chars = ['[пробел]' if c == ' ' else c for c, _ in freq_sorted]
            freqs = [cnt for _, cnt in freq_sorted]
            fig_freq = plot_frequency_graph(chars, freqs, f"Частоты символов - {file_names[0]}")
            st.pyplot(fig_freq)
            charts_export_data["Частоты_символов"] = fig_freq
            excel_export_data["Частоты_символов"] = pd.DataFrame([{"Символ": chars[i], "Количество": freqs[i]} for i in range(len(chars))])

# ========== СРАВНЕНИЕ ТЕКСТОВ ==========
else:
    num_texts = len(texts)
    st.header("🔄 Сравнение текстов")
    
    short_names = ["A", "B", "C"][:num_texts]
    st.info(f"Файлы: {', '.join([f'{short_names[i]} = {file_names[i]}' for i in range(num_texts)])}")
    
    etype_map = {"Шеннона": "shannon", "Внутренняя H(след|пред)": "internal_conditional", "Биграммная": "bigram"}
    etype = etype_map[entropy_type]
    
    # Общая энтропия всего текста
    hs_full = [EntropyCalculator.calculate(t, etype) for t in texts]
    
    st.subheader("📊 Общая энтропия всего текста")
    cols = st.columns(num_texts)
    for i, col in enumerate(cols):
        col.metric(f"H({short_names[i]}) (весь текст)", f"{hs_full[i]:.4f} бит/символ")
    
    excel_export_data["Общая_энтропия_текста"] = pd.DataFrame([
        {"Текст": short_names[i], "H_полная": hs_full[i], "Длина_текста": len(texts[i])}
        for i in range(num_texts)
    ])
    
    # Внутренняя условная энтропия
    internal_conds = [EntropyCalculator.internal_conditional(t) for t in texts]
    st.subheader("🔄 Внутренняя условная энтропия H(след|пред)")
    for i in range(num_texts):
        st.metric(f"Для {short_names[i]}", f"{internal_conds[i]:.4f} бит/символ")
    
    # ========== ГРАФИК ЧАСТОТ ==========
    st.subheader("📊 Количество символов (частоты)")
    
    freq_text_choice = st.radio(
        "Выберите текст для отображения частот символов:",
        [f"{short_names[i]} - {file_names[i]}" for i in range(num_texts)],
        horizontal=True
    )
    
    selected_idx = [f"{short_names[i]} - {file_names[i]}" for i in range(num_texts)].index(freq_text_choice)
    selected_text = texts[selected_idx]
    selected_name = short_names[selected_idx]
    
    freq = Counter(selected_text)
    freq_sorted = sorted(freq.items(), key=lambda x: x[0])[:50]
    chars = ['[пробел]' if c == ' ' else c for c, _ in freq_sorted]
    freqs = [cnt for _, cnt in freq_sorted]
    fig_freq = plot_frequency_graph(chars, freqs, f"Частоты символов - {selected_name} ({file_names[selected_idx]})")
    st.pyplot(fig_freq)
    charts_export_data[f"Частоты_символов_{selected_name}"] = fig_freq
    excel_export_data[f"Частоты_символов_{selected_name}"] = pd.DataFrame([{"Символ": chars[i], "Количество": freqs[i]} for i in range(len(chars))])
    
    # ========== РЕЖИМ СКОЛЬЗЯЩЕГО ОКНА ДЛЯ СРАВНЕНИЯ ==========
    if analysis_mode == "sliding_window" or analysis_mode == "Скользящее окно":
        st.subheader("📊 Сравнение скользящим окном")
        
        skip = skip_size
        window = window_size
        
        st.caption(f"Параметры: окно = {window} символов, шаг = {skip} символов")
        
        windows_data = []
        for i, text in enumerate(texts):
            positions, values, labels, sizes = EntropyCalculator.sliding_window(text, etype, skip, window)
            windows_data.append({
                'positions': positions,
                'values': values,
                'labels': labels,
                'name': short_names[i]
            })
        
        max_len = min(len(w['values']) for w in windows_data)
        
        # ========== СВОДНАЯ СТАТИСТИКА ПО ОКНАМ ==========
        st.subheader("📊 СВОДНАЯ СТАТИСТИКА ПО ОКНАМ")
        
        for i, w in enumerate(windows_data):
            vals = w['values'][:max_len]
            avg_val = sum(vals) / len(vals)
            std_val = np.std(vals) if len(vals) > 1 else 0
            min_val = min(vals)
            max_val = max(vals)
            
            st.markdown(f"### Текст {short_names[i]}")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("H (весь текст)", f"{hs_full[i]:.4f}")
            col2.metric("Hср (по окнам)", f"{avg_val:.4f}")
            col3.metric("Стд. отклонение", f"{std_val:.4f}")
            col4.metric("Размах", f"{max_val - min_val:.4f}")
        
        # ========== ТАБЛИЦА ЭНТРОПИИ ПО ОКНАМ (ПОДРОБНО) ==========
        st.subheader("📋 ПОДРОБНЫЕ ДАННЫЕ ПО ОКНАМ")
        
        # Таблица 1: Энтропия по окнам
        st.markdown("### Таблица 1: Энтропия по окнам")
        entropy_table = []
        for j in range(max_len):
            row = {"Окно": j+1, "Позиция": windows_data[0]['positions'][j]}
            for i, w in enumerate(windows_data):
                row[f"H({short_names[i]})"] = f"{w['values'][j]:.6f}"
            entropy_table.append(row)
        
        entropy_df = pd.DataFrame(entropy_table)
        st.dataframe(entropy_df, use_container_width=True)
        excel_export_data["Энтропия_по_окнам"] = entropy_df
        
        # Таблица 2: Разность энтропии по окнам
        if num_texts >= 2:
            st.markdown("### Таблица 2: Разность энтропии по окнам")
            diff_table = []
            for j in range(max_len):
                row = {"Окно": j+1}
                row[f"|H({short_names[0]})-H({short_names[1]})|"] = abs(windows_data[0]['values'][j] - windows_data[1]['values'][j])
                if num_texts >= 3:
                    row[f"|H({short_names[0]})-H({short_names[2]})|"] = abs(windows_data[0]['values'][j] - windows_data[2]['values'][j])
                    row[f"|H({short_names[1]})-H({short_names[2]})|"] = abs(windows_data[1]['values'][j] - windows_data[2]['values'][j])
                diff_table.append(row)
            
            diff_df = pd.DataFrame(diff_table)
            st.dataframe(diff_df, use_container_width=True)
            excel_export_data["Разность_энтропии_по_окнам"] = diff_df
        
        # ========== СОВМЕСТНАЯ ЭНТРОПИЯ ПО ОКНАМ ==========
        if num_texts >= 2:
            st.subheader("🔗 СОВМЕСТНАЯ ЭНТРОПИЯ H(A,B) ПО ОКНАМ")
            
            joint_data = []
            joint_values = []
            for j in range(max_len):
                start_pos = windows_data[0]['positions'][j]
                window_a = texts[0][start_pos:start_pos + window]
                window_b = texts[1][start_pos:start_pos + window]
                joint_val = EntropyCalculator.joint(window_a, window_b)
                joint_values.append(joint_val)
                joint_data.append({
                    "Окно": j+1,
                    f"H({short_names[0]},{short_names[1]})": joint_val
                })
            
            # Таблица совместной энтропии
            st.markdown("### Таблица 3: Совместная энтропия H(A,B) по окнам")
            joint_df = pd.DataFrame(joint_data)
            st.dataframe(joint_df, use_container_width=True)
            excel_export_data["Совместная_энтропия_по_окнам"] = joint_df
            
            # Средняя совместная энтропия
            avg_joint = sum(joint_values) / len(joint_values)
            st.metric("📊 H(A,B) средняя (по окнам)", f"{avg_joint:.6f} бит/символ")
        
        # ========== УСЛОВНАЯ ЭНТРОПИЯ ПО ОКНАМ ==========
        if num_texts >= 2:
            st.subheader("🎯 УСЛОВНАЯ ЭНТРОПИЯ ПО ОКНАМ")
            
            cond_ab_data = []
            cond_ab_values = []
            cond_ba_values = []
            
            for j in range(max_len):
                start_pos = windows_data[0]['positions'][j]
                window_a = texts[0][start_pos:start_pos + window]
                window_b = texts[1][start_pos:start_pos + window]
                
                joint_val = EntropyCalculator.joint(window_a, window_b)
                h_a = EntropyCalculator.calculate(window_a, etype)
                h_b = EntropyCalculator.calculate(window_b, etype)
                
                cond_ab = EntropyCalculator.conditional_external(joint_val, h_b)
                cond_ba = EntropyCalculator.conditional_external(joint_val, h_a)
                cond_ab_values.append(cond_ab)
                cond_ba_values.append(cond_ba)
                
                cond_ab_data.append({
                    "Окно": j+1,
                    f"H({short_names[0]}|{short_names[1]})": cond_ab,
                    f"H({short_names[1]}|{short_names[0]})": cond_ba
                })
            
            # Таблица условной энтропии
            st.markdown("### Таблица 4: Условная энтропия по окнам")
            cond_df = pd.DataFrame(cond_ab_data)
            st.dataframe(cond_df, use_container_width=True)
            excel_export_data["Условная_энтропия_по_окнам"] = cond_df
            
            # Средние значения
            avg_cond_ab = sum(cond_ab_values) / len(cond_ab_values)
            avg_cond_ba = sum(cond_ba_values) / len(cond_ba_values)
            
            col1, col2 = st.columns(2)
            col1.metric("📊 H(A|B) средняя (по окнам)", f"{avg_cond_ab:.6f} бит/символ")
            col2.metric("📊 H(B|A) средняя (по окнам)", f"{avg_cond_ba:.6f} бит/символ")
            
            # Добавляем в экспорт
            excel_export_data["Сводная_статистика"] = pd.DataFrame([
                {"Параметр": "H(A|B) средняя по окнам", "Значение": avg_cond_ab},
                {"Параметр": "H(B|A) средняя по окнам", "Значение": avg_cond_ba},
                {"Параметр": "H(A,B) средняя по окнам", "Значение": avg_joint},
                {"Параметр": "Количество окон", "Значение": max_len},
                {"Параметр": "Размер окна", "Значение": window},
                {"Параметр": "Шаг окна", "Значение": skip},
            ])
        
        # ========== ГРАФИК СРАВНЕНИЯ ЭНТРОПИИ ==========
        st.subheader("📈 График сравнения энтропии по окнам")
        fig, ax = plt.subplots(figsize=(14, 7), dpi=100)
        colors = ['blue', 'red', 'purple']
        markers = ['o', 's', '^']
        linestyles = ['-', '--', ':']
        
        for i, w in enumerate(windows_data):
            values_trimmed = w['values'][:max_len]
            positions_plot = list(range(1, len(values_trimmed)+1))
            ax.plot(positions_plot, values_trimmed, 
                   color=colors[i], marker=markers[i], linestyle=linestyles[i],
                   linewidth=2.5, markersize=6, label=f"Текст {short_names[i]}")
        
        ax.set_xlabel('Номер окна', fontsize=12, fontweight='bold')
        ax.set_ylabel('Энтропия (бит/символ)', fontsize=12, fontweight='bold')
        ax.set_title(f'Сравнение скользящим окном (шаг {skip}, окно {window})', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=11, loc='best')
        plt.tight_layout()
        st.pyplot(fig)
        charts_export_data["Сравнение_скользящее_окно"] = fig
        
        # ========== ГРАФИК СКОРОСТИ ==========
        if max_len > 1:
            st.subheader("📈 График скорости изменения")
            fig2, ax2 = plt.subplots(figsize=(14, 7), dpi=100)
            
            for i, w in enumerate(windows_data):
                values_trimmed = w['values'][:max_len]
                if len(values_trimmed) > 1:
                    speed_vals = calculate_speed(values_trimmed)
                    positions_speed = list(range(1, len(speed_vals)+1))
                    ax2.plot(positions_speed, speed_vals,
                            color=colors[i], marker=markers[i], linestyle=linestyles[i],
                            linewidth=2.5, markersize=6, label=f"Текст {short_names[i]}")
            
            ax2.set_xlabel('Номер перехода', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Скорость изменения (бит/символ)', fontsize=12, fontweight='bold')
            ax2.set_title('Сравнение скорости изменения энтропии', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3, linestyle='--')
            ax2.legend(fontsize=11, loc='best')
            plt.tight_layout()
            st.pyplot(fig2)
            charts_export_data["Сравнение_скорости"] = fig2
        
        # ========== ГРАФИК СОВМЕСТНОЙ ЭНТРОПИИ ==========
        if num_texts >= 2:
            st.subheader("📈 График совместной энтропии H(A,B) по окнам")
            fig3, ax3 = plt.subplots(figsize=(14, 7), dpi=100)
            joint_plot_vals = [d[f"H({short_names[0]},{short_names[1]})"] for d in joint_data]
            ax3.plot(list(range(1, len(joint_plot_vals)+1)), joint_plot_vals,
                    color='purple', marker='o', linestyle='-', linewidth=2.5, markersize=6,
                    label=f"H({short_names[0]},{short_names[1]})")
            ax3.axhline(y=avg_joint, color='red', linestyle='--', linewidth=2, label=f"Средняя: {avg_joint:.4f}")
            ax3.set_xlabel('Номер окна', fontsize=12, fontweight='bold')
            ax3.set_ylabel('Совместная энтропия (бит/символ)', fontsize=12, fontweight='bold')
            ax3.set_title('Совместная энтропия H(A,B) по окнам', fontsize=14, fontweight='bold')
            ax3.grid(True, alpha=0.3, linestyle='--')
            ax3.legend(fontsize=11, loc='best')
            plt.tight_layout()
            st.pyplot(fig3)
            charts_export_data["Совместная_энтропия"] = fig3
        
        # ========== ГРАФИК УСЛОВНОЙ ЭНТРОПИИ ==========
        if num_texts >= 2:
            st.subheader("📈 График условной энтропии H(A|B) по окнам")
            fig4, ax4 = plt.subplots(figsize=(14, 7), dpi=100)
            
            cond_ab_vals = [d[f"H({short_names[0]}|{short_names[1]})"] for d in cond_ab_data]
            cond_ba_vals = [d[f"H({short_names[1]}|{short_names[0]})"] for d in cond_ab_data]
            
            ax4.plot(list(range(1, len(cond_ab_vals)+1)), cond_ab_vals,
                    color='darkorange', marker='o', linestyle='-', linewidth=2.5, markersize=6,
                    label=f"H({short_names[0]}|{short_names[1]})")
            ax4.plot(list(range(1, len(cond_ba_vals)+1)), cond_ba_vals,
                    color='green', marker='s', linestyle='--', linewidth=2.5, markersize=6,
                    label=f"H({short_names[1]}|{short_names[0]})")
            ax4.axhline(y=avg_cond_ab, color='red', linestyle=':', linewidth=1.5, alpha=0.7)
            
            ax4.set_xlabel('Номер окна', fontsize=12, fontweight='bold')
            ax4.set_ylabel('Условная энтропия (бит/символ)', fontsize=12, fontweight='bold')
            ax4.set_title('Условная энтропия по окнам', fontsize=14, fontweight='bold')
            ax4.grid(True, alpha=0.3, linestyle='--')
            ax4.legend(fontsize=11, loc='best')
            plt.tight_layout()
            st.pyplot(fig4)
            charts_export_data["Условная_энтропия"] = fig4
        
        st.success(f"✅ Проанализировано {max_len} окон для каждого текста")
    
    # ========== РЕЖИМ ВЕСЬ ТЕКСТ ДЛЯ СРАВНЕНИЯ ==========
    else:
        hs = hs_full
        
        joint_12 = EntropyCalculator.joint(texts[0], texts[1])
        joint_len = min(len(texts[0]), len(texts[1]))
        
        h_a_given_b = EntropyCalculator.conditional_external(joint_12, hs[1])
        h_b_given_a = EntropyCalculator.conditional_external(joint_12, hs[0])
        
        if num_texts >= 3:
            joint_13 = EntropyCalculator.joint(texts[0], texts[2])
            joint_23 = EntropyCalculator.joint(texts[1], texts[2])
            h_a_given_c = EntropyCalculator.conditional_external(joint_13, hs[2])
            h_c_given_a = EntropyCalculator.conditional_external(joint_13, hs[0])
            h_b_given_c = EntropyCalculator.conditional_external(joint_23, hs[2])
            h_c_given_b = EntropyCalculator.conditional_external(joint_23, hs[1])
        
        st.subheader("📄 Информация о файлах")
        info_df = pd.DataFrame([
            {"Текст": short_names[i], "Файл": file_names[i], "Длина": len(texts[i]), 
             "Уникальных": len(set(texts[i])), f"H_{entropy_type}": f"{hs[i]:.4f}",
             "H_внутр(след|пред)": f"{internal_conds[i]:.4f}"}
            for i in range(num_texts)
        ])
        st.dataframe(info_df, use_container_width=True)
        
        excel_export_data["Информация_о_файлах"] = pd.DataFrame([
            {"Текст": short_names[i], "Файл": file_names[i], "Длина": len(texts[i]), 
             "Уникальных": len(set(texts[i])), f"H_{entropy_type}": hs[i],
             "H_внутр(след|пред)": internal_conds[i]}
            for i in range(num_texts)
        ])
        
        st.markdown("---")
        st.subheader("🎯 УСЛОВНАЯ ЭНТРОПИЯ")
        
        col1, col2 = st.columns(2)
        col1.metric(f"H(A|B) = H({short_names[0]} | {short_names[1]})", f"{h_a_given_b:.4f} бит/символ")
        col2.metric(f"H(B|A) = H({short_names[1]} | {short_names[0]})", f"{h_b_given_a:.4f} бит/символ")
        
        excel_export_data["Условная_энтропия"] = pd.DataFrame([
            {"Параметр": f"H({short_names[0]}|{short_names[1]})", "Значение": h_a_given_b},
            {"Параметр": f"H({short_names[1]}|{short_names[0]})", "Значение": h_b_given_a},
        ])
        
        if num_texts >= 3:
            col3, col4 = st.columns(2)
            col3.metric(f"H(A|C) = H({short_names[0]} | {short_names[2]})", f"{h_a_given_c:.4f} бит/символ")
            col4.metric(f"H(C|A) = H({short_names[2]} | {short_names[0]})", f"{h_c_given_a:.4f} бит/символ")
        
        with st.expander("📖 Совместная энтропия H(A,B)"):
            st.write(f"H({short_names[0]},{short_names[1]}) = {joint_12:.4f} бит/символ (на {joint_len} символов)")
            if num_texts >= 3:
                st.write(f"H({short_names[0]},{short_names[2]}) = {joint_13:.4f} бит/символ")
                st.write(f"H({short_names[1]},{short_names[2]}) = {joint_23:.4f} бит/символ")
        
        excel_export_data["Совместная_энтропия"] = pd.DataFrame([
            {"Параметр": f"H({short_names[0]},{short_names[1]})", "Значение": joint_12, "Длина": joint_len},
        ])
        
        st.subheader("📊 Разница энтропии")
        diff_ab = abs(hs[0] - hs[1])
        st.write(f"**|H(A) - H(B)| = {diff_ab:.4f} бит/символ**")
        
        if num_texts >= 3:
            st.write(f"**|H(A) - H(C)| = {abs(hs[0] - hs[2]):.4f} бит/символ**")
            st.write(f"**|H(B) - H(C)| = {abs(hs[1] - hs[2]):.4f} бит/символ**")
        
        st.subheader("📈 График сравнения энтропии")
        fig_compare, ax_compare = plt.subplots(figsize=(8, 5), dpi=100)
        colors = ['blue', 'red', 'purple']
        bars = ax_compare.bar(short_names[:num_texts], hs[:num_texts], 
                              color=colors[:num_texts], edgecolor='black', width=0.6)
        
        for bar, val in zip(bars, hs[:num_texts]):
            ax_compare.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                           f'{val:.4f}', ha='center', va='bottom', fontsize=10)
        
        ax_compare.set_ylabel('Энтропия (бит/символ)', fontsize=12, fontweight='bold')
        ax_compare.set_title(f'Сравнение {entropy_type}', fontsize=14, fontweight='bold')
        ax_compare.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        st.pyplot(fig_compare)
        charts_export_data["Сравнение_энтропии"] = fig_compare

# ========== ЭКСПОРТ ==========
st.markdown("---")
st.subheader("💾 Экспорт результатов")

if excel_export_data or charts_export_data:
    if st.button("📥 Скачать результаты (Excel + графики)", use_container_width=True):
        with st.spinner("Подготовка файлов..."):
            zip_data = export_to_zip_with_charts(excel_export_data, charts_export_data)
            st.download_button(
                label="📦 Скачать ZIP-архив",
                data=zip_data,
                file_name="entropy_analysis_results.zip",
                mime="application/zip"
            )
            st.success("✅ Готово!")
else:
    st.info("Нет данных для экспорта")

st.caption("💡 Анализатор энтропии текста | H(A|B) — предсказуемость текста A по тексту B")
