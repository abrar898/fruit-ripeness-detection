"""Evaluation page: the real results saved by train_model.py."""

import os

import streamlit as st

from utils.ui import (BASE_FOLDER, get_model, page_header, read_best_model_scores,
                      results_folder_for, stat_card)

model_data = get_model()
folder = results_folder_for(model_data["model_name"])
page_header("📊 Model evaluation",
            "Actual results from train_model.py. Test scores come from fruits the model "
            "never saw during training.")

comparison, best = read_best_model_scores(model_data["model_name"])
if comparison is None:
    st.info("No results yet. Run  `python train_model.py`  to create them.")
    st.stop()

columns = st.columns(4)
stat_card(columns[0], "Best model", best["Model"])
stat_card(columns[1], "Test accuracy", f"{best['Test_Accuracy'] * 100:.1f}%")
stat_card(columns[2], "Test F1 (macro)", f"{best['Test_F1']:.2f}")
stat_card(columns[3], "Cross-validation F1", f"{best['CV_F1_Mean']:.2f}")
st.write("")

matrix_tab, compare_tab, features_tab, data_tab = st.tabs(
    ["🧮 Confusion matrix", "⚖️ Compare models", "🎨 Features", "🗂️ Dataset"])


def show_graph(tab, file_name, caption):
    path = os.path.join(folder, file_name)
    if os.path.exists(path):
        tab.image(path, caption=caption, width="stretch")
    else:
        tab.info(f"{file_name} not found. Run train_model.py.")


with matrix_tab:
    left, right = st.columns([3, 2], gap="large")
    show_graph(left, "7_confusion_matrix.png", "Confusion matrix (best model, test set)")
    right.markdown("**How to read it**")
    right.caption("Rows are the true class, columns are what the model predicted. "
                  "Numbers on the diagonal are correct; everything else is a mistake. "
                  "Most mistakes are between neighbouring classes (Unripe ↔ Semi-ripe, "
                  "Semi-ripe ↔ Ripe), because ripening is gradual.")

with compare_tab:
    st.dataframe(comparison, width="stretch", hide_index=True)
    show_graph(st, "6_model_comparison.png", "KNN, Decision Tree, Random Forest and SVM")

with features_tab:
    left, right = st.columns(2)
    show_graph(left, "8_feature_importance.png", "Which features matter most")
    show_graph(right, "5_correlation_heatmap.png", "How the features relate to each other")

with data_tab:
    left, right = st.columns(2)
    show_graph(left, "1_class_distribution.png", "Samples per class")
    show_graph(right, "3_scatter_hue_vs_saturation.png", "Hue vs saturation")

summary_path = os.path.join(folder, "results_summary.md")
if os.path.exists(summary_path):
    with st.expander("Full results summary (classification report, warnings)"):
        st.markdown(open(summary_path, encoding="utf-8").read())
st.caption(f"Files: `{os.path.relpath(folder, BASE_FOLDER)}`")
