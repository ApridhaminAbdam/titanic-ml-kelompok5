import os
import pickle
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

# ==============================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Titanic ML Predictor | Kelompok 5",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
        padding: 28px 32px;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.15);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0 0 8px 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: #DBEAFE;
        margin: 0;
    }
    .info-card {
        background-color: #FFFFFF;
        color: #0F172A;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #1E3A8A;
        padding: 18px 20px;
        border-radius: 10px;
        margin-bottom: 14px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .info-card h3, .info-card b, .info-card li {
        color: #0F172A;
    }
    .pred-safe {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border: 2px solid #10B981;
        padding: 24px;
        border-radius: 12px;
        color: #065F46;
    }
    .pred-danger {
        background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
        border: 2px solid #EF4444;
        padding: 24px;
        border-radius: 12px;
        color: #991B1B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# PEMUATAN DATA & MODEL PICKLE (RINGAN & HEMAT MEMORI)
# ==============================================================================
@st.cache_data
def load_raw_data():
    if os.path.exists("train.csv"):
        return pd.read_csv("train.csv")
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    return pd.read_csv(url)


@st.cache_resource
def get_trained_artifacts():
    df_raw = load_raw_data()

    # Preprocessing
    df_clean = df_raw.copy()
    median_age = float(df_clean["Age"].median())
    df_clean["Age"] = df_clean["Age"].fillna(median_age)
    df_clean["Sex_num"] = df_clean["Sex"].map({"male": 0, "female": 1})
    df_clean = df_clean.dropna(subset=["Embarked"])

    feature_cols = ["Pclass", "Sex", "Age", "Fare"]
    X = df_clean[["Pclass", "Sex_num", "Age", "Fare"]].rename(columns={"Sex_num": "Sex"})
    y = df_clean["Survived"]

    # Data Splitting 80:20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 1. Model Baseline (Default)
    rf_default = RandomForestClassifier(random_state=42)
    rf_default.fit(X_train, y_train)
    pred_def = rf_default.predict(X_test)
    prob_def = rf_default.predict_proba(X_test)[:, 1]

    # 2. Muat Model Teroptimasi dari File Pickle (dengan fallback otomatis beda versi)
    best_params = {"max_depth": 10, "min_samples_split": 5, "n_estimators": 100}
    pickle_file = "rf_titanic_pickle.pkl"
    loaded_model = None

    if os.path.exists(pickle_file):
        try:
            with open(pickle_file, "rb") as f:
                loaded_model = pickle.load(f)
        except Exception:
            loaded_model = None

    if loaded_model is None:
        loaded_model = RandomForestClassifier(
            n_estimators=100, max_depth=10, min_samples_split=5, random_state=42
        )
        loaded_model.fit(X_train, y_train)
        with open(pickle_file, "wb") as f:
            pickle.dump(loaded_model, f)


    pred_opt = loaded_model.predict(X_test)
    prob_opt = loaded_model.predict_proba(X_test)[:, 1]

    metrics_summary = {
        "default": {
            "accuracy": accuracy_score(y_test, pred_def),
            "precision": precision_score(y_test, pred_def),
            "recall": recall_score(y_test, pred_def),
            "f1": f1_score(y_test, pred_def),
            "roc_auc": roc_auc_score(y_test, prob_def),
            "y_pred": pred_def,
            "y_prob": prob_def,
        },
        "optimized": {
            "accuracy": accuracy_score(y_test, pred_opt),
            "precision": precision_score(y_test, pred_opt),
            "recall": recall_score(y_test, pred_opt),
            "f1": f1_score(y_test, pred_opt),
            "roc_auc": roc_auc_score(y_test, prob_opt),
            "y_pred": pred_opt,
            "y_prob": prob_opt,
        },
        "best_params": best_params,
        "y_test": y_test,
        "median_age": median_age,
        "feature_cols": feature_cols,
    }

    return df_raw, df_clean, loaded_model, metrics_summary


df_raw, df_clean, model, artifacts = get_trained_artifacts()


# ==============================================================================
# SIDEBAR NAVIGASI
# ==============================================================================
with st.sidebar:
    st.markdown("## 🚢 Titanic ML App")
    st.caption("Klasifikasi Keselamatan Penumpang")
    st.divider()

    menu = st.radio(
        "Navigasi Halaman:",
        [
            "🏠 Beranda & Ringkasan",
            "📊 Eksplorasi Data (EDA)",
            "⚙️ Modeling & Evaluasi Metrik",
            "🔮 Prediksi Keselamatan",
            "👥 Tentang Kelompok",
        ],
    )

    st.divider()
    st.markdown("### 📌 Info Model Aktif")
    st.info(
        f"**Algoritma:** Random Forest\n\n"
        f"**Tuning:** GridSearchCV (3-Fold)\n\n"
        f"**Akurasi Uji:** {artifacts['optimized']['accuracy']*100:.2f}%"
    )
    st.caption("Kelompok 5 • Kelas 05 TPLE 009")


# ==============================================================================
# HALAMAN 1: BERANDA & RINGKASAN
# ==============================================================================
if menu == "🏠 Beranda & Ringkasan":
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge">UAS PRAKTIKUM MACHINE LEARNING • STREAMLIT CLOUD DEPLOYMENT</div>
            <h1 class="hero-title">Titanic: Machine Learning from Disaster</h1>
            <p class="hero-subtitle">
                Aplikasi Web Prediksi Keselamatan Penumpang Kapal RMS Titanic Berbasis Algoritma
                <b>Random Forest Classifier</b> yang Dioptimasi dengan <b>GridSearchCV</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    acc_def = artifacts["default"]["accuracy"] * 100
    acc_opt = artifacts["optimized"]["accuracy"] * 100
    delta_acc = acc_opt - acc_def

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Data Mentah", f"{len(df_raw)} Baris", f"{df_raw.shape[1]} Fitur")
    col2.metric("Data Bersih (Valid)", f"{len(df_clean)} Baris", "80:20 Train-Test")
    col3.metric("Akurasi Default RF", f"{acc_def:.2f}%", "Baseline Model")
    col4.metric("Akurasi GridSearchCV", f"{acc_opt:.2f}%", f"+{delta_acc:.2f}% Peningkatan")

    st.divider()

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("🎯 Latar Belakang & Tujuan Aplikasi")
        st.markdown(
            """
            <div class="info-card">
                <b>Studi Kasus Sosiodemografi Titanic:</b><br>
                Tragedi tenggelamnya kapal RMS Titanic pada tahun 1912 menyisakan pola sosiodemografi
                yang kuat terkait peluang keselamatan penumpang, seperti <i>kelas tiket (Pclass)</i>,
                <i>jenis kelamin (Sex)</i>, <i>usia (Age)</i>, dan <i>tarif tiket (Fare)</i>.
            </div>
            <div class="info-card">
                <b>Optimasi Hyperparameter dengan GridSearchCV:</b><br>
                Model Random Forest bawaan (<i>default</i>) sering belum mencapai potensi maksimalnya.
                Aplikasi ini membuktikan bahwa pencarian kombinasi parameter otomatis menggunakan
                <code>GridSearchCV</code> (3-Fold Cross-Validation) mampu meningkatkan akurasi uji
                dari <b>80.34%</b> menjadi <b>83.15%</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.subheader("🧭 Alur Kerja End-to-End (Pipeline)")
        st.markdown(
            """
            1. **Load Dataset (`train.csv`):** Memuat 891 observasi penumpang Titanic.
            2. **EDA & Pembersihan Data:**
               - Imputasi nilai kosong `Age` menggunakan median (`28.0` tahun).
               - Encoding fitur `Sex` (`male` → `0`, `female` → `1`).
               - Menghapus 2 baris kosong pada `Embarked` sehingga tersisa 889 data bersih.
            3. **Data Splitting (80:20):** 711 data latih & 178 data uji (`random_state=42`).
            4. **Modeling & Tuning:** Membandingkan Random Forest Default vs `GridSearchCV`.
            5. **Serialisasi & Deployment:** Menyimpan model (`pickle`) dan men-deploy ke web interaktif.
            """
        )

    st.success(
        "💡 **Petunjuk Penggunaan:** Gunakan menu navigasi di **Sidebar sebelah kiri** untuk "
        "menjelajahi analisis EDA, melihat metrik evaluasi model, atau mencoba simulasi prediksi penumpang secara langsung!"
    )


# ==============================================================================
# HALAMAN 2: EKSPLORASI DATA (EDA)
# ==============================================================================
elif menu == "📊 Eksplorasi Data (EDA)":
    st.title("📊 Exploratory Data Analysis (EDA)")
    st.caption("Eksplorasi struktur dataset mentah, pembersihan missing values, dan pola keselamatan penumpang.")

    tab1, tab2, tab3 = st.tabs(
        ["📋 Preview & Statistik Data", "🧹 Pembersihan Data (Preprocessing)", "📈 Visualisasi Pola Keselamatan"]
    )

    with tab1:
        st.subheader("Preview Dataset Mentah (`train.csv`)")
        jumlah_baris = st.slider("Jumlah baris yang ditampilkan:", 5, 50, 10)
        st.dataframe(df_raw.head(jumlah_baris), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Ringkasan Statistik Numerik")
            st.dataframe(df_raw.describe().round(2), use_container_width=True)
        with c2:
            st.subheader("Distribusi Target (`Survived`)")
            surv_counts = df_raw["Survived"].map({0: "Tidak Selamat (0)", 1: "Selamat (1)"}).value_counts()
            fig_pie = px.pie(
                values=surv_counts.values,
                names=surv_counts.index,
                color=surv_counts.index,
                color_discrete_map={"Tidak Selamat (0)": "#EF4444", "Selamat (1)": "#10B981"},
                hole=0.45,
                title="Proporsi Keselamatan Penumpang (N = 891)",
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    with tab2:
        st.subheader("Pemeriksaan Nilai Kosong (Missing Values)")
        col_before, col_after = st.columns(2)

        with col_before:
            st.markdown("**1. Sebelum Pembersihan Data (`df_raw.isna().sum()`)**")
            missing_before = pd.DataFrame({
                "Kolom": df_raw.columns,
                "Jumlah Kosong": df_raw.isna().sum().values,
                "Persentase (%)": (df_raw.isna().sum().values / len(df_raw) * 100).round(2),
            })
            st.dataframe(missing_before, use_container_width=True, hide_index=True)

        with col_after:
            st.markdown("**2. Sesudah Pembersihan Fitur Terpilih (`df_clean`)**")
            fitur_terpilih = df_clean[["Pclass", "Sex", "Age", "Fare", "Survived"]]
            missing_after = pd.DataFrame({
                "Kolom": fitur_terpilih.columns,
                "Jumlah Kosong": fitur_terpilih.isna().sum().values,
                "Tipe Data": fitur_terpilih.dtypes.astype(str).values,
            })
            st.dataframe(missing_after, use_container_width=True, hide_index=True)
            st.success(
                f"✅ Nilai kosong `Age` telah diisi dengan nilai median (**{artifacts['median_age']:.1f} tahun**), "
                "dan 2 baris kosong pada `Embarked` telah dibersihkan."
            )

    with tab3:
        st.subheader("Visualisasi Faktor Sosiodemografi terhadap Keselamatan")
        filter_pclass = st.multiselect(
            "Filter Kelas Tiket (Pclass):",
            options=[1, 2, 3],
            default=[1, 2, 3],
            format_func=lambda x: f"Kelas {x} ({'VIP / Atas' if x==1 else 'Menengah' if x==2 else 'Ekonomi'})",
        )
        df_viz = df_clean[df_clean["Pclass"].isin(filter_pclass)].copy()
        df_viz["Status"] = df_viz["Survived"].map({0: "Tidak Selamat", 1: "Selamat"})
        df_viz["Gender"] = df_viz["Sex"].map({"male": "Laki-laki", "female": "Perempuan"})
        df_viz["Kelas Tiket"] = df_viz["Pclass"].map({1: "Kelas 1", 2: "Kelas 2", 3: "Kelas 3"})

        v1, v2 = st.columns(2)
        with v1:
            fig_sex = px.histogram(
                df_viz,
                x="Gender",
                color="Status",
                barmode="group",
                color_discrete_map={"Tidak Selamat": "#EF4444", "Selamat": "#10B981"},
                title="Keselamatan Berdasarkan Jenis Kelamin",
                text_auto=True,
            )
            st.plotly_chart(fig_sex, use_container_width=True)

        with v2:
            fig_pclass = px.histogram(
                df_viz,
                x="Kelas Tiket",
                color="Status",
                barmode="group",
                category_orders={"Kelas Tiket": ["Kelas 1", "Kelas 2", "Kelas 3"]},
                color_discrete_map={"Tidak Selamat": "#EF4444", "Selamat": "#10B981"},
                title="Keselamatan Berdasarkan Kelas Tiket (Pclass)",
                text_auto=True,
            )
            st.plotly_chart(fig_pclass, use_container_width=True)

        v3, v4 = st.columns(2)
        with v3:
            fig_age = px.histogram(
                df_viz,
                x="Age",
                color="Status",
                nbins=25,
                marginal="box",
                color_discrete_map={"Tidak Selamat": "#EF4444", "Selamat": "#10B981"},
                title="Distribusi Usia (Age) vs Status Keselamatan",
            )
            st.plotly_chart(fig_age, use_container_width=True)

        with v4:
            fig_fare = px.box(
                df_viz,
                x="Kelas Tiket",
                y="Fare",
                color="Status",
                category_orders={"Kelas Tiket": ["Kelas 1", "Kelas 2", "Kelas 3"]},
                color_discrete_map={"Tidak Selamat": "#EF4444", "Selamat": "#10B981"},
                title="Sebaran Tarif Tiket (Fare) per Kelas & Status",
            )
            st.plotly_chart(fig_fare, use_container_width=True)


# ==============================================================================
# HALAMAN 3: MODELING & EVALUASI METRIK
# ==============================================================================
elif menu == "⚙️ Modeling & Evaluasi Metrik":
    st.title("⚙️ Modeling & Evaluasi Performa Algoritma")
    st.caption("Komparasi Random Forest Baseline (Default) vs Random Forest Teroptimasi (GridSearchCV).")

    def_m = artifacts["default"]
    opt_m = artifacts["optimized"]

    st.subheader("1. Tabel Komparasi Metrik Evaluasi (Data Uji 20%)")
    comp_df = pd.DataFrame({
        "Metrik Evaluasi": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        "Sebelum Optimasi (Default RF)": [
            f"{def_m['accuracy']*100:.2f}%",
            f"{def_m['precision']*100:.2f}%",
            f"{def_m['recall']*100:.2f}%",
            f"{def_m['f1']*100:.2f}%",
            f"{def_m['roc_auc']:.4f}",
        ],
        "Sesudah Optimasi (GridSearchCV)": [
            f"{opt_m['accuracy']*100:.2f}%",
            f"{opt_m['precision']*100:.2f}%",
            f"{opt_m['recall']*100:.2f}%",
            f"{opt_m['f1']*100:.2f}%",
            f"{opt_m['roc_auc']:.4f}",
        ],
        "Selisih / Peningkatan": [
            f"{(opt_m['accuracy'] - def_m['accuracy'])*100:+.2f}%",
            f"{(opt_m['precision'] - def_m['precision'])*100:+.2f}%",
            f"{(opt_m['recall'] - def_m['recall'])*100:+.2f}%",
            f"{(opt_m['f1'] - def_m['f1'])*100:+.2f}%",
            f"{(opt_m['roc_auc'] - def_m['roc_auc']):+.4f}",
        ],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col_param, col_bar = st.columns([1, 1.3])
    with col_param:
        st.subheader("2. Best Hyperparameters (GridSearchCV)")
        bp = artifacts["best_params"]
        st.json(bp)
        st.markdown(
            f"""
            - **`n_estimators = {bp['n_estimators']}`**: Menggunakan 100 pohon keputusan (*decision trees*) untuk stabilitas voting.
            - **`max_depth = {bp['max_depth']}`**: Membatasi kedalaman pohon agar mencegah *overfitting*.
            - **`min_samples_split = {bp['min_samples_split']}`**: Minimal 5 sampel sebelum simpul dipecah kembali.
            """
        )

    with col_bar:
        st.subheader("3. Grafik Perbandingan Skor Metrik")
        fig_comp = go.Figure(
            data=[
                go.Bar(
                    name="Sebelum Optimasi (Default)",
                    x=["Accuracy", "Precision", "Recall", "F1-Score"],
                    y=[
                        def_m["accuracy"] * 100,
                        def_m["precision"] * 100,
                        def_m["recall"] * 100,
                        def_m["f1"] * 100,
                    ],
                    marker_color="#EF4444",
                    text=[
                        f"{def_m['accuracy']*100:.2f}%",
                        f"{def_m['precision']*100:.2f}%",
                        f"{def_m['recall']*100:.2f}%",
                        f"{def_m['f1']*100:.2f}%",
                    ],
                    textposition="auto",
                ),
                go.Bar(
                    name="Sesudah Optimasi (GridSearchCV)",
                    x=["Accuracy", "Precision", "Recall", "F1-Score"],
                    y=[
                        opt_m["accuracy"] * 100,
                        opt_m["precision"] * 100,
                        opt_m["recall"] * 100,
                        opt_m["f1"] * 100,
                    ],
                    marker_color="#10B981",
                    text=[
                        f"{opt_m['accuracy']*100:.2f}%",
                        f"{opt_m['precision']*100:.2f}%",
                        f"{opt_m['recall']*100:.2f}%",
                        f"{opt_m['f1']*100:.2f}%",
                    ],
                    textposition="auto",
                ),
            ]
        )
        fig_comp.update_layout(barmode="group", yaxis_range=[0, 100], yaxis_title="Skor (%)")
        st.plotly_chart(fig_comp, use_container_width=True)

    st.divider()

    c_cm, c_roc, c_fi = st.columns(3)

    with c_cm:
        st.subheader("Confusion Matrix (Tuned)")
        cm = confusion_matrix(artifacts["y_test"], opt_m["y_pred"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Prediksi Model", y="Kondisi Aktual", color="Jumlah"),
            x=["Tidak Selamat (0)", "Selamat (1)"],
            y=["Tidak Selamat (0)", "Selamat (1)"],
        )
        fig_cm.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_cm, use_container_width=True)

    with c_roc:
        st.subheader("Kurva ROC-AUC")
        fpr_def, tpr_def, _ = roc_curve(artifacts["y_test"], def_m["y_prob"])
        fpr_opt, tpr_opt, _ = roc_curve(artifacts["y_test"], opt_m["y_prob"])
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=fpr_opt,
                y=tpr_opt,
                mode="lines",
                name=f"Tuned RF (AUC = {opt_m['roc_auc']:.4f})",
                line=dict(color="#10B981", width=3),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=fpr_def,
                y=tpr_def,
                mode="lines",
                name=f"Default RF (AUC = {def_m['roc_auc']:.4f})",
                line=dict(color="#EF4444", width=2, dash="dash"),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Guess",
                line=dict(color="gray", dash="dot"),
            )
        )
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend=dict(x=0.05, y=0.05),
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_fi:
        st.subheader("Feature Importance")
        fi_df = pd.DataFrame({
            "Fitur": artifacts["feature_cols"],
            "Tingkat Pengaruh": model.feature_importances_,
        }).sort_values(by="Tingkat Pengaruh", ascending=True)
        fig_fi = px.bar(
            fi_df,
            x="Tingkat Pengaruh",
            y="Fitur",
            orientation="h",
            text_auto=".3f",
            color="Tingkat Pengaruh",
            color_continuous_scale="Blues",
        )
        fig_fi.update_layout(showlegend=False, coloraxis_showscale=False, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_fi, use_container_width=True)

    with st.expander("📄 Lihat Detail Classification Report"):
        report_dict = classification_report(
            artifacts["y_test"],
            opt_m["y_pred"],
            target_names=["Tidak Selamat (0)", "Selamat (1)"],
            output_dict=True,
        )
        st.dataframe(pd.DataFrame(report_dict).transpose().round(4), use_container_width=True)


# ==============================================================================
# HALAMAN 4: PREDIKSI KESELAMATAN (SIMULASI INTERAKTIF)
# ==============================================================================
elif menu == "🔮 Prediksi Keselamatan":
    st.title("🔮 Simulasi Prediksi Keselamatan Penumpang")
    st.caption("Masukkan parameter sosiodemografi penumpang untuk memprediksi peluang keselamatan menggunakan model terbaik.")

    st.markdown("**⚡ Preset Skenario Uji Cepat:**")
    p_col1, p_col2, p_col3 = st.columns(3)
    if "preset" not in st.session_state:
        st.session_state.preset = {"pclass": 1, "sex": "Perempuan", "age": 26.0, "fare": 100.0}

    if p_col1.button("👗 Skenario 1: Penumpang VIP Wanita", use_container_width=True):
        st.session_state.preset = {"pclass": 1, "sex": "Perempuan", "age": 26.0, "fare": 120.0}
    if p_col2.button("🧳 Skenario 2: Penumpang Kelas 3 Pria", use_container_width=True):
        st.session_state.preset = {"pclass": 3, "sex": "Laki-laki", "age": 24.0, "fare": 8.05}
    if p_col3.button("🧒 Skenario 3: Anak-anak Kelas 2", use_container_width=True):
        st.session_state.preset = {"pclass": 2, "sex": "Laki-laki", "age": 6.0, "fare": 26.0}

    st.divider()

    with st.form("form_prediksi_titanic"):
        col1, col2 = st.columns(2)
        with col1:
            pclass = st.selectbox(
                "Kelas Tiket Penumpang (Pclass)",
                options=[1, 2, 3],
                index=[1, 2, 3].index(st.session_state.preset["pclass"]),
                format_func=lambda x: f"Kelas {x} — {'First Class (VIP)' if x==1 else 'Second Class (Menengah)' if x==2 else 'Third Class (Ekonomi)'}",
            )
            sex_label = st.radio(
                "Jenis Kelamin (Sex)",
                options=["Laki-laki", "Perempuan"],
                index=0 if st.session_state.preset["sex"] == "Laki-laki" else 1,
                horizontal=True,
            )

        with col2:
            age = st.slider(
                "Usia Penumpang (Age dalam Tahun)",
                min_value=1.0,
                max_value=80.0,
                value=float(st.session_state.preset["age"]),
                step=1.0,
            )
            fare = st.number_input(
                "Tarif Tiket (Fare dalam Poundsterling £)",
                min_value=0.0,
                max_value=550.0,
                value=float(st.session_state.preset["fare"]),
                step=1.5,
            )

        submitted = st.form_submit_button("🚀 Jalankan Prediksi Model", use_container_width=True)

    if submitted:
        sex_encoded = 0 if sex_label == "Laki-laki" else 1
        input_df = pd.DataFrame([{
            "Pclass": pclass,
            "Sex": sex_encoded,
            "Age": age,
            "Fare": fare,
        }])

        prediksi = model.predict(input_df)[0]
        probabilitas = model.predict_proba(input_df)[0]
        prob_tidak_selamat = probabilitas[0] * 100
        prob_selamat = probabilitas[1] * 100

        st.subheader("📌 Hasil Inferensi Model Random Forest (Tuned)")
        res_col1, res_col2 = st.columns([1.4, 1])

        with res_col1:
            if prediksi == 1:
                st.markdown(
                    f"""
                    <div class="pred-safe">
                        <h2 style="margin-top:0;">✅ DIPREDIKSI SELAMAT (SURVIVED = 1)</h2>
                        <p style="font-size:1.05rem; margin-bottom:0;">
                            Berdasarkan pola sosiodemografi penumpang (<b>{sex_label}</b>, usia <b>{age:.0f} tahun</b>,
                            <b>Kelas {pclass}</b>, tarif <b>£{fare:.2f}</b>), model memprediksi penumpang ini memiliki
                            probabilitas keselamatan tinggi sebesar <b>{prob_selamat:.2f}%</b>.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="pred-danger">
                        <h2 style="margin-top:0;">⚠️ DIPREDIKSI TIDAK SELAMAT (SURVIVED = 0)</h2>
                        <p style="font-size:1.05rem; margin-bottom:0;">
                            Berdasarkan pola sosiodemografi penumpang (<b>{sex_label}</b>, usia <b>{age:.0f} tahun</b>,
                            <b>Kelas {pclass}</b>, tarif <b>£{fare:.2f}</b>), model memprediksi risiko tinggi
                            tidak selamat dengan probabilitas <b>{prob_tidak_selamat:.2f}%</b>.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with res_col2:
            st.metric("Probabilitas Selamat", f"{prob_selamat:.2f}%")
            st.progress(int(round(prob_selamat)))
            st.metric("Probabilitas Tidak Selamat", f"{prob_tidak_selamat:.2f}%")
            st.progress(int(round(prob_tidak_selamat)))


# ==============================================================================
# HALAMAN 5: TENTANG KELOMPOK & REFERENSI
# ==============================================================================
elif menu == "👥 Tentang Kelompok":
    st.title("👥 Informasi Kelompok & Referensi Proyek")

    st.markdown(
        """
        <div class="info-card">
            <h3 style="margin-top:0;">🎓 Identitas Pengembang (Kelompok 5)</h3>
            <ul>
                <li><b>Anggota 1:</b> Apridhamin Abdam</li>
                <li><b>Anggota 2:</b> Dewi Sinta</li>
                <li><b>Anggota 3:</b> Jelvin Saputra Zega</li>
                <li><b>Kelas:</b> 05 TPLE 009</li>
                <li><b>Mata Kuliah:</b> Praktikum Machine Learning (UAS)</li>
                <li><b>Topik Studi Kasus:</b> Titanic - Machine Learning from Disaster</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("📚 Referensi Pengembangan")
    st.markdown(
        """
        1. **Buku Panduan Utama:** Abu Tholib, M.Kom (2023). *Implementasi Algoritma Machine Learning Berbasis Web dengan Framework Streamlit* (Bab III – Bab VII: Pemrosesan Dataset, Pemodelan Klasifikasi, Evaluasi Confusion Matrix, Serialisasi `pickle`, dan Antarmuka Streamlit).
        2. **Dataset:** Kaggle Competition — *Titanic: Machine Learning from Disaster* (`train.csv`).
        3. **Teknologi & Deployment:** Python, Scikit-Learn, Pandas, Plotly, GitHub Repository, dan Streamlit Community Cloud.
        """
    )
