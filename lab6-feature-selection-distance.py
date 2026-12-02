import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ตั้งค่าหน้าเว็บ Streamlit
st.set_page_config(
    page_title="Lab 6: Feature Distance Calculation", layout="wide"
)

st.title("📊 Lab 6: การคำนวณหาค่า Distance ของ Feature")
st.write(
    "โปรแกรมคำนวณค่า Distance ระหว่าง 2 กลุ่มข้อมูล (Classes) เพื่อเปรียบเทียบว่า Feature ไหน หรือชุด Feature ใดดีที่สุด"
)

sample_data_path = Path(__file__).resolve().parent / "World Population Growth.csv"

df = None
if sample_data_path.exists():
    df = pd.read_csv(sample_data_path)
else:
    st.warning("ไม่พบไฟล์ 'World Population Growth.csv'")

if df is not None:
    st.subheader("📌 ตัวอย่างข้อมูล (Dataset Preview)")
    st.dataframe(df.head())

    # ทำความสะอาดข้อมูลเบื้องต้น (เผื่อมีเครื่องหมาย , หรือ % ใน Text)
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                cleaned = (
                    df[col]
                    .astype(str)
                    .str.replace("%", "")
                    .str.replace(",", "")
                    .str.strip()
                )
                df[col] = pd.to_numeric(cleaned)
            except Exception:
                pass

    # ดึงคอลัมน์ที่เป็นตัวเลขเท่านั้น
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        st.error(
            "ไฟล์ CSV ต้องมีคอลัมน์ที่เป็นตัวเลขอย่างน้อย 2 คอลัมน์ขึ้นไป"
        )
    else:
        # ---------------------------------------------------------
        # การแบ่ง Class และการเลือก Feature
        # ---------------------------------------------------------
        st.sidebar.subheader("⚙️ กำหนดเงื่อนไขการทดลอง")

        # เนื่องจากโจทย์ระบุให้ทดสอบจาก Two Class Data
        # กรณี dataset ไม่มี Target Label เราจะแบ่งข้อมูลออกเป็น 2 ครึ่งสำหรับทดสอบ
        split_method = st.sidebar.radio(
            "รูปแบบการแบ่ง 2 Class:",
            ["แบ่งข้อมูลตามสัดส่วนครึ่งหนึ่ง (Half Split)", "ระบุคอลัมน์ Class"],
        )

        class1_data = None
        class2_data = None
        feature_cols = []

        if split_method == "แบ่งข้อมูลตามสัดส่วนครึ่งหนึ่ง (Half Split)":
            feature_cols = st.sidebar.multiselect(
                "เลือก Feature ที่ต้องการทดสอบ:",
                options=numeric_cols,
                default=numeric_cols[:4]
                if len(numeric_cols) >= 4
                else numeric_cols,
            )

            mid_idx = len(df) // 2
            class1_data = df.iloc[:mid_idx]
            class2_data = df.iloc[mid_idx:]
            st.info(
                f"แบ่งข้อมูลเป็น Class 1 (แถว 0 ถึง {mid_idx - 1}) และ Class 2 (แถว {mid_idx} ถึง {len(df) - 1})"
            )

        else: # ระบุคอลัมน์ Class
            target_col = st.sidebar.selectbox(
                "เลือกคอลัมน์ที่เป็น Class:", df.columns
            )
            available_features = [c for c in numeric_cols if c != target_col]
            feature_cols = st.sidebar.multiselect(
                "เลือก Feature ที่ต้องการทดสอบ:",
                options=available_features,
                default=available_features[:4]
                if len(available_features) >= 4
                else available_features,
            )

            unique_classes = df[target_col].unique()
            if len(unique_classes) >= 2:
                c1 = st.sidebar.selectbox("เลือก Class 1:", unique_classes, index=0)
                c2 = st.sidebar.selectbox("เลือก Class 2:", unique_classes, index=1)
                class1_data = df[df[target_col] == c1]
                class2_data = df[df[target_col] == c2]
            else:
                st.error("คอลัมน์ Class ที่เลือกต้องมีอย่างน้อย 2 กลุ่ม")

        # ---------------------------------------------------------
        # ฟังก์ชันคำนวณสูตร Distance
        # ---------------------------------------------------------
        # สูตรที่ 1: สำหรับ Single Feature (Univariate Distance)
        def calc_univariate_distance(s1, s2):
            mu_i, mu_j = s1.mean(), s2.mean()
            var_i, var_j = s1.var(ddof=1), s2.var(ddof=1)

            # ป้องกันกรณี Variance เป็น 0
            if var_i == 0 or var_j == 0:
                return 0.0

            term1 = 0.5 * ((var_j / var_i) + (var_i / var_j) - 2)
            term2 = 0.5 * ((mu_i - mu_j) ** 2) * ((1 / var_i) + (1 / var_j))
            return term1 + term2

        # สูตรที่ 2: สำหรับ Multiple Features (Multivariate Distance)
        def calc_multivariate_distance(df1, df2):
            mu_i = df1.mean().values.reshape(-1, 1)
            mu_j = df2.mean().values.reshape(-1, 1)

            cov_i = df1.cov().values
            cov_j = df2.cov().values

            # ป้องกัน Singular Matrix (Matrix ที่หา Invert ไม่ได้)
            try:
                inv_cov_i = np.linalg.inv(cov_i)
                inv_cov_j = np.linalg.inv(cov_j)
            except np.linalg.LinAlgError:
                inv_cov_i = np.linalg.pinv(cov_i)
                inv_cov_j = np.linalg.pinv(cov_j)

            I = np.eye(len(df1.columns))

            # คำนวณ Trace Term
            trace_term = np.trace(inv_cov_i @ cov_j + inv_cov_j @ cov_i - 2 * I)

            # คำนวณ Quadratic Term
            diff = mu_i - mu_j
            quad_term = (diff.T @ (inv_cov_i + inv_cov_j) @ diff)[0, 0]

            d_ij = 0.5 * trace_term + 0.5 * quad_term
            return d_ij

        # ---------------------------------------------------------
        # การประมวลผลคำนวณ Distance
        # ---------------------------------------------------------
        if (
            class1_data is not None
            and class2_data is not None
            and len(feature_cols) > 0
        ):
            st.divider()
            st.subheader("1️ คำนวณ Distance แบบราย Feature (Single Feature)")

            single_results = []
            for col in feature_cols:
                d = calc_univariate_distance(
                    class1_data[col], class2_data[col]
                )
                single_results.append({"Feature": col, "Distance": d})

            res_single_df = (
                pd.DataFrame(single_results)
                .sort_values(by="Distance", ascending=False)
                .reset_index(drop=True)
            )
            st.dataframe(res_single_df, use_container_width=True)

            best_single = res_single_df.iloc[0]
            st.success(
                f"🏆 **Feature เดี่ยวที่ดีที่สุด:** `{best_single['Feature']}` (ค่า Distance = {best_single['Distance']:.4f})"
            )

            # ---------------------------------------------------------
            st.divider()
            st.subheader(
                "2️ คำนวณ Distance แบบชุด Feature (Feature Combinations)"
            )

            num_features = len(feature_cols)
            half_num = max(1, num_features // 2)

            st.write(
                f"- **ทดสอบแบบครึ่งหนึ่ง (จำนวน {half_num} Features):**"
            )

            multi_results = []

            # ชุดครึ่งหนึ่งของ Feature
            if num_features >= 2:
                combos_half = list(
                    itertools.combinations(feature_cols, half_num)
                )
                for combo in combos_half:
                    cols = list(combo)
                    d = calc_multivariate_distance(
                        class1_data[cols], class2_data[cols]
                    )
                    multi_results.append(
                        {
                            "Combination Type": f"Half ({half_num} Features)",
                            "Features": ", ".join(cols),
                            "Distance": d,
                        }
                    )

            # ชุด Feature ทั้งหมด (All Features)
            d_all = calc_multivariate_distance(
                class1_data[feature_cols], class2_data[feature_cols]
            )
            multi_results.append(
                {
                    "Combination Type": f"All ({num_features} Features)",
                    "Features": ", ".join(feature_cols),
                    "Distance": d_all,
                }
            )

            res_multi_df = (
                pd.DataFrame(multi_results)
                .sort_values(by="Distance", ascending=False)
                .reset_index(drop=True)
            )
            st.dataframe(res_multi_df, use_container_width=True)

            best_multi = res_multi_df.iloc[0]
            st.success(
                f"🏆 **ชุด Feature ที่ดีที่สุด:** `{best_multi['Features']}` (ค่า Distance = {best_multi['Distance']:.4f})"
            )