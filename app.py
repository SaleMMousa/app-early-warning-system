import streamlit as st
import pandas as pd
from google_play_scraper import search,Sort,reviews
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

import plotly.express as px

import os


# 1. إعدادات الصفحة الأساسية
st.set_page_config(
    page_title="نظام الإنذار المبكر وتحليل المنافسين",
    page_icon="📱",
    layout="wide"
)

# تحويل اتجاه الصفحة بالكامل إلى اليمين (RTL) للعربية
st.markdown("""
    <style>
    .stApp, .main, .block-container {
        direction: rtl;
        text-align: right;
    }
    h1, h2, h3, h4, h5, h6, p, label, .stMarkdown, .stTextInput, .stSelectbox, .stMultiSelect {
        direction: rtl;
        text-align: right;
    }
    input {
        direction: rtl;
        text-align: right;
    }
    </style>
""", unsafe_allow_html=True)


st.title("📱 نظام الإنذار المبكر لتطبيقات الموبايل وتحليل المنافسين")
st.markdown("ابحث عن تطبيقك والتطبيقات المنافسة على متجر Google Play لسحب المراجعات وتحليلها.")

# 2. تهيئة ذاكرة الجلسة (Session State) لحفظ نتائج البحث
if "search_results" not in st.session_state:
    st.session_state.search_results = []


if "reviews_df" not in st.session_state:          # <-- Q2
    st.session_state.reviews_df = pd.DataFrame()  

if "best_model" not in st.session_state:            # <-- Q3
    st.session_state.best_model = None
if "best_model_name" not in st.session_state:
    st.session_state.best_model_name = ""
if "model_columns" not in st.session_state:
    st.session_state.model_columns = []
if "feature_importance" not in st.session_state:
    st.session_state.feature_importance = None
if "benchmark_results" not in st.session_state:
    st.session_state.benchmark_results = None


if "executive_report" not in st.session_state:           # <-- Q5
    st.session_state.executive_report = ""



# ==========================================================
# المرحلة الأولى: البحث الديناميكي واختيار المنافسين
# ==========================================================
st.header("1️⃣ البحث الديناميكي واختيار المنافسين")

col_search, col_btn = st.columns([4, 1])
with col_search:
    search_query = st.text_input(
        "اكتب اسم التطبيق أو الفئة للبحث في Google Play (مثال: Talabat, Careem, Bank):",
        placeholder="مثال: Talabat"
    )
with col_btn:
    st.write("")
    st.write("")
    search_clicked = st.button("🔍 بحث", use_container_width=True)

# تنفيذ البحث عند الضغط على الزر
if search_clicked and search_query.strip():
    with st.spinner("جاري البحث في متجر Google Play..."):
        try:
            results = search(search_query.strip(), lang="ar", country="ps", n_hits=10)
            st.session_state.search_results = results
            if not results:
                st.warning("لم يتم العثور على تطبيقات مطابقة. جرب اسماً آخر.")
        except Exception as e:
            st.error(f"حدث خطأ أثناء الاتصال بالمتجر: {e}")

# عرض خيارات الاختيار إذا توفرت نتائج بحث
if st.session_state.search_results:
    # تحويل النتائج إلى قاموس يربط (اسم التطبيق + المعرف) بكامل بيانات التطبيق
    app_options = {
        f"{app['title']} ({app['appId']})": app
        for app in st.session_state.search_results
    }
    option_labels = list(app_options.keys())

    st.subheader("تحديد التطبيقات وعدد المراجعات")
    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        primary_label = st.selectbox(
            "اختر التطبيق الأساسي (تطبيقنا):",
            options=option_labels,
            index=0
        )

    with col2:
        # استبعاد التطبيق الأساسي من قائمة المنافسين
        available_competitors = [lbl for lbl in option_labels if lbl != primary_label]
        competitor_labels = st.multiselect(
            "اختر التطبيقات المنافسة (من 2 إلى 4 تطبيقات):",
            options=available_competitors,
            max_selections=4
        )

    with col3:
        review_count = st.slider(
            "عدد المراجعات لكل تطبيق:",
            min_value=50,
            max_value=300,
            value=100,
            step=50
        )

    # التحقق من صحة الاختيار وعرض الملخص
    if len(competitor_labels) < 2:
        st.info("💡 يرجى اختيار **تطبيقين منافسين على الأقل** (بحد أقصى 4) للمتابعة.")
    else:
        st.success(f"✅ تم تحديد التطبيق الأساسي و **{len(competitor_labels)}** تطبيقات منافسة بنجاح!")
        primary_app = app_options[primary_label]
        competitor_apps = [app_options[lbl] for lbl in competitor_labels]
        
        # عرض تأكيد البيانات المختارة (للتأكد من عمل المرحلة)
        with st.expander("عرض تفاصيل التطبيقات المختارة (للفحص)"):
            st.write("**التطبيق الأساسي:**", primary_app["title"], "| ID:", primary_app["appId"])
            for comp in competitor_apps:
                st.write("**منافس:**", comp["title"], "| ID:", comp["appId"])
            st.write("**عدد المراجعات المطلوب سحبها لكل تطبيق:**", review_count)
     
     
     
        # ==========================================================
        # المرحلة الثانية: سحب البيانات وهندسة الميزات الآلية
        # ==========================================================
        st.markdown("---")
        st.header("2️⃣ سحب البيانات وهندسة الميزات الآلية")

        if st.button("🚀 ابدأ سحب المراجعات وتجهيز البيانات", type="primary"):
            selected_apps = [(primary_app["title"], primary_app["appId"], "تطبيقنا الأساسي")] + [
                (comp["title"], comp["appId"], "منافس") for comp in competitor_apps
            ]

            all_dfs = []
            progress_bar = st.progress(0)

            for idx, (app_name, app_id, app_role) in enumerate(selected_apps):
                with st.spinner(f"جاري سحب مراجعات: {app_name}..."):
                    try:
                        raw_reviews, _ = reviews(
                            app_id,
                            lang="ar",
                            country="ps",
                            sort=Sort.NEWEST,
                            count=review_count
                        )
                        if raw_reviews:
                            temp_df = pd.DataFrame(raw_reviews)
                            temp_df["app_name"] = app_name
                            temp_df["app_role"] = app_role
                            all_dfs.append(temp_df)
                    except Exception as e:
                        st.warning(f"تعذر سحب بيانات {app_name}: {e}")

                progress_bar.progress((idx + 1) / len(selected_apps))

            if all_dfs:
                merged_df = pd.concat(all_dfs, ignore_index=True)

                # 1. تنظيف النصوص والقيم المفقودة
                merged_df["content"] = merged_df["content"].fillna("").astype(str)
                merged_df["clean_text"] = merged_df["content"].str.strip().str.lower()
                merged_df["thumbsUpCount"] = pd.to_numeric(merged_df["thumbsUpCount"], errors="coerce").fillna(0).astype(int)

                # 2. هندسة الميزات الرقمية
                merged_df["comment_length"] = merged_df["clean_text"].str.len()
                merged_df["exclamation_count"] = merged_df["content"].str.count("!")

                critical_words = ["crash", "error", "bug", "freeze", "slow", "issue", "fail", "problem", "bad", "worst", "توقف", "مشكلة", "فشل", "عطل", "يعلق"]
                pattern = "|".join(critical_words)
                merged_df["has_critical_word"] = merged_df["clean_text"].str.contains(pattern, regex=True).astype(int)

                merged_df["at"] = pd.to_datetime(merged_df["at"], errors="coerce")
                merged_df["review_hour"] = merged_df["at"].dt.hour.fillna(12).astype(int)

                # 3. تحديد المتغير المستهدف
                merged_df["is_critical"] = (merged_df["score"] <= 2).astype(int)

                st.session_state.reviews_df = merged_df
                st.success(f"🎉 تم سحب وتجهيز **{len(merged_df)}** مراجعة بنجاح!")
            else:
                st.error("لم يتم العثور على مراجعات لأي من التطبيقات المختارة.")

        # عرض معاينة للبيانات المجهزة
        if not st.session_state.reviews_df.empty:
            df_display = st.session_state.reviews_df
            st.subheader("معاينة البيانات بعد التنظيف وهندسة الميزات")
            cols_to_show = [
                "app_name", "app_role", "score", "is_critical",
                "comment_length", "exclamation_count", "has_critical_word",
                "thumbsUpCount", "review_hour", "content"
            ]
            st.dataframe(df_display[cols_to_show].head(15), use_container_width=True)





            # ==========================================================
            # المرحلة الثالثة: التدريب الديناميكي والمقارنة العلمية
            # ==========================================================
            st.markdown("---")
            st.header("3️⃣ التدريب الديناميكي والمقارنة العلمية (Model Benchmarking)")

            if st.button("🧠 تدريب النماذج والمقارنة العلمية", type="primary"):
                df_ml = st.session_state.reviews_df.copy()

                # التأكد من وجود فئتين على الأقل (شكاوى حرجة 1 ومراجعات عادية 0)
                if df_ml["is_critical"].nunique() < 2:
                    st.error("⚠️ جميع المراجعات المسحوبة تنتمي لفئة واحدة فقط. يرجى سحب عدد مراجعات أكبر أو اختيار تطبيقات متنوعة ليتمكن النموذج من التعلم.")
                else:
                    with st.spinner("جاري تجهيز الميزات وتدريب خوارزميتي التصنيف..."):
                        # 1. اختيار الميزات وتحويل اسم التطبيق إلى أرقام (One-Hot Encoding)
                        feature_cols = ["app_name", "comment_length", "exclamation_count", "has_critical_word", "thumbsUpCount", "review_hour"]
                        X_raw = df_ml[feature_cols]
                        X = pd.get_dummies(X_raw, columns=["app_name"], drop_first=True, dtype=int)
                        y = df_ml["is_critical"]

                        # 2. تقسيم البيانات (70% تدريب و 30% اختبار)
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.30, random_state=42, stratify=y
                        )

                        # 3. تعريف الخوارزميتين المطلوبتين في وثيقة المشروع
                        candidates = {
                            "LogisticRegression": LogisticRegression(max_iter=500, random_state=42),
                            "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=42)
                        }

                        results_list = []
                        best_recall = -1.0
                        winner_name = ""
                        winner_model = None
                        conf_matrices = {}

                        for name, clf in candidates.items():
                            clf.fit(X_train, y_train)
                            preds = clf.predict(X_test)

                            acc = accuracy_score(y_test, preds)
                            prec = precision_score(y_test, preds, zero_division=0)
                            rec = recall_score(y_test, preds, zero_division=0)
                            cm = confusion_matrix(y_test, preds)

                            results_list.append({
                                "الخوارزمية (Model)": name,
                                "الدقة الكلية (Accuracy)": f"{acc:.2%}",
                                "الدقة الموجبة (Precision)": f"{prec:.2%}",
                                "الاستدعاء (Recall) ⭐": f"{rec:.2%}",
                                "raw_recall": rec
                            })
                            conf_matrices[name] = cm

                            # اختيار النموذج الفائز بناءً على أعلى Recall
                            if rec > best_recall:
                                best_recall = rec
                                winner_name = name
                                winner_model = clf

                        # استخراج أهمية الميزات (Feature Importance) للتفسير
                        if hasattr(winner_model, "feature_importances_"):
                            imp = pd.Series(winner_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
                        else:
                            imp = pd.Series(abs(winner_model.coef_[0]), index=X_train.columns).sort_values(ascending=False)

                        # حفظ النتائج والنموذج الفائز في الذاكرة
                        st.session_state.best_model = winner_model
                        st.session_state.best_model_name = winner_name
                        st.session_state.model_columns = X_train.columns.tolist()
                        st.session_state.feature_importance = imp
                        st.session_state.benchmark_results = {
                            "table": pd.DataFrame(results_list).drop(columns=["raw_recall"]),
                            "matrices": conf_matrices,
                            "best_recall": best_recall
                        }

            # عرض نتائج المقارنة ومصفوفة الارتباك إذا تم التدريب
            if st.session_state.benchmark_results is not None:
                res = st.session_state.benchmark_results
                st.success(f"🏆 النموذج الفائز والمعتمد للتنبؤ تلقائياً: **{st.session_state.best_model_name}** (أعلى استدعاء Recall = **{res['best_recall']:.2%}**)")

                col_tbl, col_cm = st.columns([3, 2])
                with col_tbl:
                    st.subheader("📊 جدول المقارنة العلمية بين الخوارزميتين")
                    st.dataframe(res["table"], use_container_width=True, hide_index=True)

                with col_cm:
                    st.subheader("🧩 مصفوفة الارتباك (Confusion Matrix)")
                    cm_winner = res["matrices"][st.session_state.best_model_name]
                    cm_df = pd.DataFrame(
                        cm_winner,
                        index=["فعلي: عادية (0)", "فعلي: حرجة (1)"],
                        columns=["توقع: عادية (0)", "توقع: حرجة (1)"]
                    )
                    st.dataframe(cm_df, use_container_width=True)
                
                
                # ==========================================================
                # المرحلة الرابعة: لوحة المقارنة التنافسية والفرز اللحظي
                # ==========================================================
                st.markdown("---")
                st.header("4️⃣ لوحة المقارنة التنافسية والفرز اللحظي (Dashboard & Live Triage)")

                df_dash = st.session_state.reviews_df.copy()

                # 1. حساب مؤشرات الأداء لتطبيقنا الأساسي مقابل المنافسين
                our_df = df_dash[df_dash["app_role"] == "تطبيقنا الأساسي"]
                comp_df = df_dash[df_dash["app_role"] == "منافس"]

                our_avg_score = our_df["score"].mean() if not our_df.empty else 0.0
                comp_avg_score = comp_df["score"].mean() if not comp_df.empty else 0.0

                our_crit_rate = (our_df["is_critical"].mean() * 100) if not our_df.empty else 0.0
                comp_crit_rate = (comp_df["is_critical"].mean() * 100) if not comp_df.empty else 0.0

                # عرض بطاقات الأداء (st.metric)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    label="⭐ متوسط تقييم تطبيقنا",
                    value=f"{our_avg_score:.2f} / 5",
                    delta=f"{our_avg_score - comp_avg_score:+.2f} مقارنة بالمنافسين"
                )
                m2.metric(
                    label="🚨 نسبة الشكاوى الحرجة (تطبيقنا)",
                    value=f"{our_crit_rate:.1f}%",
                    delta=f"{our_crit_rate - comp_crit_rate:+.1f}% مقارنة بالمنافسين",
                    delta_color="inverse"
                )
                m3.metric(
                    label="🏢 متوسط تقييم المنافسين",
                    value=f"{comp_avg_score:.2f} / 5"
                )
                m4.metric(
                    label="📉 نسبة الشكاوى الحرجة (المنافسين)",
                    value=f"{comp_crit_rate:.1f}%"
                )

                # 2. الرسوم البيانية التفاعلية للمقارنة (Plotly)
                app_summary = df_dash.groupby(["app_name", "app_role"]).agg(
                    avg_score=("score", "mean"),
                    critical_rate=("is_critical", lambda x: x.mean() * 100),
                    total_reviews=("score", "count")
                ).reset_index()

                ch1, ch2, ch3 = st.columns(3)

                with ch1:
                    st.subheader("⭐ متوسط التقييم لكل تطبيق")
                    fig_score = px.bar(
                        app_summary,
                        x="app_name",
                        y="avg_score",
                        color="app_role",
                        text_auto=".2f",
                        color_discrete_map={"تطبيقنا الأساسي": "#2563eb", "منافس": "#94a3b8"},
                        labels={"app_name": "التطبيق", "avg_score": "متوسط التقييم", "app_role": "الفئة"}
                    )
                    fig_score.update_layout(yaxis_range=[0, 5.5])
                    st.plotly_chart(fig_score, use_container_width=True)

                with ch2:
                    st.subheader("🚨 نسبة الشكاوى الحرجة (%)")
                    fig_crit = px.bar(
                        app_summary,
                        x="app_name",
                        y="critical_rate",
                        color="app_role",
                        text_auto=".1f",
                        color_discrete_map={"تطبيقنا الأساسي": "#dc2626", "منافس": "#f59e0b"},
                        labels={"app_name": "التطبيق", "critical_rate": "نسبة الشكاوى (%)", "app_role": "الفئة"}
                    )
                    st.plotly_chart(fig_crit, use_container_width=True)

                with ch3:
                    st.subheader("🔍 أهم العوامل المؤثرة في التنبؤ")
                    if st.session_state.feature_importance is not None:
                        imp_df = st.session_state.feature_importance.head(5).reset_index()
                        imp_df.columns = ["الميزة", "الأهمية"]
                        imp_df = imp_df.sort_values(by="الأهمية", ascending=True)
                        fig_imp = px.bar(
                            imp_df,
                            x="الأهمية",
                            y="الميزة",
                            orientation="h",
                            color="الأهمية",
                            color_continuous_scale="Viridis"
                        )
                        st.plotly_chart(fig_imp, use_container_width=True)

                # 3. استمارة الفرز اللحظي لأي تعليق جديد (Live Triage Form)
                st.markdown("---")
                st.subheader("⚡ اختبار الفرز اللحظي لتعليق جديد (Live Triage)")

                with st.form("live_triage_form"):
                    f_col1, f_col2 = st.columns([2, 1])
                    with f_col1:
                        new_comment = st.text_area(
                            "اكتب نص التعليق الجديد لاختبار خطورته:",
                            placeholder="مثال: The app keeps crashing every time I try to pay! Fix this error immediately!!!"
                        )
                    with f_col2:
                        target_app_name = st.selectbox("اختر التطبيق:", options=df_dash["app_name"].unique().tolist())
                        new_likes = st.number_input("عدد الإعجابات المتوقعة:", min_value=0, max_value=500, value=5)
                        new_hour = st.slider("ساعة نشر التعليق (0 - 23):", min_value=0, max_value=23, value=14)

                    triage_submitted = st.form_submit_button("🔮 احسب احتمالية الخطورة فوراً", type="primary")

                if triage_submitted:
                    if not new_comment.strip():
                        st.warning("يرجى كتابة نص تعليق أولاً.")
                    else:
                        # تطبيق نفس هندسة الميزات على التعليق الجديد
                        clean_new = new_comment.strip().lower()
                        critical_words = ["crash", "error", "bug", "freeze", "slow", "issue", "fail", "problem", "bad", "worst", "توقف", "مشكلة", "فشل", "عطل", "يعلق"]
                        has_crit = 1 if any(w in clean_new for w in critical_words) else 0

                        input_row = pd.DataFrame([{
                            "app_name": target_app_name,
                            "comment_length": len(clean_new),
                            "exclamation_count": new_comment.count("!"),
                            "has_critical_word": has_crit,
                            "thumbsUpCount": new_likes,
                            "review_hour": new_hour
                        }])

                        # مطابقة الأعمدة مع أعمدة التدريب تماماً
                        input_encoded = pd.get_dummies(input_row, columns=["app_name"], dtype=int).reindex(
                            columns=st.session_state.model_columns, fill_value=0
                        )

                        model = st.session_state.best_model
                        pred_class = model.predict(input_encoded)[0]
                        pred_prob = model.predict_proba(input_encoded)[0][1]

                        if pred_class == 1 or pred_prob >= 0.50:
                            st.error(f"🚨 **تنبيه: شكوى تقنية حرجة!** | احتمالية الخطورة: **{pred_prob:.1%}** (النموذج: {st.session_state.best_model_name})")
                        else:
                            st.success(f"✅ **مراجعة عادية / آمنة** | احتمالية الخطورة: **{pred_prob:.1%}** (النموذج: {st.session_state.best_model_name})")
                
                
                
                # ==========================================================
                # المرحلة الخامسة: التقرير السحابي التنفيذي الذكي والتصدير
                # ==========================================================
                st.markdown("---")
                st.header("5️⃣ التقرير السحابي التنفيذي الذكي والتصدير (Cloud AI Report)")

                if st.button("🤖 توليد التقرير التنفيذي المقارن (Gemini 2.5 Flash)", type="primary"):
                    with st.spinner("جاري تحليل الشكاوى وصياغة التوصيات التنفيذية..."):
                        # تجهيز ملخص البيانات وعينات من الشكاوى الحرجة لإرسالها للنموذج
                        our_crit_samples = our_df[our_df["is_critical"] == 1]["content"].head(8).tolist()
                        comp_crit_samples = comp_df[comp_df["is_critical"] == 1]["content"].head(12).tolist()

                        # قراءة المفتاح السري من Streamlit Secrets أو متغيرات البيئة
                        api_key = None
                        try:
                            api_key = st.secrets.get("GEMINI_API_KEY")
                        except Exception:
                            pass
                        if not api_key:
                            api_key = os.environ.get("GEMINI_API_KEY")

                        report_text = ""
                        if api_key:
                            try:
                                from google import genai
                                client = genai.Client(api_key=api_key)
                                prompt = f"""
                                أنت مستشار أول لتحليل منتجات الموبايل والذكاء التنافسي.
                                إليك بيانات المقارنة الحية من متجر Google Play:
                                - تطبيقنا الأساسي: متوسط التقييم {our_avg_score:.2f}/5، نسبة الشكاوى الحرجة {our_crit_rate:.1f}%.
                                - التطبيقات المنافسة: متوسط التقييم {comp_avg_score:.2f}/5، نسبة الشكاوى الحرجة {comp_crit_rate:.1f}%.
                                - عينات من الشكاوى الحرجة لتطبيقنا: {our_crit_samples}
                                - عينات من الشكاوى الحرجة للمنافسين: {comp_crit_samples}

                                اكتب تقريراً تنفيذياً احترافياً باللغة العربية يتضمن 3 أقسام واضحة:
                                1. أبرز نقاط الضعف التقنية لدى المنافسين (وكيف نستغلها كفرصة تنافسية).
                                2. التشخيص الفني لأبرز الشكاوى الحرجة في تطبيقنا.
                                3. خطة أولويات التطوير العاجلة (3 توصيات عملية قابلة للتنفيذ فوراً).
                                """
                                response = client.models.generate_content(
                                    model="gemini-2.5-flash",
                                    contents=prompt
                                )
                                report_text = response.text
                            except Exception as e:
                                st.warning(f"تعذر الاتصال بخدمة Gemini السحابية ({e}). تم تفعيل التحليل المحلي البديل.")

                        # محرك التوصيات البديل (في حال عدم توفر مفتاح API أو انقطاع الخدمة)
                        if not report_text:
                            top_driver = st.session_state.feature_importance.index[0] if st.session_state.feature_importance is not None else "has_critical_word"
                            report_text = f"""### 📋 التقرير التنفيذي المقارن ونظام الإنذار المبكر

**1. ملخص الموقف التنافسي:**
- سجل تطبيقنا الأساسي متوسط تقييم **{our_avg_score:.2f}/5** ونسبة شكاوى حرجة بلغت **{our_crit_rate:.1f}%**.
- سجلت التطبيقات المنافسة متوسط تقييم **{comp_avg_score:.2f}/5** ونسبة شكاوى حرجة بلغت **{comp_crit_rate:.1f}%**.

**2. نقاط الضعف التقنية لدى المنافسين (فرصنا التنافسية):**
- يعاني المنافسون من شكاوى متكررة تتعلق بالأعطال المفاجئة وبطء الاستجابة في أوقات الذروة؛ تحسين استقرار تطبيقنا وسرعته يمنحنا ميزة تنافسية فورية لاستقطاب عملائهم.

**3. أولويات التطوير العاجلة لتطبيقنا:**
- **الأولوية القصوى:** معالجة المؤشر الأكثر تأثيراً في التقييمات السلبية حسب نموذج الذكاء الاصطناعي وهو (`{top_driver}`).
- **إدارة الأزمات:** تفعيل تنبيه فوري لفريق الدعم الفني عند ظهور أي مراجعة تحتوي على كلمات أعطال حرجة (`crash`, `error`, `توقف`) أو تحصل على تفاعل مرتفع.
- **مراقبة الجودة:** مراجعة التحديثات البرمجية قبل إطلاقها لتقليل نسبة الشكاوى الحرجة إلى ما دون 10%.
"""
                        st.session_state.executive_report = report_text

                # عرض التقرير التنفيذي وأزرار التحميل (TXT و CSV)
                if st.session_state.executive_report:
                    st.info(st.session_state.executive_report)

                    dl_col1, dl_col2 = st.columns(2)
                    with dl_col1:
                        st.download_button(
                            label="📄 تحميل التقرير التنفيذي (TXT)",
                            data=st.session_state.executive_report.encode("utf-8"),
                            file_name="executive_competitor_report.txt",
                            mime="text/plain",
                            use_container_width=True
                        )
                    with dl_col2:
                        csv_export = df_dash.to_csv(index=False).encode("utf-8-sig")
                        st.download_button(
                            label="📊 تحميل البيانات المنظفة (CSV)",
                            data=csv_export,
                            file_name="cleaned_reviews_dataset.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
