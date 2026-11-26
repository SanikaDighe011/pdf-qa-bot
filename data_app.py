import os
import re
import time
from dotenv import load_dotenv
load_dotenv(override=True)

import pandas as pd
import plotly.express as px
import streamlit as st
from google import genai

st.set_page_config(page_title="Data Explorer", page_icon="📊", layout="wide")
st.title("📊 Data Explorer")

# ---------- Gemini setup (optional: other tabs work without a key) ----------
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None


@st.cache_resource
def get_llm(key):
    return genai.Client(api_key=key)


@st.cache_resource
def get_models(key):
    preferred = "gemini-3.8-flash"
    try:
        names = [
            m.name.replace("models/", "")
            for m in get_llm(key).models.list()
            if "generateContent" in (m.supported_actions or [])
        ]
    except Exception:
        names = []
    others = [
        n for n in names
        if "flash" in n and "image" not in n and "tts" not in n and n != preferred
    ]
    return [preferred] + others


def call_gemini(prompt, rounds=3):
    llm = get_llm(api_key)
    last_error = ""
    for round_no in range(rounds):
        for name in get_models(api_key):
            try:
                return llm.models.generate_content(model=name, contents=prompt).text
            except Exception as e:
                last_error = str(e)
                if "503" in last_error or "429" in last_error or "404" in last_error:
                    continue
                return f"ERROR: {last_error}"
        time.sleep(10 * (round_no + 1))
    return f"ERROR: {last_error}"


# ---------- Helpers for "Ask your data" ----------
def describe_df(data):
    lines = []
    for c in data.columns:
        if (not pd.api.types.is_numeric_dtype(data[c])) and data[c].nunique() <= 10:
            vals = sorted(data[c].dropna().astype(str).unique().tolist())
            lines.append(f"- {c} (text), values: {vals}")
        else:
            lines.append(f"- {c} ({data[c].dtype})")
    return "\n".join(lines)


def clean_code(text):
    text = text.strip()
    text = re.sub(r"^```(?:python)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


BLOCKED = [
    r"\bimport\b", r"__", r"\bopen\s*\(", r"\bexec\s*\(", r"\beval\s*\(",
    r"\bos\.", r"\bsys\.", r"subprocess", r"\binput\s*\(", r"\bcompile\s*\(",
    r"\bglobals\b", r"\blocals\b", r"\bgetattr\b", r"\bsetattr\b",
    r"\bto_csv\b", r"\bto_pickle\b", r"\bto_excel\b", r"\bread_\w+",
]


def is_safe(code):
    return not any(re.search(p, code) for p in BLOCKED)


SAFE_BUILTINS = {
    "len": len, "round": round, "sum": sum, "min": min, "max": max,
    "sorted": sorted, "abs": abs, "str": str, "int": int, "float": float,
    "list": list, "dict": dict, "range": range, "enumerate": enumerate,
    "zip": zip, "set": set, "bool": bool, "tuple": tuple,
}


def run_code(code, data):
    namespace = {
        "__builtins__": SAFE_BUILTINS,
        "df": data.copy(),
        "pd": pd,
        "px": px,
    }
    exec(code, namespace)
    return namespace.get("result"), namespace.get("fig")


def build_prompt(question, data, previous_error=None, previous_code=None):
    prompt = f"""You are a data analyst. A pandas DataFrame named df is already loaded.

Columns:
{describe_df(data)}

First 3 rows:
{data.head(3).to_string()}

Write Python code that answers the question.
Rules:
- Use only pandas (pd) and plotly.express (px). Do NOT import anything.
- Do not read or write any files.
- Put the final answer in a variable named result (a number, string, Series or DataFrame).
- If a chart would help, also create a plotly figure in a variable named fig.
- Text columns contain the exact values listed above (for example "Yes"/"No").
- Return ONLY code. No explanations. No markdown fences.

Question: {question}"""
    if previous_error:
        prompt += f"""

Your previous code failed.
Previous code:
{previous_code}
Error: {previous_error}
Write corrected code."""
    return prompt


# ---------- 1. Upload ----------
file = st.file_uploader("Upload a CSV file", type="csv")
if file is None:
    st.info("Upload a CSV file to begin.")
    st.stop()


@st.cache_data
def load_data(f):
    try:
        data = pd.read_csv(f)
    except UnicodeDecodeError:
        f.seek(0)
        data = pd.read_csv(f, encoding="latin-1")

    # Telco fix: TotalCharges is text with blank spaces -> make it numeric
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    return data


df = load_data(file)

numeric_cols = df.select_dtypes(include="number").columns.tolist()
other_cols = df.select_dtypes(exclude="number").columns.tolist()

# ---------- 2. Quick facts ----------
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", df.shape[1])
c3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")

# ---------- 3. Tabs ----------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Preview", "Summary", "Charts", "Churn insights", "Ask your data"]
)

with tab1:
    st.dataframe(df.head(50), use_container_width=True)

with tab2:
    st.subheader("Numbers (mean, min, max...)")
    if numeric_cols:
        st.dataframe(df[numeric_cols].describe().T, use_container_width=True)
    st.subheader("Missing values per column")
    missing = df.isna().sum()
    if (missing > 0).any():
        st.dataframe(missing[missing > 0].rename("missing"), use_container_width=True)
    else:
        st.write("No missing values.")

with tab3:
    chart_type = st.selectbox(
        "Chart type", ["Histogram", "Bar (count of categories)", "Scatter"]
    )

    if chart_type == "Histogram":
        if not numeric_cols:
            st.warning("No numeric columns found.")
        else:
            col = st.selectbox("Numeric column", numeric_cols)
            st.plotly_chart(px.histogram(df, x=col), use_container_width=True)

    elif chart_type == "Bar (count of categories)":
        col = st.selectbox("Column", df.columns)
        counts = df[col].value_counts().head(15).reset_index()
        counts.columns = ["value", "count"]
        st.plotly_chart(
            px.bar(counts, x="value", y="count", title=f"Top values in {col}"),
            use_container_width=True,
        )

    else:
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numeric columns.")
        else:
            x = st.selectbox("X axis", numeric_cols, index=0)
            y = st.selectbox("Y axis", numeric_cols, index=1)
            color = st.selectbox("Color by (optional)", [None] + other_cols)
            data = df.sample(5000) if len(df) > 5000 else df
            st.plotly_chart(
                px.scatter(data, x=x, y=y, color=color), use_container_width=True
            )

with tab4:
    if "Churn" not in df.columns:
        st.info("This tab needs a column named 'Churn' (Yes/No).")
    else:
        churned = df["Churn"].astype(str).str.lower().isin(["yes", "1", "true"])
        overall = churned.mean() * 100
        st.metric("Overall churn rate", f"{overall:.1f}%")

        group_options = [c for c in other_cols if c not in ("customerID", "Churn")]
        group_options += [c for c in numeric_cols if df[c].nunique() <= 10]

        col = st.selectbox("See churn rate by...", group_options)
        rate = (churned.groupby(df[col]).mean() * 100).reset_index()
        rate.columns = [col, "churn_rate_%"]
        fig = px.bar(rate, x=col, y="churn_rate_%", title=f"Churn rate by {col}")
        fig.add_hline(y=overall, line_dash="dash", annotation_text="overall")
        st.plotly_chart(fig, use_container_width=True)

with tab5:
    st.subheader("Ask a question about your data")
    st.caption(
        "Examples: How many customers churned? | Average monthly charges by contract "
        "type | Show churn count by payment method as a bar chart"
    )

    if not api_key:
        st.warning("No GEMINI_API_KEY found. Add it to your .env file to use this tab.")
    else:
        question = st.text_input("Your question")
        if st.button("Get answer") and question.strip():
            code, error, result, fig = None, None, None, None

            with st.spinner("Thinking..."):
                for attempt in range(2):          # 1 try + 1 automatic fix
                    prompt = build_prompt(question, df, error, code)
                    raw = call_gemini(prompt)
                    if raw.startswith("ERROR:"):
                        error, code = raw, None
                        break
                    code = clean_code(raw)

                    if not is_safe(code):
                        error = "The generated code used something not allowed."
                        continue
                    try:
                        result, fig = run_code(code, df)
                        error = None
                        break
                    except Exception as e:
                        error = f"{type(e).__name__}: {e}"

            if error:
                st.error(f"Sorry, I couldn't answer that. {error}")
                st.info("Try rephrasing the question, or ask something simpler.")
            else:
                st.markdown("**Answer**")
                if isinstance(result, pd.Series):
                    st.dataframe(result.to_frame(), use_container_width=True)
                elif isinstance(result, pd.DataFrame):
                    st.dataframe(result, use_container_width=True)
                elif result is not None:
                    st.write(result)
                else:
                    st.write("(The code ran but gave no result.)")
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True)

            if code:
                with st.expander("Show the code the AI wrote"):
                    st.code(code, language="python")