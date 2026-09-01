import streamlit as st
import pandas as pd
import anthropic

st.title("Data Story Generator")


def looks_like_year(series):
    # True if every value is a whole number between 1900 and 2100.
    values = series.dropna()
    if len(values) == 0:
        return False
    is_whole = (values == values.round()).all()
    in_range = values.between(1900, 2100).all()
    return bool(is_whole and in_range)


uploaded_file = st.file_uploader("Upload a CSV file", type="csv")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Here is a preview of your data:")
    st.dataframe(df)
    st.write("Quick summary of your data:")
    st.write(f"This file has {df.shape[0]} rows and {df.shape[1]} columns.")

    # Find the numeric columns, then set aside any that look like years.
    numeric_df = df.select_dtypes(include="number")
    year_columns = [c for c in numeric_df.columns if looks_like_year(numeric_df[c])]
    stats_df = numeric_df.drop(columns=year_columns)

    if year_columns:
        st.write(
            "These columns look like years, so they were left out of the statistics:",
            ", ".join(year_columns),
        )

    if not stats_df.empty:
        st.write("Number columns found:", ", ".join(stats_df.columns))
        st.write(stats_df.describe())
    else:
        st.write("No number columns were found to summarise.")

    st.write("---")
    if st.button("Write the data story"):
        with st.spinner("Claude is writing your story..."):
            summary_text = f"The dataset has {df.shape[0]} rows and {df.shape[1]} columns.\n\n"
            summary_text += "Columns: " + ", ".join(df.columns) + "\n\n"
            if year_columns:
                summary_text += (
                    "Columns that represent years (treat these as time, not as "
                    "quantities to average): " + ", ".join(year_columns) + "\n\n"
                )
            if not stats_df.empty:
                summary_text += "Summary statistics for the number columns:\n"
                summary_text += stats_df.describe().to_string()
            try:
                client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])
                message = client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=700,
                    system=(
                        "You are a data analyst who writes clear, plain-English data "
                        "stories for a non-technical reader. You are given a precomputed "
                        "summary of a dataset. Every number in it is already calculated "
                        "and correct, so use only those numbers and never invent figures "
                        "or columns. Explain what the numbers mean in plain language. "
                        "Treat patterns as patterns, not proven causes. Respond directly "
                        "with the story and no preamble. Give it a short headline, a "
                        "paragraph on what the data shows, a note on any unusually high "
                        "or low values, and one or two practical recommendations. Keep "
                        "it under 350 words."
                    ),
                    messages=[
                        {
                            "role": "user",
                            "content": f"Here is the data summary:\n\n{summary_text}",
                        }
                    ],
                )
                story = message.content[0].text
                st.write("## Your data story")
                st.write(story)
            except Exception as error:
                st.error(
                    "Could not generate the story. This usually means the account "
                    "has no credit yet, or the key in secrets.toml is missing. "
                    "Technical detail: " + str(error)
                )
