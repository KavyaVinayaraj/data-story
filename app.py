import streamlit as st
import pandas as pd
import anthropic

st.title("Data Story Generator")

uploaded_file = st.file_uploader("Upload a CSV file", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Here is a preview of your data:")
    st.dataframe(df)

    st.write("Quick summary of your data:")
    st.write(f"This file has {df.shape[0]} rows and {df.shape[1]} columns.")

    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:
        st.write("Number columns found:", ", ".join(numeric_df.columns))
        st.write(numeric_df.describe())
    else:
        st.write("No number columns were found in this file.")

    st.write("---")

    if st.button("Write the data story"):
        with st.spinner("Claude is writing your story..."):
            summary_text = f"The dataset has {df.shape[0]} rows and {df.shape[1]} columns.\n\n"
            summary_text += "Columns: " + ", ".join(df.columns) + "\n\n"
            if not numeric_df.empty:
                summary_text += "Summary statistics for the number columns:\n"
                summary_text += numeric_df.describe().to_string()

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