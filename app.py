import streamlit as st
from pypdf import PdfReader
import ollama

def summary_agent(document_text):

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": f"""Summarize the following document in 5 bullet points.

{document_text}
"""
            }
        ]
    )

    return response["message"]["content"]

def insights_agent(document_text):
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": f"""
Analyze the following document and identify the most important insights.

Give exactly 5 insights.

For each insight:
- State the main idea clearly.
- Explain why it matters.
- Give a practical takeaway when possible.

Do NOT create a table of contents.
Do NOT rewrite the document.
Do NOT talk about this instruction.

Document:
{document_text}
"""
            }
        ]
    )

    return response["message"]["content"]

def qa_agent(document_text):
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": f"""
You are a document quality analyst.

Analyze the following document and create a concise QA report.

Include:
1. 5 important questions that can be answered from the document.
2. A short answer to each question.
3. Any important information that appears unclear, missing, or inconsistent.

Keep the answers based only on the document.
Do not invent information.

Document:
{document_text}
"""
            }
        ]
    )

    return response["message"]["content"]

# Page Configuration
st.set_page_config(
    page_title="Multi-Agent Document Intelligence",
    page_icon="📄",
    layout="wide"
)

# Title
st.title("📄 Multi-Agent Document Intelligence System")

st.write("Welcome! This system will analyze documents using multiple AI agents.")

# File Upload
uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    st.success(f"Uploaded: {uploaded_file.name}")

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        text += page.extract_text()

    st.subheader("Extracted Text")

    st.text_area(
        "Document Content",
        text,
        height=300
    )
    st.subheader("🤖 AI Summary")
    
    try:
        with st.spinner("Generating summary..."):
            summary = summary_agent(text)
        st.write(summary)
    except Exception as e:
        st.error(e)

    st.subheader("💡 Key Insights")

    try:
        with st.spinner("Generating insights..."):
           insights = insights_agent(text)

        st.write(insights)

    except Exception as e:
        st.error(e)

    st.subheader("🔍 Document QA")

    try:
        with st.spinner("Running document QA..."):
            qa_result = qa_agent(text)

        st.write(qa_result)

    except Exception as e:
        st.error(e)