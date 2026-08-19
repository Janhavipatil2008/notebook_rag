import os
import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Notebook RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Notebook RAG Assistant")
st.write("Upload a .txt notebook file and ask questions about its content.")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is not configured.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

def create_chunks(text):
    chunks = []
    for i in range(0, len(text), 500):
        chunk = text[i:i + 500]
        if chunk.strip():
            chunks.append(chunk)
    return chunks

uploaded_file = st.file_uploader(
    "Upload your notebook",
    type=["txt"]
)

if uploaded_file is not None:

    notebook_text = uploaded_file.read().decode("utf-8")

    st.success("Notebook loaded successfully!")

    st.subheader("Notebook Preview")

    st.text_area(
        "First 1000 characters",
        notebook_text[:1000],
        height=250
    )

    chunks = create_chunks(notebook_text)

    st.subheader("Chunk Information")

    st.write(f"Total number of chunks: {len(chunks)}")

    if len(chunks) > 0:
        st.write("First generated chunk:")
        st.code(chunks[0])

    embeddings = embedding_model.encode(
        chunks,
        convert_to_numpy=True
    )

    st.subheader("Embedding Information")

    st.write(f"Embedding shape: {embeddings.shape}")

    embedding_dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(embedding_dimension)

    embeddings = embeddings.astype("float32")

    index.add(embeddings)

    st.write(f"FAISS index contains {index.ntotal} vectors.")

    st.subheader("Ask a Question")

    question = st.text_input(
        "Enter your question about the notebook:"
    )

    if question:

        question_embedding = embedding_model.encode(
            [question],
            convert_to_numpy=True
        )

        question_embedding = question_embedding.astype("float32")

        distances, indices = index.search(
            question_embedding,
            min(3, len(chunks))
        )

        st.subheader("Retrieved Notebook Content")

        retrieved_chunks = []

        for i, idx in enumerate(indices[0]):

            if idx < len(chunks):

                chunk = chunks[idx]

                retrieved_chunks.append(chunk)

                st.write(f"Chunk {i + 1}")

                st.code(chunk)

        context = "\n\n".join(retrieved_chunks)

        prompt = f"""
You are a helpful Notebook RAG Assistant.

Answer the user's question using ONLY the notebook context provided below.

If the answer cannot be found in the context, say:
"I could not find the answer in the uploaded notebook."

Do not use outside knowledge.

NOTEBOOK CONTEXT:

{context}

USER QUESTION:

{question}

Answer:
"""

        try:

            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0
            )

            answer = response.choices[0].message.content

            st.subheader("AI-Generated Answer")

            st.write(answer)

        except Exception as e:

            st.error(f"Error: {e}")

else:

    st.info("Please upload a .txt notebook file to start.")