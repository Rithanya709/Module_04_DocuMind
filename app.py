import faiss
import pdfplumber
import streamlit as st
from docx import Document
from docx.table import Table
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

st.set_page_config(page_title="DocuMind", page_icon="📄")
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #E0E7FF 0%, #FCE7F3 100%);
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: transparent;
}
</style>
""", unsafe_allow_html=True)
st.title("📄 DocuMind")
st.caption("Upload a document and get answers from its content.")
st.divider()


def read_page(page):
    x0, y0, x1, y1 = page.bbox
    parts = []
    top = y0

    for table in sorted(page.find_tables(), key=lambda t: t.bbox[1]):
        table_top, table_bottom = table.bbox[1], table.bbox[3]
        if table_top > top:
            parts.append(page.crop((x0, top, x1, table_top)).extract_text() or "")
        for row in table.extract():
            parts.append(" | ".join((c or "").replace("\n", " ") for c in row))
        top = max(top, table_bottom)

    if top < y1:
        parts.append(page.crop((x0, top, x1, y1)).extract_text() or "")
    return "\n".join(parts)


def read_docx(file):
    parts = []
    for block in Document(file).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                parts.append(" | ".join(cell.text.replace("\n", " ") for cell in row.cells))
        else:
            parts.append(block.text)
    return "\n".join(parts)


def load_document(file):
    """Return a list of (source label, text) pairs."""
    name = file.name.lower()
    if name.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            return [(f"Page {n}", read_page(p)) for n, p in enumerate(pdf.pages, start=1)]
    if name.endswith(".docx"):
        return [(file.name, read_docx(file))]
    return [(file.name, file.getvalue().decode("utf-8-sig", errors="replace"))]


def make_chunks(sections, size=800, overlap=150):
    chunks = []
    for source, text in sections:
        for start in range(0, len(text), size - overlap):
            piece = text[start:start + size].strip()
            if piece:
                chunks.append({"source": source, "text": piece})
    return chunks


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def build_index(texts):
    vectors = load_model().encode(texts, normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


file = st.file_uploader("Upload a document", type=["pdf", "txt", "docx"])

if file:
    chunks = make_chunks(load_document(file))

    if not chunks:
        st.error("No text found. The file may be empty or contain only images.")
        st.stop()

    st.write(f"Created {len(chunks)} chunks.")

    with st.spinner("Creating embeddings..."):
        index = build_index([c["text"] for c in chunks])

    question = st.text_input("Ask a question")

    if question:
        query = load_model().encode([question], normalize_embeddings=True)
        scores, ids = index.search(query, min(4, len(chunks)))
        results = [chunks[i] for i in ids[0]]

        context = "\n\n".join(f"[{r['source']}]\n{r['text']}" for r in results)

        prompt = f"""Answer the question using only the context below.

Rules:
- Do not add facts, examples or explanations from your own knowledge.
- If something is not stated in the context, leave it out.
- Do not write any page numbers, question numbers or a sources list.
- If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}"""

        with st.spinner("Writing the answer..."):
            response = Groq().chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )

        st.subheader("Answer")
        st.write(response.choices[0].message.content)
        used = dict.fromkeys(r["source"] for r in results)
        st.caption(f"Retrieved from: {', '.join(used)}")

        with st.expander("Sources"):
            for result, score in zip(results, scores[0]):
                st.write(f"**{result['source']}** (score {score:.2f})")
                st.text(result["text"])