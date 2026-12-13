from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()
DOCS_PATHS = [
    "files/cs210_os_processes_summary.pdf",
    "files/cs320_database_indexing_notes.pdf",
    "files/cs401_ml_paradigms_notes.pdf",
    "files/cs485_ir_and_rag_notes.pdf"
]

def load_docs(pdf_paths: list[str | Path]) -> list[Document]:
    """Load multiple PDFs and extract their text page by page."""

    docs: list[Document] = []

    for pdf_path in pdf_paths:
        path = Path(pdf_path)

        if not path.exists():
            raise FileNotFoundError(f"File {path} does not exist.")

        reader = PdfReader(str(path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if not text.strip():
                continue

            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(path),
                        "page": page_number
                    }
                )
            )

    return docs


docs = load_docs(DOCS_PATHS)
print(f"Loaded {len(docs)} documentation pages.")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)
print(f"Split documentation into {len(all_splits)} chunks.")

from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

from langchain_core.vectorstores import InMemoryVectorStore

vector_store = InMemoryVectorStore(embeddings)

vector_store.add_documents(all_splits)

results = vector_store.similarity_search(
    "How does database indexing work?",
    k=2
)

for doc in results:
    print(doc.page_content)
    print(doc.metadata)