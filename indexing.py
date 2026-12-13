from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from loadingdocs import read_multiple_pdfs

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-2-preview")
"""vector = embeddings.embed_query("hello, world!")
"""
vector_store = InMemoryVectorStore(embeddings)

DOC_PATHS = [
"files/cs210_os_processes_summary.pdf",
"files/cs320_database_indexing_notes.pdf",
"files/cs401_ml_paradigms_notes.pdf",
"files/cs485_ir_and_rag_notes.pdf"
]
docs = read_multiple_pdfs(DOC_PATHS)
text_splitter = RecursiveCharacterTextSplitter(chunk_size = 760, chunk_overlap = 200)

all_splits = text_splitter.split_documents(docs)

print(f"split pdfs into {len(all_splits)} chunks")

vector_store.add_documents(all_splits)

print (f"indexed {len(all_splits)} chunks")

