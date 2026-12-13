from csv import reader
from os import path
from pathlib import Path
from typing import List,Dict,Any
from langchain_core.documents import Document
from pypdf import PdfReader



def read_pdf_text(pdf_path: str|Path) -> List[Document]:
    """loading pdfs (notes) if exists and return a list of Document objects"""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"File {pdf_path} does not exist.")
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    text_parts = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(text_parts)


def read_multiple_pdfs(pdf_paths: List[str|Path]) -> List[Document]:
    """read text from multiple pdfs and return a list of Documents"""
    docs: List[Document] = []
    for path in pdf_paths:
        path_obj = Path(path)
        text = read_pdf_text(path_obj)
        docs.append(Document(page_content=text, metedata={"source": str(path_obj)}))
    return docs

"""DOC_PATHS = [
"files/cs210_os_processes_summary.pdf",
"files/cs320_database_indexing_notes.pdf",
"files/cs401_ml_paradigms_notes.pdf",
"files/cs485_ir_and_rag_notes.pdf"
]



print(read_multiple_pdfs(DOC_PATHS))"""