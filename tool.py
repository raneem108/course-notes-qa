import uuid
from deepagents.backends import StateBackend
from indexing import vector_store
from langchain.tools import tool


backend = StateBackend()
@tool(parse_docstring=True)

def search_files(query: str) -> str:
    """this is a tool to search langchain documentation and  save maching chunks to the agent filesystem
     
    arg:
       query : Natural Language  search query

    returns:
         File paths where retrieved chunks were saved under /retrieved/.
    """

    retrieved_docs = vector_store.similarity_search(query, k=3)
    batch_id = uuid.uuid().hex[:6]
    uploads : list[tuple[str,bytes]] = []
    saved_paths : list[str] = []

    for index, doc, in enumerate(retrieved_docs, start=1):
        path = f"/retrieved/(batch_id)/chunk_{index}.md"
        content=(
            f"# source: {doc.metadata.get('source','unknown')}\n\n"
            f"{doc.page_content}"
        )
        uploads.append((path, content.encode("utf-8")))
        saved_paths.append(path)
    backend.upload_files(uploads)
    return(
        f"saved {len(saved_paths)} documentation chunks:\n"
        + "\n".join(saved_paths)

    )