import sys

sys.path.append("helper")

from langchain_community.document_loaders import PyPDFLoader

from graph_rag import GraphRAG, setup_environment

setup_environment()


if __name__ == "__main__":
    loader = PyPDFLoader("data/Understanding_Climate_Change.pdf")
    documents = loader.load()

    graph_rag = GraphRAG()
    graph_rag.process_documents(documents)

    query = "What is the main cause of climate change?"
    answer = graph_rag.query(query)
    print(answer)
