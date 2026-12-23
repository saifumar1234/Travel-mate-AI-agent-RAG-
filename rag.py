from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def load_pdfs(file_paths):
    documents = []

    for file_path in file_paths:
        loader = PyPDFLoader(file_path)
        pdf_documents = loader.load()
        documents.extend(pdf_documents)

    return documents


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


def create_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings


def create_vector_store(chunks):
    embeddings = create_embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    return vectorstore


def create_retriever(vectorstore):
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    return retriever


def process_pdfs(file_paths):
    documents = load_pdfs(file_paths)
    chunks = split_documents(documents)
    vectorstore = create_vector_store(chunks)
    retriever = create_retriever(vectorstore)

    return retriever