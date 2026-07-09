import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
load_dotenv()


def build_vector_store():
    print("1. Loading PDFs from manuels_bersol/...")
    loader = PyPDFDirectoryLoader("./manuels_bersol")
    documents = loader.load()

    if not documents:
        print("Error: No PDFs found in the folder!")
        return

    print(f"Loaded {len(documents)} pages from the PDFs.")

    print("2. Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print("3. Creating Chroma database with Hugging Face embeddings...")
    # This downloads a small, free model to your machine to process the text
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print("Success! Database saved to ./chroma_db")


if __name__ == "__main__":
    build_vector_store()