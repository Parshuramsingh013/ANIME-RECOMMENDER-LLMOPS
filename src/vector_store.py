from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv(override=True)


class VectoreStoreBuilder:
    def __init__(self, csv_path: str, persist_dir: str = "chroma_db"):
        self.csv_path = csv_path
        self.persist_dir = persist_dir
        # HuggingFaceEmbeddings from langchain expects model_name argument
        self.embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def build_and_save_vectorestore(self):
        loader = CSVLoader(
            self.csv_path,
            encoding="utf-8",
        )

        data = loader.load()

        splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        texts = splitter.split_documents(data)

        # Chroma 0.4+ auto-persists when a persist_directory is provided.
        Chroma.from_documents(texts, embedding=self.embedding, persist_directory=self.persist_dir)

    def load_vector_store(self):
        return Chroma(persist_directory=self.persist_dir, embedding_function=self.embedding)
