# %%
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

# %%
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY", "YOUR_API_KEY_HERE")

# %%
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

qa_chain = None  # <-- global chain object

def setup_qa_system(file_path: str):
    global qa_chain

    # Load PDF
    loader = PyPDFLoader(file_path=file_path)
    docs = loader.load_and_split()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)

    # Create embeddings (Gemini embeddings)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # Build Chroma vectorstore
    vector_store = Chroma.from_documents(
        chunks, embeddings, persist_directory="./chroma_db"
    )

    retriever = vector_store.as_retriever()

    # ✅ Use Gemini as LLM
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

    # Conversational RAG chain
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm, retriever=retriever, memory=memory
    )

    return qa_chain

# ✅ New function: retrieve treatments for a disease
def retrieve_treatments(disease_name: str) -> str:
    global qa_chain
    if qa_chain is None:
        # initialize with your treatments PDF
        qa_chain = setup_qa_system("disease_treatments.pdf")

    query = f"What are the possible treatments for {disease_name}?"
    try:
        answer = qa_chain.run(query)
    except Exception as e:
        answer = f"Error fetching treatments: {e}"

    return answer

# %%
if __name__ == "__main__":
    qa_chain = setup_qa_system(file_path="disease_treatments.pdf")

    print("💬 Ask questions about the PDF (type 'exit' to quit)\n")

    while True:
        question = input("Ask a question: ")
        if question.lower() == "exit":
            break

        answer = qa_chain.run(question)
        print("\nAnswer:", answer, "\n")
