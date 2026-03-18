import os
# Desligar a telemetria do ChromaDB imediatamente
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate



# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()

class RAGEngine:
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("Erro: Variável OPENAI_API_KEY não encontrada no .env")
        
        self.persist_dir = "./chroma_db"
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.1)
        self.vector_store = None

    def processar_documento(self, file_path):
        """Pipeline de ingestão: Load -> Split -> Embed -> Store"""
        if not os.path.exists(file_path):
            print(f"Erro: Arquivo {file_path} não encontrado.")
            return

        print(f"⚙️ Processando: {os.path.basename(file_path)}...")
        
        loader = PyPDFLoader(file_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_dir
        )
        print(f"✅ Sucesso: {len(chunks)} fragmentos armazenados no ChromaDB.")

    def consultar(self, pergunta):
        """Executa a busca semântica e gera a resposta"""
        if not self.vector_store:
            self.vector_store = Chroma(
                persist_directory=self.persist_dir, 
                embedding_function=self.embeddings
            )

        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        
        system_prompt = (
            "Você é um especialista corporativo. Use o contexto abaixo para responder.\n\n"
            "{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        chain = create_retrieval_chain(retriever, create_stuff_documents_chain(self.llm, prompt))
        
        print(f"\nPergunta: {pergunta}")
        response = chain.invoke({"input": pergunta})
        return response["answer"]

# Execução Principal
if __name__ == "__main__":
    app = RAGEngine()
    
    
    # Leitura do PDF
    app.processar_documento("data/manual_teste.pdf")
    
    # 3. Teste de consulta
    resultado = app.consultar("Qual o procedimento para otimização de armazéns?")
    print(f"\n🤖 Resposta RAG:\n{resultado}")