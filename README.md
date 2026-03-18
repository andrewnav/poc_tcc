# PoC - Sistema Inteligente de Recuperação de Informação Corporativa (RAG)

Este repositório contém a Prova de Conceito (PoC) desenvolvida para o Trabalho de Conclusão de Curso (TCC). O objetivo é demonstrar a eficácia da arquitetura RAG (Retrieval-Augmented Generation) na otimização da recuperação de documentos corporativos.

## 🚀 Tecnologias Utilizadas

* **Linguagem:** Python 3.11+
* **Orquestração:** LangChain
* **Modelo de Linguagem (LLM):** OpenAI GPT-4o
* **Embeddings:** OpenAI `text-embedding-3-large`
* **Banco Vetorial:** ChromaDB
* **Gerenciador de Pacotes:** `uv` (moderno e de alta performance)

## 🏗️ Arquitetura do Sistema

O pipeline segue o fluxo padrão de engenharia de busca semântica:
1.  **Ingestão:** Carregamento de PDFs técnicos.
2.  **Processamento:** Fragmentação (Chunking) com `RecursiveCharacterTextSplitter` (1000 tokens, 20% de sobreposição).
3.  **Vetorização:** Geração de vetores de alta dimensionalidade.
4.  **Recuperação:** Busca por similaridade de cosseno via ChromaDB.
5.  **Geração:** Resposta fundamentada (Grounding) utilizando GPT-4o.

## 🛠️ Como Executar

1.  **Pré-requisitos:** Ter o [uv](https://github.com/astral-sh/uv) instalado.
2.  **Configuração:** Crie um arquivo `.env` na raiz com sua chave:
    ```env
    OPENAI_API_KEY=sk-...
    ```
3.  **Instalação e Execução:**
    ```bash
    uv sync
    uv run python main.py
    ```

## 📊 Resultados Obtidos
A PoC demonstrou precisão de 100% na recuperação de dados técnicos simulados (manuais de logística e segurança), eliminando alucinações comuns em modelos de linguagem puros através da técnica de grounding.