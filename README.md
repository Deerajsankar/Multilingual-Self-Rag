# 🗣️ Self-RAG: Multilingual Document Analysis

This project demonstrates a Self-Critiquing Retrieval-Augmented Generation (RAG) system built with LangChain and Google's Gemini Pro.

The application allows you to upload documents in various languages (e.g., **Tamil**, **Hindi**) and ask questions about them in **English**. The system retrieves relevant information, generates a concise English answer, and then performs a "self-critique" to verify if the answer is factually grounded in the provided documents.



## ✨ Features

-   **Multilingual Ingestion**: Processes `.pdf` and `.txt` files in multiple languages.
-   **English Q&A**: Ask questions in English, regardless of the document's language.
-   **Semantic Search**: Uses `paraphrase-multilingual-mpnet-base-v2` for effective cross-lingual semantic search.
-   **Self-Critique Mechanism**: The AI model evaluates its own generated answer to ensure it's supported by the retrieved context, reducing hallucinations.
-   **User-Friendly Interface**: Built with Gradio for easy file uploads and interaction.

## ⚙️ How It Works

1.  **Build Knowledge Base**:
    -   You upload one or more documents (PDFs or TXT files).
    -   The documents are loaded and their text is split into meaningful semantic chunks using `SemanticChunker`.
    -   A multilingual embedding model converts these chunks into vectors.
    -   These vectors are stored in a `FAISS` vector store, creating a searchable knowledge base.

2.  **Ask a Question**:
    -   You ask a question in English.
    -   The system converts your query into a vector and performs a similarity search in the FAISS index to find the most relevant text chunks (the context).
    -   This context and your query are passed to the Gemini model, which is prompted to generate an answer **based only on the context**.
    -   The generated answer is then passed to a second "critique" prompt, where the model evaluates if the answer is fully supported by the original context.
    -   The final answer, the critique, and the source context are displayed in the UI.

## 🚀 Getting Started

Follow these instructions to set up and run the project locally.

### 1. Prerequisites

-   Python 3.8+
-   A Google API Key. You can get one from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 2. Clone the Repository

```bash
git clone [https://github.com/YOUR_USERNAME/self-rag-multilingual.git](https://github.com/YOUR_USERNAME/self-rag-multilingual.git)
cd self-rag-multilingual
```

### 3. Set Up a Virtual Environment

It's highly recommended to use a virtual environment.

```bash
# For Unix/macOS
python3 -m venv venv
source venv/bin/activate

# For Windows
python -m venv venv
venv\Scripts\activate
```

### 4. Install Dependencies

Install all the required packages from the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 5. Set Environment Variable

You need to set your Google API key as an environment variable. The application will not run without it.

```bash
# For Unix/macOS
export GOOGLE_API_KEY='YOUR_GOOGLE_API_KEY'

# For Windows (Command Prompt)
set GOOGLE_API_KEY=YOUR_GOOGLE_API_KEY

# For Windows (PowerShell)
$env:GOOGLE_API_KEY="YOUR_GOOGLE_API_KEY"
```

### 6. Run the Application

Launch the Gradio app by running the `app.py` script.

```bash
python app.py
```

This will start a local server and provide you with a URL (e.g., `http://127.0.0.1:7860`). Open this URL in your web browser to use the application. A public, shareable link will also be generated.

## 📝 How to Use the App

1.  **Upload Documents**: Drag and drop your `.pdf` or `.txt` files into the file upload box.
2.  **Build Knowledge Base**: Click the "Build Knowledge Base" button. Wait for the status to show "✅ Knowledge base is built."
3.  **Ask a Question**: Type your question in English into the question box.
4.  **Get Answer**: Click the "Get Answer" button.
5.  **Review Results**:
    -   The **Generated Answer** will appear first.
    -   The **Self-Critique** section shows whether the model believes the answer is grounded in the documents.
    -   You can expand the **Retrieved Context** accordion to see the exact text snippets the model used to generate the answer.
