import gradio as gr
import os
import tempfile
import shutil
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser

# --- Pydantic Models for Structured Output ---

class GeneratedAnswer(BaseModel):
    """The generated answer based on the context."""
    answer: str = Field(description="The final answer to the user's query, synthesized from the context.")

class AnswerCritique(BaseModel):
    """A critique of the generated answer based on the context."""
    is_grounded: bool = Field(description="Is the generated answer fully supported by the provided context? This should be false if the answer includes information not present in the context.")
    critique: str = Field(description="A brief explanation for the groundedness decision.")

# --- Core Functions ---

def build_knowledge_base(files: list, progress=gr.Progress(track_tqdm=True)):
    """
    Slow, one-time function to process uploaded files into a searchable knowledge base.
    """
    if not files:
        raise gr.Error("Please upload at least one document.")

    progress(0.1, desc="Preparing documents...")
    with tempfile.TemporaryDirectory() as temp_dir:
        for file in files:
            shutil.copy(file.name, temp_dir)

        # Use DirectoryLoader for simplicity and robustness
        loader = DirectoryLoader(
            temp_dir, 
            glob="**/*[.pdf,.txt]",  # Load both PDF and TXT files
            loader_cls=lambda path: PyPDFLoader(path) if path.endswith('.pdf') else TextLoader(path),
            show_progress=True,
            use_multithreading=True,
            silent_errors=True # Continue if a file fails to load
        )
        all_docs = loader.load()
        
    if not all_docs:
        raise gr.Error("Error: Could not load content from any uploaded files. Please check file formats.")

    progress(0.2, desc="Loading embedding model...")
    # Using a multilingual model to handle Tamil, Hindi, and English
    embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-mpnet-base-v2")

    progress(0.4, desc="Splitting text with Semantic Chunker...")
    text_splitter = SemanticChunker(embeddings)
    split_docs = text_splitter.split_documents(all_docs)

    progress(0.7, desc="Building vector store...")
    vector_store = FAISS.from_documents(split_docs, embeddings)

    progress(0.9, desc="Knowledge base is ready.")
    return vector_store.as_retriever(search_kwargs={"k": 5}), "✅ Knowledge base is built. You can now ask questions."

def query_knowledge_base(retriever, query: str, progress=gr.Progress(track_tqdm=True)):
    """
    Fast function to query the pre-built knowledge base and run the Self-RAG process.
    """
    if retriever is None:
        raise gr.Error("Please build the knowledge base first by uploading documents and clicking the 'Build' button.")
    if not query.strip():
        raise gr.Error("Please enter a query.")

    # Fetch API key from environment variables - a standard practice
    api_key = os.environ.get('GOOGLE_API_KEY')
    if not api_key:
        raise gr.Error("GOOGLE_API_KEY environment variable not found. Please set it before running.")

    progress(0.5, desc="Retrieving relevant documents...")
    retrieved_docs = retriever.get_relevant_documents(query)
    context = "\n---\n".join([doc.page_content for doc in retrieved_docs])

    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key=api_key, temperature=0.0)

    if not context.strip():
        return "No relevant context was found in the documents.", "Could not generate an answer.", "Critique not applicable as no answer was generated."

    progress(0.7, desc="Generating answer...")
    generation_parser = JsonOutputParser(pydantic_object=GeneratedAnswer)
    generation_prompt = ChatPromptTemplate.from_template(
        "Based ONLY on the context below, provide a direct and concise answer to the query. Your answer must be in English.\n{format_instructions}\n\n## Context\n{context}\n\n## Query\n{query}",
        partial_variables={"format_instructions": generation_parser.get_format_instructions()}
    )
    generation_chain = generation_prompt | llm | generation_parser
    generated_answer = generation_chain.invoke({"context": context, "query": query})

    progress(0.9, desc="Performing self-critique...")
    critique_parser = JsonOutputParser(pydantic_object=AnswerCritique)
    critique_prompt = ChatPromptTemplate.from_template(
        "You are an impartial judge. Evaluate if the 'Generated Answer' is fully supported by the 'Provided Context'.\n{format_instructions}\n\n## Provided Context\n{context}\n\n## Generated Answer\n{answer}",
        partial_variables={"format_instructions": critique_parser.get_format_instructions()}
    )
    critique_chain = critique_prompt | llm | critique_parser
    critique = critique_chain.invoke({"context": context, "answer": generated_answer['answer']})

    # Format outputs for the UI
    retrieved_md = f"```\n{context}\n```"
    generated_md = generated_answer['answer']
    critique_md = f"**Is the answer grounded in the documents?** `{critique['is_grounded']}`\n\n**Justification:** {critique['critique']}"

    progress(1, desc="Done.")
    return retrieved_md, generated_md, critique_md

# --- Build the Gradio UI ---
def create_ui():
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue")) as demo:
        retriever_state = gr.State()

        gr.Markdown("# 🗣️ Self-RAG: Multilingual Document Analysis")
        gr.Markdown(
            "Upload documents in different languages (e.g., Tamil, Hindi), ask questions in English, "
            "and get answers in English. This app uses a Retrieval-Augmented Generation (RAG) pipeline that critiques its own answers for factual grounding."
        )

        with gr.Row(variant='panel'):
            with gr.Column(scale=1):
                gr.Markdown("### **STEP 1: Build Knowledge Base**")
                files_input = gr.File(label="Upload Documents (.pdf, .txt)", file_count="multiple")
                build_button = gr.Button("Build Knowledge Base", variant="primary")
                build_status = gr.Markdown("Status: Waiting for documents...")

            with gr.Column(scale=2):
                gr.Markdown("### **STEP 2: Ask a Question**")
                query_input = gr.Textbox(label="Question (in English)", placeholder="e.g., Who won the T20 match described in the document?", lines=4)
                run_button = gr.Button("Get Answer", variant="primary")

        gr.Markdown("---")
        gr.Markdown("### **RESULTS**")

        with gr.Accordion("✅ Generated Answer", open=True):
            generated_output = gr.Markdown()

        with gr.Accordion("🤔 Self-Critique", open=True):
            critique_output = gr.Markdown()

        with gr.Accordion("📚 Retrieved Context (Evidence)", open=False):
            retrieved_output = gr.Markdown()

        build_button.click(
            fn=build_knowledge_base,
            inputs=[files_input],
            outputs=[retriever_state, build_status]
        )

        run_button.click(
            fn=query_knowledge_base,
            inputs=[retriever_state, query_input],
            outputs=[retrieved_output, generated_output, critique_output]
        )
    return demo

if __name__ == "__main__":
    app = create_ui()
    app.launch(share=True, debug=True)
