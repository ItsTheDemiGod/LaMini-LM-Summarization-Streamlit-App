import streamlit as st 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration
from transformers import pipeline
import torch
import base64
import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline

# Model and tokenizer loading
checkpoint = "MBZUAI/LaMini-Flan-T5-248M"
tokenizer = T5Tokenizer.from_pretrained(checkpoint)
base_model = T5ForConditionalGeneration.from_pretrained(
    checkpoint, 
    device_map='auto', 
    torch_dtype=torch.float32
)

# File loader and preprocessing for summarization
def file_preprocessing(file):
    loader = PyPDFLoader(file)
    pages = loader.load_and_split()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
    texts = text_splitter.split_documents(pages)
    final_texts = ""
    for text in texts:
        final_texts = final_texts + text.page_content
    return final_texts

# LLM pipeline for summarization
def llm_pipeline(filepath):
    pipe_sum = pipeline(
        'summarization',
        model=base_model,
        tokenizer=tokenizer,
        max_length=500, 
        min_length=50
    )
    input_text = file_preprocessing(filepath)
    result = pipe_sum(input_text)
    result = result[0]['summary_text']
    return result

# Setup for Q&A system
@st.cache_resource
def setup_qa_system(filepath):
    # Load PDF
    loader = PyPDFLoader(filepath)
    pages = loader.load_and_split()
    
    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, 
        chunk_overlap=50
    )
    texts = text_splitter.split_documents(pages)
    
    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create vector store
    vectorstore = FAISS.from_documents(texts, embeddings)
    
    # Create LLM pipeline
    pipe = pipeline(
        'text2text-generation',
        model=base_model,
        tokenizer=tokenizer,
        max_length=512,
        temperature=0.3,
        top_p=0.95
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    
    # Create retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    return retriever, llm

# Display PDF
@st.cache_data
def displayPDF(file):
    with open(file, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode('utf-8')
    
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="600" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)

# Streamlit app configuration
st.set_page_config(layout="wide", page_title="PDF Analyzer")

def main():
    st.title("📄 PDF Summarization & Question Answering System")
    
    # Sidebar for feature selection
    st.sidebar.title("Features")
    feature = st.sidebar.radio(
        "Select a feature:",
        ["Summarization", "Question Answering"]
    )
    
    uploaded_file = st.file_uploader("Upload your PDF file", type=['pdf'])
    
    if uploaded_file is not None:
        # Create data folder if it doesn't exist
        if not os.path.exists("data"):
            os.makedirs("data")
        
        filepath = "data/" + uploaded_file.name
        with open(filepath, "wb") as temp_file:
            temp_file.write(uploaded_file.read())
        
        # Display PDF
        st.info("📄 Uploaded PDF")
        displayPDF(filepath)
        
        st.markdown("---")
        
        # Feature: Summarization
        if feature == "Summarization":
            st.subheader("📝 Document Summarization")
            if st.button("Generate Summary", type="primary"):
                with st.spinner("Generating summary... This may take a few minutes."):
                    try:
                        summary = llm_pipeline(filepath)
                        st.success("✅ Summarization Complete!")
                        st.write("**Summary:**")
                        st.write(summary)
                    except Exception as e:
                        st.error(f"Error during summarization: {str(e)}")
        
        # Feature: Question Answering
        elif feature == "Question Answering":
            st.subheader("❓ Ask Questions About Your Document")
            
            # Initialize QA system
            if 'retriever' not in st.session_state or st.session_state.get('current_file') != filepath:
                with st.spinner("Setting up Q&A system... This may take a minute."):
                    try:
                        st.session_state.retriever, st.session_state.llm = setup_qa_system(filepath)
                        st.session_state.current_file = filepath
                        st.success("✅ Q&A System Ready!")
                    except Exception as e:
                        st.error(f"Error setting up Q&A system: {str(e)}")
                        return
            
            # Question input
            question = st.text_input(
                "Enter your question:",
                placeholder="e.g., What is the main topic of this document?"
            )
            
            if st.button("Get Answer", type="primary") and question:
                with st.spinner("Finding answer..."):
                    try:
                        # Get relevant documents
                        docs = st.session_state.retriever.invoke(question)
                        
                        # Create context from documents
                        context = "\n\n".join([doc.page_content for doc in docs])
                        
                        # Create prompt
                        prompt = f"Based on the following context, answer the question.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
                        
                        # Get answer from LLM
                        answer = st.session_state.llm.invoke(prompt)
                        
                        st.write("**Answer:**")
                        st.success(answer)
                        
                        # Show source documents
                        with st.expander("📚 View Source Sections"):
                            for i, doc in enumerate(docs, 1):
                                st.write(f"**Source {i}:**")
                                st.write(doc.page_content)
                                st.write(f"*Page: {doc.metadata.get('page', 'N/A')}*")
                                st.markdown("---")
                    except Exception as e:
                        st.error(f"Error getting answer: {str(e)}")
            
            # Sample questions
            st.markdown("---")
            st.write("**💡 Try these sample questions:**")
            col1, col2 = st.columns(2)
            with col1:
                st.write("• What is this document about?")
                st.write("• What are the key findings?")
            with col2:
                st.write("• Who are the main authors or contributors?")
                st.write("• What is the conclusion?")

if __name__ == "__main__":
    main()