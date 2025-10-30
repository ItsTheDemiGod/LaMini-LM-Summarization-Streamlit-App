# 📄 LaMini-LM PDF Summarization & Question Answering App

A powerful Streamlit application that provides intelligent document analysis using LaMini-LM (Language Model Mini). This app offers two main features: automatic PDF summarization and intelligent question-answering about your documents.

## 🌟 Features

### 1. Document Summarization
- Upload any PDF document
- Automatically generates concise summaries using LaMini-Flan-T5-248M model
- Processes documents of any length through intelligent text chunking

### 2. Question Answering System
- Ask natural language questions about your uploaded PDF
- Uses Retrieval-Augmented Generation (RAG) for accurate answers
- Shows source sections for transparency
- Context-aware responses based on document content

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **Language Model:** LaMini-Flan-T5-248M (HuggingFace)
- **Framework:** LangChain
- **Embeddings:** sentence-transformers/all-MiniLM-L6-v2
- **Vector Database:** FAISS
- **PDF Processing:** PyPDF

## 📋 Prerequisites

- Python 3.8 or higher
- 4GB+ RAM recommended
- Internet connection for model downloads (first run only)

## 🚀 Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/LaMini-LM-Summarization-Streamlit-App.git
cd LaMini-LM-Summarization-Streamlit-App
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run streamlit_app.py
```

4. Open your browser and navigate to `http://localhost:8501`

## 💡 Usage

1. **Upload a PDF**: Click the file uploader and select your PDF document
2. **Choose a Feature**: 
   - Select "Summarization" to generate a summary
   - Select "Question Answering" to ask questions about the document
3. **Get Results**: 
   - For summarization: Click "Generate Summary" button
   - For Q&A: Type your question and click "Get Answer"

## 📝 Example Questions

- "What is this document about?"
- "What are the key findings?"
- "Who are the main authors or contributors?"
- "What is the conclusion?"

## 🤖 Model Information

This app uses **LaMini-Flan-T5-248M** from MBZUAI, a compact yet powerful language model optimized for text generation tasks. The model is automatically downloaded on first run.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- LaMini-LM models by MBZUAI
- LangChain framework
- HuggingFace Transformers
- Streamlit

## ⚠️ Note

- First run will download the model (~1GB), which may take a few minutes
- Processing time depends on document size and your hardware
- For best performance, use PDFs with selectable text (not scanned images)
