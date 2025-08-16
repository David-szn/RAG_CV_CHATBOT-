# RAG CV Extrato - Workflow and Steps

## Overall Workflow of the Project

1. **User Input**: 
   - User uploads a CV/resume PDF file
   - User asks a question about the CV

2. **Document Processing**:
   - Extract text from the PDF
   - Split the text into smaller chunks (for easier processing)
   - Create "embeddings" (computer-friendly representations) of the text chunks

3. **Question Answering**:
   - Convert the user's question to an embedding
   - Find the most relevant parts of the CV
   - Use AI to generate an answer based on those relevant parts

4. **Display Results**:
   - Show the answer to the user in a simple interface

## Step-by-Step Plan for Building

### Step 1: Set Up Your Project
- Create a folder structure
- Install required libraries
- Set up your OpenAI API key

### Step 2: Create the CV Processor
- Write code to read PDF files
- Split the text into manageable chunks
- Create a function to process the CV text

### Step 3: Set Up the RAG System
- Create a vector store for the CV data
- Build a retrieval system using LangChain
- Connect to the OpenAI API for question answering

### Step 4: Create the User Interface
- Set up a simple Streamlit interface
- Add file upload functionality
- Add a text input for questions
- Display the answers

### Step 5: Test and Improve
- Test with different CV formats
- Improve error handling
- Make the interface more user-friendly

## Project Structure
```
CV Extrator/
├── app.py               # Main Streamlit application
├── cv_processor.py      # Functions to process CVs
├── rag_chain.py         # LangChain setup for RAG
├── .env                 # Environment variables (API key)
└── requirements.txt     # Project dependencies
```
