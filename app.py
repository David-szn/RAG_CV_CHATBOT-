# app.py

# Import necessary libraries
import streamlit as st
import os
from dotenv import load_dotenv
import base64
from PIL import Image
import io

# Import our custom modules
from cv_processor import read_pdf, process_cv
from rag_chain import setup_gemini, ask_question, analyze_cv, chat_with_image

# Load environment variables from .env file
load_dotenv()

# Set up the page configuration
st.set_page_config(page_title="RAG CV Extrato", page_icon="📄", layout="wide")

# Create the main title and description
st.title("📄 RAG CV Extrato Pro")
st.subheader("Analyze CVs and chat with documents using Google Gemini AI")

# Create a sidebar with information
with st.sidebar:
    st.markdown("## About")
    st.markdown("RAG CV Extrato Pro helps you analyze resumes and chat with documents using Google Gemini AI.")
    
    st.markdown("## Features")
    st.markdown("1. **CV Extractor** - Get a complete breakdown of a resume")
    st.markdown("2. **Chatbot** - Chat with AI or analyze documents/images")
    
    st.markdown("---")
    
    # Add model selection
    st.markdown("## Model Settings")
    model_option = st.selectbox(
        "Select Gemini Model",
        options=["gemini-2.0-flash", "gemini-1.5-pro", "gemini-1.0-pro"],
        index=0
    )
    
    # Add temperature slider
    temperature = st.slider(
        "Temperature (Creativity)", 
        min_value=0.0, 
        max_value=1.0, 
        value=0.2, 
        step=0.1
    )
    
    # Save settings to session state
    if 'model_settings' not in st.session_state:
        st.session_state.model_settings = {
            "model": model_option,
            "temperature": temperature
        }
    else:
        st.session_state.model_settings = {
            "model": model_option,
            "temperature": temperature
        }

# Create tabs for different functionalities
tab1, tab2 = st.tabs(["CV Extractor", "Chatbot"])

# Tab 1: CV Extractor
with tab1:
    st.header("CV Extractor")
    st.write("Upload a CV/resume to extract and analyze information")
    
    # Create file uploader for CV Analysis
    uploaded_cv_analysis = st.file_uploader("Upload a CV/Resume (PDF format)", type="pdf", key="cv_analysis")

# Initialize session state for each tab
if 'tab1_processed' not in st.session_state:
    st.session_state.tab1_processed = False
if 'tab1_cv_chunks' not in st.session_state:
    st.session_state.tab1_cv_chunks = None
if 'tab1_cv_text' not in st.session_state:
    st.session_state.tab1_cv_text = None
if 'tab1_llm' not in st.session_state:
    st.session_state.tab1_llm = None
if 'tab1_analysis' not in st.session_state:
    st.session_state.tab1_analysis = None

# CV Analysis Tab - Process the uploaded file
if uploaded_cv_analysis is not None and not st.session_state.tab1_processed:
    with st.spinner("Processing the CV for analysis... This may take a minute."):
        try:
            # Check if file is a PDF
            if uploaded_cv_analysis.type != "application/pdf":
                st.error("Please upload a PDF file only.")
                st.stop()
                
            # Extract text from the PDF
            cv_text = read_pdf(uploaded_cv_analysis)
            st.session_state.tab1_cv_text = cv_text
            
            # Check if we encountered an error in the PDF reading
            if cv_text.startswith("ERROR:"):
                st.error(cv_text)
                st.stop()
                
            # Check if we got any substantial text
            if len(cv_text.strip()) < 100:
                st.error("The uploaded PDF contains very little text. Please upload a CV with more content.")
                st.stop()
            
            # Process the CV text to get chunks
            cv_chunks = process_cv(cv_text)
            
            # Check if chunking was successful
            if not cv_chunks or len(cv_chunks) == 0:
                st.error("Failed to process the CV text into chunks. Please try another file.")
                st.stop()
                
            st.session_state.tab1_cv_chunks = cv_chunks
            
            # Show the processed chunks in an expander
            with st.expander("View processed text chunks"):
                st.write(f"Total chunks: {len(cv_chunks)}")
                for i, chunk in enumerate(cv_chunks):
                    st.markdown(f"**Chunk {i+1}**")
                    st.text(chunk)
                    st.markdown("---")
            
            # Set up the Gemini model with user's chosen settings
            llm = setup_gemini(
                model=st.session_state.model_settings["model"],
                temperature=st.session_state.model_settings["temperature"]
            )
            st.session_state.tab1_llm = llm
            
            # Perform comprehensive CV analysis
            with st.spinner("Analyzing CV content... This may take a minute."):
                analysis = analyze_cv(cv_chunks, llm)
                st.session_state.tab1_analysis = analysis
            
            # Mark as processed
            st.session_state.tab1_processed = True
            
            st.success("CV analyzed successfully!")
        except Exception as e:
            st.error(f"Error analyzing the CV: {str(e)}")
            st.error(f"Details: {type(e).__name__}: {e}")
            st.info("Try uploading a different PDF file or check your internet connection.")

# Display CV analysis results if available
if st.session_state.tab1_processed and st.session_state.tab1_analysis:
    # Create columns for a better layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Main analysis section
        st.subheader("CV Summary")
        st.markdown(st.session_state.tab1_analysis["summary"])
        
        st.subheader("Professional Experience")
        st.markdown(st.session_state.tab1_analysis["experience"])
        
        st.subheader("Skills Assessment")
        st.markdown(st.session_state.tab1_analysis["skills"])
    
    with col2:
        # Sidebar with additional information
        st.subheader("Personal Information")
        st.markdown(st.session_state.tab1_analysis["personal_info"])
        
        st.subheader("Education")
        st.markdown(st.session_state.tab1_analysis["education"])
        
        st.subheader("Key Strengths")
        st.markdown(st.session_state.tab1_analysis["strengths"])
    
    # View raw CV data in expanders
    with st.expander("View raw CV text"):
        st.text_area("CV Content", st.session_state.tab1_cv_text, height=300)
    
    # Reset button for CV Analysis
    if st.button("Analyze a different CV", key="reset_analysis"):
        st.session_state.tab1_processed = False
        st.session_state.tab1_cv_chunks = None
        st.session_state.tab1_cv_text = None
        st.session_state.tab1_llm = None
        st.session_state.tab1_analysis = None
        st.experimental_rerun()

# Add the Chatbot Tab
with tab2:
    st.header("Chatbot")
    st.write("Chat with AI about documents or upload images for analysis")
    
    # Initialize session state for this tab
    if 'tab2_chat_history' not in st.session_state:
        st.session_state.tab2_chat_history = []
    
    # File uploader for document chat (accepts more file types)
    uploaded_doc = st.file_uploader(
        "Upload an image or document to chat with (optional)", 
        type=["pdf", "png", "jpg", "jpeg", "txt"],
        key="doc_chat"
    )
    
    # Display the uploaded file
    if uploaded_doc is not None:
        # Display the uploaded file
        if uploaded_doc.type.startswith('image'):
            # For images
            image = Image.open(uploaded_doc)
            st.image(image, caption="Uploaded Image", use_column_width=True, width=400)
        elif uploaded_doc.type == "application/pdf":
            # For PDFs, show first page as an image (simplified)
            st.info(f"PDF uploaded: {uploaded_doc.name}")
        else:
            # For text files
            st.info(f"Text document uploaded: {uploaded_doc.name}")
        
    # Chat interface
    st.markdown("### Chat with AI")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.tab2_chat_history:
            if message["role"] == "user":
                st.markdown(f"**You:** {message['content']}")
            else:
                st.markdown(f"**AI:** {message['content']}")
    
    # Chat input
    user_input = st.text_input("Type your message here:", key="user_chat_input")
    
    if st.button("Send", key="send_chat"):
        if user_input:
            # Add user message to chat history
            st.session_state.tab2_chat_history.append({"role": "user", "content": user_input})
            
            with st.spinner("Thinking..."):
                try:
                    # Set up the Gemini model
                    llm = setup_gemini(
                        model=st.session_state.model_settings["model"],
                        temperature=st.session_state.model_settings["temperature"]
                    )
                    
                    # Process based on if document is uploaded or not
                    if uploaded_doc is not None:
                        # Process the document based on type
                        if uploaded_doc.type == "application/pdf":
                            doc_text = read_pdf(uploaded_doc)
                            response = chat_with_image(None, doc_text, user_input, st.session_state.tab2_chat_history, llm)
                        elif uploaded_doc.type.startswith('image'):
                            # Convert the image to base64 for Gemini
                            image_bytes = uploaded_doc.getvalue()
                            response = chat_with_image(image_bytes, None, user_input, st.session_state.tab2_chat_history, llm)
                        else:
                            # Text files
                            text_content = uploaded_doc.getvalue().decode("utf-8")
                            response = chat_with_image(None, text_content, user_input, st.session_state.tab2_chat_history, llm)
                    else:
                        # Just chat without document context
                        response = llm.invoke(user_input).content
                    
                    # Add AI response to chat history
                    st.session_state.tab2_chat_history.append({"role": "assistant", "content": response})
                    
                    # Rerun to update the chat display
                    st.experimental_rerun()
                except Exception as e:
                    st.error(f"Error processing your request: {str(e)}")
        else:
            st.warning("Please enter a message to chat.")
    
    # Reset chat history
    if st.button("Clear chat", key="clear_chat"):
        st.session_state.tab2_chat_history = []
        st.experimental_rerun()
# This section has been moved to tab2
