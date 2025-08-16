# cv_processor.py

# Import necessary libraries
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
import os

def read_pdf(pdf_file):
    """
    Extract text from a PDF file.
    
    Args:
        pdf_file: The uploaded PDF file
        
    Returns:
        The extracted text as a string
    """
    try:
        # Create a PDF reader object
        pdf_reader = PdfReader(pdf_file)
        
        # Variable to store the text
        text = ""
        
        # Loop through each page in the PDF
        for i, page in enumerate(pdf_reader.pages):
            # Extract text from the page
            page_text = page.extract_text()
            
            # Add page number for better context
            if page_text:
                text += f"\n\n--- Page {i+1} ---\n\n"
                text += page_text
        
        # If no text was extracted, return error message
        if not text.strip():
            return "ERROR: No text could be extracted from this PDF. It may be scanned or contain only images."
        
        return text
    
    except Exception as e:
        return f"ERROR: Could not read PDF file: {str(e)}"

def process_cv(cv_text):
    """
    Process the CV text by splitting it into chunks.
    
    Args:
        cv_text: The extracted text from the CV
        
    Returns:
        A list of text chunks from the CV
    """
    # Split text into smaller chunks for processing
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    # Split the CV text into chunks
    chunks = text_splitter.split_text(cv_text)
    
    return chunks
