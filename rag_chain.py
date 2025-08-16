# rag_chain.py

# Import necessary libraries
from langchain_google_genai import ChatGoogleGenerativeAI
import os

def setup_gemini(model=None, temperature=None):
    """
    Set up a Gemini language model instance.
    
    Args:
        model: Optional model name override
        temperature: Optional temperature override
        
    Returns:
        A ChatGoogleGenerativeAI instance
    """
    # Get the Gemini API key and model from environment variables
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = model or os.getenv("GEMINI_MODEL")
    
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment variables. Please check your .env file.")
    
    if not model_name:
        # Use a default model if not specified
        model_name = "gemini-1.5-pro"
        print(f"GEMINI_MODEL not found in environment variables. Using default: {model_name}")
    
    # Create a language model instance with specific parameters
    llm = ChatGoogleGenerativeAI(
        temperature=temperature if temperature is not None else 0.2,  # Use provided temperature or default
        google_api_key=api_key,
        model=model_name,      # Use the model specified in the .env file or override
        top_p=0.85,            # More focused on most likely tokens
        top_k=40,              # Consider a good range of options
        max_output_tokens=2048 # Ensure we get detailed responses
    )
    
    return llm

def ask_question(cv_chunks, question, llm):
    """
    Ask a question about the CV using the language model.
    
    Args:
        cv_chunks: The chunks of text from the CV
        question: The question to ask
        llm: The language model
        
    Returns:
        The answer to the question
    """
    # Create context by joining the chunks
    # Only use the first 5 chunks to avoid token limits
    chunks_to_use = cv_chunks[:5] if len(cv_chunks) > 5 else cv_chunks
    context = "\n\n".join(chunks_to_use)
    
    # If context is empty or too short, return error
    if len(context) < 50:
        return "ERROR: Not enough content was extracted from the CV. Please make sure the uploaded file contains readable text."
    
    # Create prompt with context and question
    prompt = f"""
    ROLE: You are an expert CV/resume analyzer with deep knowledge of professional profiles and hiring practices.
    
    TASK: I'm providing you with content from a CV/resume that you need to analyze to answer a specific question.
    
    CV CONTENT:
    -------------------------
    {context}
    -------------------------
    
    USER QUESTION: {question}
    
    INSTRUCTIONS:
    1. Focus only on information explicitly stated in the CV
    2. Extract and organize relevant details from the CV that answer the question
    3. Use bullet points or clear formatting when appropriate
    4. If the information is not in the CV, clearly state: "This information is not found in the CV"
    5. Do not make assumptions about information not provided
    6. Remember that you are reading a real CV of a real person seeking employment
    
    Always provide factual information from the CV, formatted in a clear and professional way.
    """
    
    # Get answer from the language model
    response = llm.invoke(prompt)
    
    # Return the response content
    return response.content

def analyze_cv(cv_chunks, llm):
    """
    Perform a comprehensive analysis of a CV.
    
    Args:
        cv_chunks: The chunks of text from the CV
        llm: The language model
        
    Returns:
        A dictionary containing different sections of the CV analysis
    """
    # Create context by joining the chunks
    context = "\n\n".join(cv_chunks)
    
    # If context is empty or too short, return error
    if len(context) < 50:
        return {
            "summary": "ERROR: Not enough content was extracted from the CV.",
            "personal_info": "Not available",
            "experience": "Not available",
            "education": "Not available",
            "skills": "Not available",
            "strengths": "Not available"
        }
    
    # Create prompt for comprehensive CV analysis
    analysis_prompt = f"""
    ROLE: You are an expert CV/resume analyzer with deep knowledge of professional profiles and hiring practices.
    
    TASK: I'm providing you with content from a CV/resume that you need to analyze comprehensively. 
    Provide a structured analysis with specific sections.
    
    CV CONTENT:
    -------------------------
    {context}
    -------------------------
    
    INSTRUCTIONS:
    Create a comprehensive analysis of this CV with the following sections:
    
    1. SUMMARY: Provide a concise 2-3 sentence professional summary of the candidate's profile.
    
    2. PERSONAL_INFO: Extract contact information, location, and any personal details provided.
    
    3. EXPERIENCE: Analyze work experience, job roles, companies, achievements, and duration.
    
    4. EDUCATION: Summarize educational background, degrees, institutions, and relevant dates.
    
    5. SKILLS: List all technical, professional, and soft skills mentioned in the CV.
    
    6. STRENGTHS: Identify 3-5 key strengths based on the overall profile.
    
    Format your response in markdown with clear sections. If any information is not available, state so clearly.
    """
    
    # Get the analysis from the language model
    response = llm.invoke(analysis_prompt)
    response_content = response.content
    
    # Parse the response to extract different sections
    sections = {
        "summary": "Not available",
        "personal_info": "Not available",
        "experience": "Not available",
        "education": "Not available", 
        "skills": "Not available",
        "strengths": "Not available"
    }
    
    # Simple parsing logic - extract sections based on headings
    current_section = None
    section_content = ""
    
    for line in response_content.split("\n"):
        # Check if line contains a section header
        if "SUMMARY" in line.upper() or "SUMMARY:" in line:
            current_section = "summary"
            section_content = ""
        elif "PERSONAL" in line.upper() or "PERSONAL INFO:" in line or "CONTACT" in line.upper():
            # Save previous section content if any
            if current_section and section_content:
                sections[current_section] = section_content.strip()
            current_section = "personal_info"
            section_content = ""
        elif "EXPERIENCE" in line.upper() or "WORK" in line.upper() or "EMPLOYMENT" in line.upper():
            # Save previous section content if any
            if current_section and section_content:
                sections[current_section] = section_content.strip()
            current_section = "experience"
            section_content = ""
        elif "EDUCATION" in line.upper() or "ACADEMIC" in line.upper():
            # Save previous section content if any
            if current_section and section_content:
                sections[current_section] = section_content.strip()
            current_section = "education"
            section_content = ""
        elif "SKILLS" in line.upper() or "TECHNICAL" in line.upper():
            # Save previous section content if any
            if current_section and section_content:
                sections[current_section] = section_content.strip()
            current_section = "skills"
            section_content = ""
        elif "STRENGTHS" in line.upper() or "KEY STRENGTHS" in line.upper():
            # Save previous section content if any
            if current_section and section_content:
                sections[current_section] = section_content.strip()
            current_section = "strengths"
            section_content = ""
        elif current_section:  # If we're in a section, add content
            section_content += line + "\n"
    
    # Add the last section
    if current_section and section_content:
        sections[current_section] = section_content.strip()
    
    # If parsing failed or returned empty sections, use full response
    if all(v == "Not available" or v == "" for v in sections.values()):
        # Just split the response roughly into sections
        sections["summary"] = response_content[:500] + "..."
        sections["experience"] = "See summary section for full analysis."
    
    return sections

def chat_with_image(image_bytes, text_content, question, chat_history, llm):
    """
    Chat with an image or document using the language model.
    
    Args:
        image_bytes: The image data in bytes (or None if not an image)
        text_content: The text content (or None if not text)
        question: The user's question
        chat_history: Previous chat history
        llm: The language model
        
    Returns:
        The model's response
    """
    try:
        # If we have image data, import the necessary library for multimodal
        if image_bytes:
            import google.generativeai as genai
            from PIL import Image
            import io
            
            # Configure the API key
            genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
            
            # Convert bytes to image
            image = Image.open(io.BytesIO(image_bytes))
            
            # Create a model instance
            model = genai.GenerativeModel('gemini-1.5-pro-vision')
            
            # Create prompt with the question
            prompt = f"I've uploaded an image. Please answer this question about it: {question}"
            
            # Generate response with the image
            response = model.generate_content([prompt, image])
            
            return response.text
        
        # If we have text content
        elif text_content:
            # Create a prompt with context and question
            prompt = f"""
            You're interacting with a document. Here is the content:
            
            {text_content[:5000]}  # Limit to avoid token limits
            
            User question: {question}
            
            Please answer based on the document content. If the information isn't in the document, 
            clearly state that you cannot find that information.
            """
            
            # Get answer from the language model
            response = llm.invoke(prompt)
            
            return response.content
        
        else:
            return "Error: No content was provided to analyze."
            
    except Exception as e:
        return f"Error processing the image or document: {str(e)}"
