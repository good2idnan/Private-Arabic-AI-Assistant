import streamlit as st
import time
from core.rag_engine import RAGEngine
from langchain_core.messages import HumanMessage, AIMessage

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Private Arabic AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# --- CUSTOM CSS FOR BILINGUAL SUPPORT ---
st.markdown("""
<style>
    .stChatFloatingInputContainer { background-color: #f0f2f6; }
    [data-testid="stChatMessage"] { border-radius: 15px; margin-bottom: 15px; }
    .rtl { direction: rtl; text-align: right; }
    .ltr { direction: ltr; text-align: left; }
</style>
""", unsafe_allow_html=True)

# --- SESSION STATE INITIALIZATION ---
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = RAGEngine()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "ingested" not in st.session_state:
    st.session_state.ingested = False

# --- SIDEBAR: DOCUMENT INGESTION ---
with st.sidebar:
    st.title("🗂️ Knowledge Hub")
    st.write("Upload your private documents to start the AI engine.")
    
    uploaded_files = st.file_uploader(
        "Upload PDF or Text Files", 
        type=["pdf", "txt"], 
        accept_multiple_files=True
    )
    
    if st.button("🚀 Process & Ingest"):
        if uploaded_files:
            with st.spinner("🧠 Analyzing and Indexing documents..."):
                all_text = []
                for uploaded_file in uploaded_files:
                    if uploaded_file.name.endswith(".txt"):
                        content = uploaded_file.read().decode("utf-8")
                        all_text.append(content)
                    elif uploaded_file.name.endswith(".pdf"):
                        # In a real app, use PyPDF2 or LangChain Loader here
                        st.warning("PDF processing requires PyPDF2 installed. Simulation active.")
                        all_text.append("Simulated PDF content for demo.")
                
                # Ingest into engine
                st.session_state.rag_engine.process_documents(all_text)
                st.session_state.ingested = True
                st.success("✅ Engine Ready!")
        else:
            st.error("Please upload at least one file.")

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# --- MAIN CHAT INTERFACE ---
st.title("🤖 Private AI Assistant")
st.caption("🔒 100% Local Inference | Arabic & English Supported")

# Display Chat History
for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("human"):
            st.write(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("ai"):
            st.write(message.content)

# Chat Input
if prompt := st.chat_input("Ask me anything... / اسألني أي شيء..."):
    # Display human message
    with st.chat_message("human"):
        st.write(prompt)
    
    # Store in history
    st.session_state.chat_history.append(HumanMessage(content=prompt))
    
    # Generate Response
    if not st.session_state.ingested:
        with st.chat_message("ai"):
            st.info("⚠️ Please upload and process documents in the sidebar first.")
    else:
        with st.spinner("🔍 Thinking..."):
            response = st.session_state.rag_engine.generate_response(
                prompt, 
                st.session_state.chat_history[:-1] # Exclude latest prompt from context history during retrieval
            )
            
            with st.chat_message("ai"):
                # Simulation of typing effect
                message_placeholder = st.empty()
                full_response = ""
                for chunk in response.split():
                    full_response += chunk + " "
                    time.sleep(0.05)
                    message_placeholder.markdown(full_response + "▌")
                message_placeholder.markdown(full_response)
            
            # Store in history
            st.session_state.chat_history.append(AIMessage(content=response))

# --- FOOTER ---
st.markdown("---")
st.markdown("Made with ❤️ using **Ollama** and **LangChain**")
