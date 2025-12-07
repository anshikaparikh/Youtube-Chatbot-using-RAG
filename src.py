import os

from dotenv import load_dotenv
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
GROQ_KEY = os.getenv("groq")
# Load Transcript

def load_transcript(video_id: str):

    # Languages to try
    lang_options = ["en", "en-US", "hi", "auto"]

    for lang in lang_options:
        try:
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=[lang])
            text = " ".join(chunk["text"] for chunk in transcript_list)
            return text
        
        except NoTranscriptFound:
            continue
        except TranscriptsDisabled:
            break
        except Exception as e:
            print("Error:", e)
            continue

    # If nothing worked
    return None

#  Build RAG + LCEL Pipeline

def build_rag_lcel(transcript: str):

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.create_documents([transcript])

    # HuggingFace Embeddings
    embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # FAISS Vector DB
    vector_db = FAISS.from_documents(chunks, embed_model)
    retriever = vector_db.as_retriever(search_kwargs={"k": 4})

    # Groq LLM (Gemma / Llama3)
    llm = ChatGroq(
        groq_api_key=os.getenv("groq"),   
        model_name="llama3-70b-8192",              # best for RAG
        temperature=0.2
    )

    # Prompt Template
    prompt = PromptTemplate(
        template="""
You are a helpful assistant.
Answer ONLY using the context from the video transcript below.
If the context does not contain the answer, respond: "I don't know."

Context:
{context}

Question:
{question}
""",
        input_variables=["context", "question"]
    )

    # Format retrieved chunks
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # LCEL RAG Graph
    rag_chain = (
        RunnableParallel({
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        })
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


#  Streamlit UI

st.set_page_config(page_title="YouTube RAG Chatbot", layout="wide")
st.title("🎬 YouTube → RAG Chatbot (Groq + HF Embeddings + LCEL)")

# Session state
if "rag" not in st.session_state:
    st.session_state.rag = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
st.sidebar.header("Load YouTube Video")
video_id = st.sidebar.text_input("Enter YouTube Video ID (only ID):", value="Gfr50f6ZBvo")



if st.sidebar.button("Build RAG Model"):

    with st.spinner("Extracting transcript..."):
        transcript = load_transcript(video_id)
    if not transcript:
        st.error("❌ No transcript available for this video. Try another one.")
        st.stop()

    with st.spinner("Building RAG LCEL pipeline..."):
        st.session_state.rag = build_rag_lcel(transcript)

    st.success("RAG Model Ready!")


# Chat UI
if st.session_state.rag:
    user_input = st.chat_input("Ask something about the video...")

    # Display previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply = st.session_state.rag.invoke(user_input)
                st.write(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})

else:
    st.info("Enter video ID.")




