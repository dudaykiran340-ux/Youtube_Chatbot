import os
import time
from dotenv import load_dotenv
import streamlit as st
 
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
 
# ---------------------------------------------------------------------------
# 1. Page configuration (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="YouTube AI Assistant",
    page_icon="✨",
    layout="centered"
)
 
# Load environment variables from the .env file (e.g. GOOGLE_API_KEY)
load_dotenv()
 
# ---------------------------------------------------------------------------
# 2. Custom CSS for a minimalist, modern look
# ---------------------------------------------------------------------------
st.markdown("""
    <style>
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 750px;
        }
        .main-header {
            text-align: center;
            margin-bottom: 2rem;
        }
        .main-header h1 {
            font-weight: 700;
            letter-spacing: -0.5px;
            margin-bottom: 0.4rem;
        }
        .main-header p {
            color: #6c757d;
            font-size: 1rem;
        }
        .thumbnail-container img {
            border-radius: 12px;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
            margin-bottom: 1.5rem;
        }
        div.stButton > button {
            width: 100%;
            border-radius: 8px;
            height: 2.8rem;
            font-weight: 500;
        }
    </style>
""", unsafe_allow_html=True)
 
# ---------------------------------------------------------------------------
# 3. API key check: stop the app early if the key is missing
# ---------------------------------------------------------------------------
if not os.getenv("GOOGLE_API_KEY"):
    st.error("🔑 `GOOGLE_API_KEY` missing in environment variables. Please check your `.env` file.")
    st.stop()
 
 
# ---------------------------------------------------------------------------
# 4. Helper functions
# ---------------------------------------------------------------------------
def extract_video_id(url: str) -> str:
    """Pull the video ID out of a standard or short YouTube URL."""
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    # Assume the user pasted a bare video ID
    return url.strip()
 
 
def get_transcript_data(video_id: str):
    """Fetch a transcript in whatever language is available (English preferred).
 
    Returns (text, None) on success or (None, error_message) on failure.
    """
    try:
        api = YouTubeTranscriptApi()
 
        # List every transcript available for this video (any language)
        transcript_list = api.list(video_id)
 
        try:
            # Prefer English if the video has it
            transcript = transcript_list.find_transcript(["en"])
        except Exception:
            # Otherwise fall back to the first available transcript
            # (manual captions are listed before auto-generated ones)
            transcript = next(iter(transcript_list))
 
        fetched = transcript.fetch()
 
        # Join all caption snippets into one long block of text
        full_text = " ".join(snippet.text for snippet in fetched)
        return full_text, None
 
    except Exception as e:
        return None, str(e)
 
 
@st.cache_resource(show_spinner=False)
def create_vector_store(video_id):
    """Fetch the transcript, split it into chunks, embed it, and store it in FAISS.
 
    Cached per video ID so re-indexing the same video is instant.
    Note: errors are cached too, so restart/clear the cache after fixing a bug.
    """
    transcript, error = get_transcript_data(video_id)
 
    if error:
        return None, error
 
    # Split the transcript into overlapping chunks for better retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(transcript)
 
    # Gemini embeddings are multilingual, so non-English text works fine
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )
 
    # Free tier allows ~100 embedding requests per minute (each chunk counts as one),
    # so embed in small batches with a pause and retry if the limit is hit.
    BATCH_SIZE = 20
    PAUSE_SECONDS = 15
    MAX_RETRIES = 5
 
    vectorstore = None
 
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
 
        for attempt in range(MAX_RETRIES):
            try:
                if vectorstore is None:
                    # Build the in-memory vector store from the first batch
                    vectorstore = FAISS.from_texts(batch, embeddings)
                else:
                    vectorstore.add_texts(batch)
                break
            except Exception as e:
                if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                    time.sleep(60)  # wait for the per-minute quota to reset
                else:
                    return None, str(e)
        else:
            return None, "Gemini rate limit reached. Please wait a few minutes and try again."
 
        # Pause between batches (not needed after the last one)
        if i + BATCH_SIZE < len(chunks):
            time.sleep(PAUSE_SECONDS)
 
    return vectorstore, None
 
 
# ---------------------------------------------------------------------------
# 5. Header
# ---------------------------------------------------------------------------
st.markdown("""
    <div class="main-header">
        <h1>YouTube AI Assistant</h1>
        <p>Extract transcripts and query video insights seamlessly.</p>
    </div>
""", unsafe_allow_html=True)
 
# ---------------------------------------------------------------------------
# 6. Step 1: Input section (paste a link and index the video)
# ---------------------------------------------------------------------------
video_url = st.text_input(
    label="YouTube URL",
    placeholder="Paste YouTube link (e.g., https://www.youtube.com/watch?v=...)",
    label_visibility="collapsed"
)
 
col1, col2 = st.columns([3, 1])
with col1:
    st.caption("Paste a link to index and ask questions.")
with col2:
    process_btn = st.button("Index Video", type="primary")
 
if process_btn:
    if video_url:
        v_id = extract_video_id(video_url)
        st.session_state["video_id"] = v_id
 
        with st.spinner("Processing transcript & indexing..."):
            vectorstore, error = create_vector_store(v_id)
            if error:
                st.error(f"Error fetching transcript: {error}")
            else:
                # Keep the vector store across Streamlit reruns
                st.session_state["vectorstore"] = vectorstore
                st.toast("Video indexed successfully!", icon="✅")
    else:
        st.warning("Please enter a YouTube link.")
 
st.divider()
 
# ---------------------------------------------------------------------------
# 7. Step 2: Thumbnail preview and Q&A workspace
# ---------------------------------------------------------------------------
if "video_id" in st.session_state:
    v_id = st.session_state["video_id"]
 
    # Show the video thumbnail
    thumbnail_url = f"https://img.youtube.com/vi/{v_id}/maxresdefault.jpg"
    st.image(thumbnail_url, use_container_width=True)
 
if "vectorstore" in st.session_state:
    query = st.text_input(
        label="Ask a question",
        placeholder="Ask a question about the video or request a summary...",
        key="user_query"
    )
 
    if st.button("Submit Question"):
        if query:
            with st.spinner("Analyzing content..."):
                # Retrieve the 4 most similar transcript chunks
                retriever = st.session_state["vectorstore"].as_retriever(search_kwargs={"k": 4})
 
                # Prompt: answer only from the transcript, in the question's language.
                # To always answer in English, change the second instruction to
                # "Always reply in English."
                prompt_template = """
                You are a concise, helpful assistant. Answer the question based strictly on the provided transcript context.
                The transcript may be in any language. Reply in the same language as the question.
 
                Context:
                {context}
 
                Question:
                {question}
 
                Answer:
                """
 
                prompt = PromptTemplate.from_template(prompt_template)
                llm = ChatGoogleGenerativeAI(
                    model="gemini-3.6-flash",
                    temperature=0.2
                )
 
                def format_docs(docs):
                    """Merge retrieved chunks into a single context string."""
                    return "\n\n".join([doc.page_content for doc in docs])
 
                # RAG chain: retrieve -> fill prompt -> LLM -> plain string
                rag_chain = (
                    {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )
 
                response = rag_chain.invoke(query)
 
                st.markdown("---")
                st.markdown("#### Answer")
                st.write(response)
        else:
            st.warning("Please enter a question.")