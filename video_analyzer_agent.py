import os
import time
import tempfile
import streamlit as st

from langchain_community.huggingface import HuggingFacePipeline
from transformers import pipeline
from langchain.agents import initialize_agent, Tool
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun

# ----------------- Streamlit Config ----------------- #
st.set_page_config(
    page_title="LangChain Video Chat Agent (HF Pipeline)",
    page_icon="🎥",
    layout="wide",
)

st.title("LangChain Video Chat Agent 🤖🎥")
st.header("Analyze Video + Ask Questions + Web Search")

# ----------------- Session State ----------------- #
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "video_text" not in st.session_state:
    st.session_state.video_text = ""
if "uploaded_video_name" not in st.session_state:
    st.session_state.uploaded_video_name = None
if "last_activity" not in st.session_state:
    st.session_state.last_activity = time.time()

def auto_scroll():
    js = "<script>window.scrollTo(0, document.body.scrollHeight);</script>"
    st.markdown(js, unsafe_allow_html=True)

def check_session_timeout():
    if time.time() - st.session_state.last_activity > 3600:
        st.session_state.clear()
        st.experimental_rerun()
    st.session_state.last_activity = time.time()

# ----------------- Video Processing ----------------- #
import whisper

def process_video(file):
    """Convert video to text transcription using Whisper"""
    try:
        if st.session_state.uploaded_video_name == file.name and st.session_state.video_text:
            return True

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
            temp_video.write(file.read())

        # --------- Whisper Transcription ---------
        model = whisper.load_model("base")  # base/medium/large choose 
        result = model.transcribe(temp_video.name)
        transcription = result["text"]
        # -----------------------------------------

        st.session_state.video_text = transcription
        st.session_state.uploaded_video_name = file.name
        st.success("Video processed and transcribed! 🎉")
        return True
    except Exception as e:
        st.error(f"Video processing error: {e}")
        return False
    finally:
        if 'temp_video' in locals():
            os.unlink(temp_video.name)


# ----------------- HuggingFace LLM ----------------- #
def initialize_agent_chain():
    # HF pipeline for text generation
    hf_pipe = pipeline("text-generation", model="tiiuae/falcon-7b-instruct")
    llm = HuggingFacePipeline(pipeline=hf_pipe)

    # DuckDuckGo Tool
    duck_tool = Tool(
        name="DuckDuckGo Search",
        func=lambda q: DuckDuckGoSearchRun().run(q),
        description="Useful for searching web information"
    )

    # Prompt template with video transcription
    template = """
You are an AI assistant. Use the following video transcription and external knowledge to answer questions.

Video Transcription:
{video_text}

Question: {question}
Answer:
"""
    prompt = PromptTemplate(
        input_variables=["video_text", "question"],
        template=template
    )

    # LLMChain
    llm_chain = LLMChain(llm=llm, prompt=prompt)

    # Initialize agent
    agent = initialize_agent(
        tools=[duck_tool],
        llm=llm,
        agent="zero-shot-react-description",
        verbose=True
    )
    return agent

agent = initialize_agent_chain()

# ----------------- UI ----------------- #
check_session_timeout()
video_file = st.file_uploader("Upload a video file", type=["mp4","mov","avi","mkv"])

if video_file:
    if st.session_state.uploaded_video_name != video_file.name or not st.session_state.video_text:
        process_video(video_file)

    st.video(video_file, format="video/mp4", start_time=0)

    # Chat interface
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(msg["user"])
            with st.chat_message("assistant"):
                st.write(msg["ai"])

    # User input
    col1, col2 = st.columns([5, 1])
    with col1:
        prompt_input = st.chat_input("Ask anything about the video...")
    with col2:
        search_button = st.button("Web Search 🔍")

    if prompt_input:
        with chat_container:
            with st.chat_message("user"):
                st.write(prompt_input)
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                message_placeholder.markdown("Thinking...")
                try:
                    response = agent.run({
                        "video_text": st.session_state.video_text,
                        "question": prompt_input
                    })
                except Exception as e:
                    response = f"Error: {e}"
                message_placeholder.markdown(response)
            st.session_state.chat_history.append({"user": prompt_input, "ai": response})
            auto_scroll()

    if search_button and st.session_state.chat_history:
        last_query = st.session_state.chat_history[-1]["user"]
        with chat_container:
            with st.chat_message("assistant"):
                search_results = DuckDuckGoSearchRun().run(last_query)
                st.markdown(search_results)
                st.session_state.chat_history.append({"user": f"🔍 Web search: {last_query}", "ai": search_results})
                auto_scroll()
else:
    st.info("Upload a video to begin analysis.")
