🎬 YouTube RAG Chatbot Using RAG

This application allows users to analyze any YouTube video using a RAG (Retrieval Augmented Generation) pipeline powered by:

🧠 Groq Llama3-70B

🔍 HuggingFace MiniLM Embeddings

📚 FAISS Vector Store

🕸️ LCEL (LangChain Expression Language)

🎨 Streamlit Chat UI

Users only enter a YouTube video ID and ask questions.
The system generates answers only from the video transcript.

🚀 Features

Extracts YouTube transcript automatically

Uses LCEL to build a clean RAG pipeline

Uses FAISS for fast vector retrieval

Uses Groq Llama3-70B for ultra-fast inference

Simple ChatGPT-like Streamlit UI

No user API key needed (keys stored in .env)

Clean GitHub-ready structure

📂 Project Structure
youtube_rag_app/
│
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
└── .env.example

🔧 Installation

1. Clone the repository
   git clone https://github.com/anshikaparikh/Youtube-Chatbot-using-RAG.git
   cd Youtube-Chatbot-using-RAG

2. Create a virtual environment
   python -m venv venv
   source venv/bin/activate # Mac/Linux
   venv\Scripts\activate # Windows

3. Install dependencies
   pip install -r requirements.txt

4. Add your Groq API key

Create a .env file:

GROQ_API_KEY=your_actual_groq_key_here

▶️ Run the App
streamlit run app.py

Then open the URL:

http://localhost:8501

❗ Troubleshooting

If you see this error:

no element found: line 1, column 0

This happens due to YouTube blocking transcript API requests on some networks.

Fixes:

Switch to another WiFi / Hotspot

Use VPN

Test on Colab

Or switch to Whisper transcription (recommended upgrade)

⭐ Future Enhancements

Whisper transcription for videos without subtitles

Multi-video RAG memory

Chunk source citation

Advanced UI themes

💛 Author

Anshika Parikh
LLMs • RAG • LangChain • Groq • Data Science
