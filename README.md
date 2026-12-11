# YT_Summariser: YouTube AI Assistant (RAG)

Paste a YouTube link, then ask questions about the video or request a summary. The app reads the video's transcript, finds the parts most relevant to your question, and answers using only that content.

It works with videos in many languages: English is preferred, and if a video has no English captions, the first available language is used.

Screenshots

Home page Paste a YouTube link and click Index Video.

Question and answer Ask a question or request a summary of the video.

<img width="1917" height="966" alt="Screenshot 2026-11-05 113845" src="https://github.com/user-attachments/assets/1d362571-cb69-4c93-9d4d-06409e826f9d" />
<img width="1917" height="962" alt="Screenshot 2026-11-05 114015" src="https://github.com/user-attachments/assets/0f9a5123-2502-4fbc-b906-3ed67e144ed8" />
<img width="1917" height="965" alt="Screenshot 2026-11-05 114814" src="https://github.com/user-attachments/assets/c54cc05c-af0a-49e0-893b-bdd91d64a88d" />
<img width="1917" height="971" alt="Screenshot 2026-11-05 114842" src="https://github.com/user-attachments/assets/9af7ec25-eb72-4ca4-a11e-77fd72229004" />

## How it works

1. **Fetch** the video's transcript (captions) from YouTube.
2. **Split** it into overlapping chunks (about 1000 characters each).
3. **Embed** the chunks with Gemini embeddings and store them in a FAISS vector store.
4. **Retrieve** the 4 chunks most similar to your question.
5. **Generate** an answer with a Gemini model, using only those chunks as context.

## Tech stack

- Python
- Streamlit (web interface)
- LangChain (pipeline)
- Google Gemini (embeddings and LLM)
- FAISS (vector search)
- youtube-transcript-api (captions)

## Project structure

```
.
├── app.py                      # Streamlit web app
├── YT_Chatbot_Assistant.ipynb  # Notebook that builds the pipeline step by step
├── requirements.txt            # Python dependencies
├── .env.example                # Template for your API key
└── .gitignore
```

`app.py` and the notebook are independent. The app does not use the notebook.

## Setup

1. Clone the repo and install the dependencies:
   ```bash
   git clone https://github.com/YOUR_USERNAME/YT_Summariser.git
   cd YT_Summariser
   pip install -r requirements.txt
   ```

2. Get a free API key from [Google AI Studio](https://aistudio.google.com/).

3. Create a `.env` file in the project folder (copy `.env.example`) and add your key:
   ```
   GOOGLE_API_KEY=your_key_here
   ```

## Run the app

```bash
streamlit run app.py
```

If the `streamlit` command isn't found, use:
```bash
python -m streamlit run app.py
```

Then open the local address shown in the terminal (usually `http://localhost:8501`).

**Using it:**
1. Paste a YouTube URL and click **Index Video**.
2. Type a question (for example, "Can you summarize the video?") and click **Submit Question**.

## Run the notebook

```bash
jupyter notebook
```

Open `YT_Chatbot_Assistant.ipynb`, change `video_id` in the transcript cell to the ID of your video (the part after `v=` in the URL), and run the cells from the top.

## Notes and limitations

- **Rate limits:** the Gemini free tier allows about 100 embedding requests per minute. Chunks are embedded in small batches with pauses, so indexing a long video can take a couple of minutes.
- **Captions required:** videos with captions disabled can't be processed.
- **Answer scope:** the model only sees the 4 most relevant chunks, so summaries of long videos may not cover the whole video. Increase `k` in the retriever to broaden them.
- **Model name:** the LLM is set in `app.py` and the notebook (`ChatGoogleGenerativeAI(model=...)`). If you get a "model not found" error, update it to a current Gemini model from Google AI Studio.
- **Answer language:** answers follow the language of your question. To always answer in English, edit the prompt line in `app.py` and the notebook.

## Security

Never commit your real `.env` file. It is listed in `.gitignore`.
