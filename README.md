# AI Agents

Six small LangGraph agents, each adding one idea to the last. I wrote them while learning how agents work, so they are short and meant to be read in order.

| File | What it adds |
| :-- | :-- |
| `aiAgent0.py` | One node that sends your message to a model (OpenAI) |
| `aiAgent1.py` | The same graph, running on Groq |
| `aiAgent2.py` | Memory, so it remembers the conversation |
| `aiAgent3.py` | Tools and a ReAct loop, using simple maths |
| `aiAgent4.py` | Drafter, which writes and edits a document with you, then saves it |
| `aiAgent5.py` | RAG, which answers questions about a PDF |

## Run one

```bash
git clone https://github.com/Kumar-Sahani200/AI-Agents.git
cd AI-Agents
pip install -r requirements.txt
```

Add your keys to a `.env` file. `aiAgent0.py` needs both, and the rest only need Groq.

```
GROQ_API_KEY=your-groq-key
OPENAI_API_KEY=your-openai-key
```

Then pick one:

```bash
python aiAgent5.py
```

The PDF agent reads `sample_report.pdf`, a made-up annual report for a bike shop that doesn't exist. To use your own, change `pdf_path` and the prompt in `aiAgent5.py`.
