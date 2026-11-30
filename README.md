# Customer Support FAQ Bot (Roll No 13)

## Problem statement
Small businesses can't staff support all day. This bot answers customer
questions from an FAQ list and escalates unknown ones.

## How it works
1. The FAQ CSV (`data/faq.csv`) is loaded.
2. All FAQs are placed in the LLM's system prompt.
3. The prompt says: if the answer is not in the FAQ, reply `ESCALATE`.
4. On `ESCALATE`, the question is saved to `data/escalated_questions.csv`
   with a ticket ID, time and status.

```
Question -> FAQ + rules in prompt -> LLM -> answer
                                         \-> ESCALATE -> saved to CSV
```

## Setup (Python 3.10 or newer)
```
pip install -r requirements.txt
streamlit run app.py
```
The browser opens at http://localhost:8501

Terminal version (needs only `requests`): `python cli.py`

## AI mode and offline mode
* **AI mode:** create a key in Google AI Studio (https://aistudio.google.com),
  then paste it in the sidebar, or set the `GEMINI_API_KEY` environment variable.
  The default model is `gemini-flash-latest`; change it in the sidebar if needed.
  Check Google's current free-tier limits.
* **Offline mode:** with no key, the bot uses TF-IDF keyword matching, so the
  demo still works. It is much less capable than the LLM and may miss
  reworded questions or match the wrong FAQ.

If the API call fails, the bot shows a note and uses offline matching.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit chat interface |
| `bot.py` | Prompt, LLM call, matching, escalation |
| `cli.py` | Terminal chat |
| `data/faq.csv` | Sample FAQ for a fictional online shop |
| `tests/test_bot.py` | Automated tests (`python -m pytest`) |

To use your own business data, edit `data/faq.csv` (columns `question,answer`)
or upload a CSV in the sidebar.

## Sample questions for the demo
| Question | Expected |
|---|---|
| How long does delivery take? | Answered |
| Is cash on delivery available? | Answered |
| How do I reset my password? | Answered |
| Do you sell gift cards? | Escalated |
| Can I get a bulk order discount? | Escalated |

## Viva questions
* **Why put the FAQ in the prompt?** The list is small, so no database or model
  training is needed, and the LLM can match reworded questions.
* **How is made-up information reduced?** Strict rules, low temperature and the
  `ESCALATE` keyword. This lowers the risk but cannot remove it.
* **What if the FAQ becomes very large?** Retrieve only the most relevant
  entries first (RAG with embeddings).

## Limitations and future work
No login for the escalation tab, simple CSV storage (not safe for many users
at once), English-focused offline matching. Future: database, email alerts,
embeddings-based search.
