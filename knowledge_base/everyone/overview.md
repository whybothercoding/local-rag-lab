# Local RAG Lab

Local RAG Lab answers questions about a small business's own documents. It runs on one computer and sends nothing outside it.

## How an answer is made

The system searches the documents you are allowed to read, and a local chat model picks the sentences that answer your question.
The answer is those sentences, copied word for word, each shown with its file, section and file date.
The chat model never writes answer text of its own.
When nothing in your documents answers the question, the system says it could not find this in the documents you can read.

## Language and models

The system works in English.
The chat model is `qwen3:8b` by default, run by Ollama on the same computer.
Without the chat model no question can be answered, and the system says so.
