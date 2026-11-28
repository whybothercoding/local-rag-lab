# Adding documents

## Where files go

An administrator copies files into one of two folders on the server: `knowledge_base/everyone` for all accounts, or `knowledge_base/admins` for administrators only.
Subfolders are allowed. A file anywhere else is not indexed. There are no uploads.
While the app is running it indexes new, changed and removed files within five minutes. An administrator can use "Check documents now", or run `make sync ADMIN=<admin>`.

## Formats

Markdown, plain text, PDF, DOCX, PPTX, XLSX, ODT, HTML and CSV files are read.
Scanned PDFs have no text layer and are refused: there is no OCR.
Old `.doc`, `.xls` and `.ppt` files are not read.

## What the index keeps

A section of a document becomes one passage where it fits. A longer section is split between list items, table rows or paragraphs.
A passage that looks like an instruction aimed at the chat model is left out, and indexing reports it.
Indexing warns when two files state different figures for the same rule.
