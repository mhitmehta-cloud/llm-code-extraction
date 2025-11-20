# LLM Codebase Knowledge Extraction

## What This Project Does
This project analyzes a source-code repository, breaks the code into meaningful pieces, and uses an LLM to extract structured information.  

---

## Overview

### **1. Repository Reading**
The repository is cloned (shallow clone for efficiency) and basic metadata is collected, such as file paths, languages, and line counts.

### **2. Code Parsing**
Java files are parsed to identify:
- classes,
- methods,
- signatures,
- start/end line numbers,
- and comments.

If a file cannot be parsed or contains no methods, it is treated as plain text.

### **3. Chunking**
Code is split into smaller chunks based on configurable `max_chars` and `overlap` values.  
This makes the content manageable for embedding and for the LLM.

### **4. Embedding**
Each chunk is converted into a vector representation using a SentenceTransformer model.  
These embeddings are stored on disk for fast future retrieval.

### **5. Retrieval (Top-K Matching)**
When a query is sent to the API:
1. The query is embedded.
2. The embedding is compared with stored chunk embeddings.
3. The most relevant chunks (Top-K) are selected based on similarity.

### **6. Prompt Assembly**
A prompt is constructed using:
- a configurable header,
- extraction instructions,
- the JSON schema,
- and the retrieved code snippets.

The prompt size is capped using `max_context_chars` to stay within the LLM’s context window.

### **7. LLM Extraction**
The LLM reads the assembled prompt and returns structured JSON.  
The returned JSON is validated against the schema defined in `config.json`.

### **8. Output**
If validation succeeds, the extracted knowledge is written to `extracted_knowledge.json`.

---

## Best Practices Applied

- Each step (parsing, chunking, embedding, retrieval, extraction) is handled by a dedicated component.
- All key parameters — model names, chunk sizes, prompts, schema — come directly from `config.json`.
- Prompts, raw LLM outputs, and intermediate artifacts are saved for inspection.
- Exception Handling - Parsing failures or missing files fall back to safe defaults instead of causing full pipeline failures.

---

## Assumptions

- Java is the primary language requiring structured parsing; other languages are handled as plain text.
- The LLM returns exactly one JSON object enclosed in `{ ... }`.
- Queries are meaningful enough for embedding-based retrieval to locate relevant chunks.

---

## Limitations

- Only Java supports detailed AST parsing.
- JSON extraction relies on locating the first and last curly braces, which may break with noisy LLM outputs.
- The entire pipeline must be re-run when the repository content changes.
