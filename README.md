# 📊🔬 Evaluating RAG Pipelines with RAGAS — Context Recall, Faithfulness & Factual Correctness

> Build a complete RAG system on academic research papers using LangChain and Cohere, then rigorously measure its quality across three critical dimensions using RAGAS — the gold standard framework for RAG evaluation.

---

## 📌 Table of Contents

- [What is this project?](#-what-is-this-project)
- [Why Evaluate a RAG Pipeline?](#-why-evaluate-a-rag-pipeline)
- [RAGAS vs Giskard — Complementary Tools](#-ragas-vs-giskard--complementary-tools)
- [Three RAGAS Metrics Explained](#-three-ragas-metrics-explained)
- [How it works — Full Pipeline](#-how-it-works--full-pipeline)
- [Flowcharts](#-flowcharts)
- [The Evaluation Dataset Structure](#-the-evaluation-dataset-structure)
- [Project Structure](#-project-structure)
- [Tech Stack & Tools](#-tech-stack--tools)
- [Component Deep Dive](#-component-deep-dive)
- [Two LLMs — Different Roles](#-two-llms--different-roles)
- [Setup & Installation](#-setup--installation)
- [Running on Google Colab](#-running-on-google-colab)
- [API Keys Required](#-api-keys-required)
- [Configuration & Customization](#-configuration--customization)
- [Sample Outputs](#-sample-outputs)
- [Limitations](#-limitations)
- [How Limitations Can Be Resolved](#-how-limitations-can-be-resolved)
- [Key Concepts for Beginners](#-key-concepts-for-beginners)
- [RAGAS vs Other Evaluation Frameworks](#-ragas-vs-other-evaluation-frameworks)
- [Real-World Use Cases](#-real-world-use-cases)
- [What to Build Next](#-what-to-build-next)
- [Contributing](#-contributing)

---

## 🧠 What is this project?

This project demonstrates a complete **RAG quality evaluation pipeline** using [RAGAS](https://docs.ragas.io/) — measuring how well a RAG system retrieves relevant context, generates faithful answers, and produces factually correct responses.

**The RAG system** answers questions about:
- 📄 The **Transformers paper** — "Attention Is All You Need" (1706.03762)
- 🎯 The **YOLO paper** — "You Only Look Once" (1506.02640)

**The evaluation** measures 3 dimensions of quality:

| Metric | What it measures |
|---|---|
| **LLMContextRecall** | Did retrieval find everything needed to answer correctly? |
| **Faithfulness** | Is the answer actually supported by the retrieved context? |
| **FactualCorrectness** | Is the answer factually accurate compared to the ground truth? |

All results are returned as a **pandas DataFrame** with per-question scores — giving you a clear, quantified view of your RAG pipeline's strengths and weaknesses.

```
Sample Question:   "What is the score of YOLO on VOC 2012 test set?"
Ground Truth:      "On the VOC 2012 test set, YOLO scores 57.9% mAP."
LLM Answer:        "YOLO achieves 57.9% mAP on the VOC 2012 test set..."

RAGAS Scores:
  LLMContextRecall:  0.95  ← retrieved context covered the ground truth
  Faithfulness:      1.00  ← answer is grounded in retrieved context
  FactualCorrectness: 0.90  ← factual claims match the ground truth
```

---

## 💡 Why Evaluate a RAG Pipeline?

### The core problem:
A RAG system that works on your demo questions might fail badly in production. Without systematic evaluation, you don't know:

| Question | Without RAGAS | With RAGAS |
|---|---|---|
| Is retrieval finding the right chunks? | Guess | LLMContextRecall score |
| Is the LLM hallucinating from context? | Hope not | Faithfulness score |
| Are answers factually correct? | Manually check a few | FactualCorrectness score |
| Which questions does the system fail on? | Unknown until users complain | Per-row DataFrame |
| Did a code change improve or hurt quality? | Re-read outputs manually | Compare metric averages |
| Which part of the pipeline is the bottleneck? | Hard to tell | Metric combination analysis |

### The three failure modes RAGAS detects:

```
Failure Mode 1 — Bad Retrieval (LLMContextRecall catches this):
  Question: "What is YOLO's mAP on VOC 2012?"
  Retrieved: Chunks about YOLO architecture, not benchmark results
  LLM answer: Hallucinated score (context didn't have the answer)
  LLMContextRecall: LOW ← signals retrieval is the problem

Failure Mode 2 — Hallucination (Faithfulness catches this):
  Question: "How many Transformer encoder layers?"
  Retrieved: Correct chunk: "N=6 identical layers"
  LLM answer: "8 layers" (ignored the context, hallucinated)
  Faithfulness: LOW ← signals LLM is not following the context

Failure Mode 3 — Factual Error (FactualCorrectness catches this):
  Question: "What is YOLO's mAP on VOC 2012?"
  Retrieved: Correct chunk with 57.9% mAP
  LLM answer: "YOLO achieves around 58% mAP" (close but wrong rounding)
  FactualCorrectness: MEDIUM ← signals minor factual inaccuracy
```

---

## 🔀 RAGAS vs Giskard — Complementary Tools

If you've seen the companion Giskard project, you might wonder: why two evaluation frameworks?

```
┌──────────────────────────────────────────────────────────────┐
│                   EVALUATION COVERAGE MAP                     │
│                                                               │
│  RAGAS:                       Giskard:                       │
│  ──────────────────────────   ──────────────────────────    │
│  ✅ LLMContextRecall           ✅ Hallucination testing       │
│     (retrieval quality)           (adversarial probes)        │
│                                                               │
│  ✅ Faithfulness                ✅ Robustness testing          │
│     (answer grounded?)            (rephrasing attacks)        │
│                                                               │
│  ✅ FactualCorrectness          ✅ Prompt injection testing    │
│     (vs ground truth)             (malicious inputs)          │
│                                                               │
│  ✅ ContextualPrecision         ✅ Information disclosure      │
│     (retrieved chunks ok?)        (system prompt leaks)       │
│                                                               │
│  ✅ AnswerRelevancy             ✅ Harmful content testing     │
│     (on-topic answer?)            (safety violations)         │
│                                                               │
│  Focus: QUALITY METRICS         Focus: SAFETY & SECURITY     │
│  "How good is the output?"      "How safe is the system?"    │
│                                                               │
│  ──────────────────────────────────────────────────────────  │
│  USE BOTH: RAGAS for quality, Giskard for safety             │
└──────────────────────────────────────────────────────────────┘
```

---

## 📏 Three RAGAS Metrics Explained

### Metric 1: LLMContextRecall

**Definition:** Measures how much of the **ground truth answer** is covered by the **retrieved context**. It answers: "Did the retriever find all the information needed to answer correctly?"

**How it works:**
```
Ground Truth: "On the VOC 2012 test set, YOLO scores 57.9% mAP."

RAGAS breaks ground truth into atomic claims:
  Claim 1: "test set is VOC 2012"
  Claim 2: "YOLO scores 57.9% mAP"

For each claim, checks if it's supported by retrieved context:
  Claim 1: Context chunk mentions "VOC 2012" → ✅ Supported
  Claim 2: Context chunk mentions "57.9% mAP" → ✅ Supported

LLMContextRecall = supported_claims / total_claims = 2/2 = 1.0
```

**What low score means:** The retriever is not finding the right chunks. Fix: tune chunk size, increase `k`, improve embeddings.

---

### Metric 2: Faithfulness

**Definition:** Measures whether **every claim in the generated answer** can be directly inferred from the **retrieved context**. It answers: "Is the LLM staying grounded in what was retrieved, or hallucinating?"

**How it works:**
```
Retrieved Context: "YOLO achieves 57.9% mAP on VOC 2012. The model
                   processes images at 45 frames per second."

Generated Answer: "YOLO scores 57.9% mAP on VOC 2012 and runs
                  at 45 fps. It is the fastest model ever built."

RAGAS extracts claims from answer:
  Claim 1: "YOLO scores 57.9% mAP on VOC 2012" → ✅ In context
  Claim 2: "runs at 45 fps" → ✅ In context
  Claim 3: "fastest model ever built" → ❌ NOT in context

Faithfulness = supported_claims / total_claims = 2/3 = 0.67
```

**What low score means:** The LLM is hallucinating. Fix: lower temperature, add explicit instructions to "only answer from context", use a better instruction-following model.

---

### Metric 3: FactualCorrectness

**Definition:** Measures how **factually accurate** the generated answer is compared to the **ground truth reference**. It uses claim-based evaluation and natural language inference to check correctness.

**How it works:**
```
Ground Truth: "The encoder is composed of a stack of N = 6 identical layers"

Generated Answer: "The Transformer encoder consists of 6 identical
                  stacked layers, each containing self-attention
                  and feed-forward sub-layers."

RAGAS evaluates:
  ✅ "6 identical layers" → matches ground truth
  ✅ "self-attention sub-layers" → correct detail (bonus)
  ✅ "feed-forward sub-layers" → correct detail (bonus)

FactualCorrectness: HIGH (answer is accurate and adds relevant detail)

Bad answer: "The encoder uses 8 layers"
  ❌ "8 layers" contradicts ground truth "N = 6"
FactualCorrectness: LOW
```

**What low score means:** The LLM is producing factually incorrect answers. Fix: use retrieved context more strictly, use a higher-quality LLM, improve ground truth quality.

---

## ⚙️ How it works — Full Pipeline

### Phase 1: Build the RAG System (same as Giskard companion project)

```
Two arXiv PDFs downloaded
      │ pdfminer.six text extraction
      │ Clean and join text
      ▼
RecursiveCharacterTextSplitter(chunk_size=2048, chunk_overlap=512)
      │ Creates overlapping chunks
      ▼
CohereEmbeddings("embed-english-v3.0")
      │ 1024-dim vectors per chunk
      ▼
ChromaDB(/content/chroma_db)
      │ Persistent vector store
      ▼
LangChain LCEL chain:
retrieval | prompt | ChatCohere("command-r-plus-08-2024") | StrOutputParser
```

### Phase 2: Build the Evaluation Dataset

```
For each (query, ground_truth) pair:
      │
      ├─ Step 1: Retrieve context
      │         vectordb.similarity_search(query)
      │         Returns: top-4 most similar chunks
      │
      ├─ Step 2: Generate answer
      │         chain.invoke(query)
      │         Returns: LLM answer string
      │
      └─ Step 3: Build dataset row
                {
                  "question":    query,
                  "contexts":    [chunk1, chunk2, chunk3, chunk4],
                  "answer":      llm_generated_answer,
                  "ground_truth": human_reference_answer
                }
      │
      ▼
HuggingFace Dataset.from_list(dataset)
(RAGAS requires this specific format)
```

### Phase 3: RAGAS Evaluation

```
HuggingFace Dataset
      │
      ▼ ragas.evaluate(dataset, metrics, llm=evaluator_llm)
      │
      ├── LLMContextRecall(evaluator_llm=GPT-4o-mini)
      │     For each row:
      │     Ground truth → atomic claims
      │     Each claim → check if in contexts
      │     Score = supported/total
      │
      ├── Faithfulness(evaluator_llm=GPT-4o-mini)
      │     For each row:
      │     Answer → atomic claims
      │     Each claim → check if supported by contexts
      │     Score = supported/total
      │
      └── FactualCorrectness(evaluator_llm=GPT-4o-mini)
            For each row:
            Answer claims vs ground_truth claims
            NLI-based entailment checking
            Score = F1 of matched claims
      │
      ▼
result.to_pandas() → DataFrame
      │
Display:
│ question │ contexts │ answer │ ground_truth │ LLMContextRecall │ Faithfulness │ FactualCorrectness │
```

---

## 🗺️ Flowcharts

### Complete System Architecture

```
╔══════════════════════════════════════════════════════════════════════╗
║          RAGAS RAG Evaluation — Full System Architecture              ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  ┌──────────────────────────────────────────────────────────────┐   ║
║  │              PHASE 1 — RAG SYSTEM (Cohere)                    │   ║
║  │                                                               │   ║
║  │  arXiv PDFs → pdfminer → Chunks(2048,512) → ChromaDB         │   ║
║  │  CohereEmbeddings(embed-english-v3.0) → 1024-dim vectors     │   ║
║  │                                                               │   ║
║  │  User Question                                                │   ║
║  │       │                                                       │   ║
║  │       ▼ RunnableParallel                                      │   ║
║  │  [ChromaDB retriever] + [RunnablePassthrough]                 │   ║
║  │       │                                                       │   ║
║  │       ▼ ChatPromptTemplate                                    │   ║
║  │  "Answer using context: {context}. Question: {question}"      │   ║
║  │       │                                                       │   ║
║  │       ▼ ChatCohere(command-r-plus-08-2024)                    │   ║
║  │       │                                                       │   ║
║  │       ▼ StrOutputParser → answer string                       │   ║
║  └──────────────────────────────────────────────────────────────┘   ║
║                          │                                           ║
║  ┌───────────────────────▼──────────────────────────────────────┐   ║
║  │              PHASE 2 — DATASET CONSTRUCTION                   │   ║
║  │                                                               │   ║
║  │  For each (query, ground_truth):                              │   ║
║  │    contexts = vectordb.similarity_search(query)               │   ║
║  │    answer   = chain.invoke(query)                             │   ║
║  │                                                               │   ║
║  │  → HuggingFace Dataset with 4 fields per row:                │   ║
║  │    question | contexts | answer | ground_truth               │   ║
║  └──────────────────────────────────────────────────────────────┘   ║
║                          │                                           ║
║  ┌───────────────────────▼──────────────────────────────────────┐   ║
║  │              PHASE 3 — RAGAS EVALUATION (OpenAI)              │   ║
║  │                                                               │   ║
║  │  evaluator_llm = LangchainLLMWrapper(ChatOpenAI(gpt-4o-mini)) │   ║
║  │                                                               │   ║
║  │  ┌─────────────────┐ ┌───────────────┐ ┌──────────────────┐ │   ║
║  │  │LLMContextRecall │ │ Faithfulness  │ │FactualCorrectness│ │   ║
║  │  │                 │ │               │ │                  │ │   ║
║  │  │"Did retrieval   │ │"Is answer     │ │"Is answer        │ │   ║
║  │  │ find all info?" │ │ grounded in   │ │ factually        │ │   ║
║  │  │                 │ │ context?"     │ │ correct?"        │ │   ║
║  │  │Needs:           │ │Needs:         │ │Needs:            │ │   ║
║  │  │ contexts        │ │ answer        │ │ answer           │ │   ║
║  │  │ ground_truth    │ │ contexts      │ │ ground_truth     │ │   ║
║  │  └────────┬────────┘ └───────┬───────┘ └────────┬─────────┘ │   ║
║  │           └─────────────┬────┘──────────────────┘            │   ║
║  │                         │                                     │   ║
║  │              result.to_pandas()                               │   ║
║  │                         │                                     │   ║
║  │  ┌──────────────────────▼──────────────────────────────────┐ │   ║
║  │  │ DataFrame:                                               │ │   ║
║  │  │ question│contexts│answer│ground_truth│recall│faith│fact  │ │   ║
║  │  │ YOLO?  │[c1,c2..]│..  │57.9% mAP   │ 0.95 │1.00 │0.90  │ │   ║
║  │  │ Layers?│[c1,c2..]│..  │N=6 layers  │ 1.00 │1.00 │0.95  │ │   ║
║  │  └─────────────────────────────────────────────────────────┘ │   ║
║  └──────────────────────────────────────────────────────────────┘   ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

### RAGAS Dataset — What Each Field Feeds

```
  Dataset Row:
  ┌────────────────────────────────────────────────────────────┐
  │  question:    "What is YOLO's score on VOC 2012?"          │
  │  contexts:    ["YOLO achieves 57.9% mAP on...",           │
  │               "On VOC 2012 test set, YOLO...",            │
  │               "Comparison of detection methods...",        │
  │               "Real-time detection benchmarks..."]         │
  │  answer:      "YOLO achieves 57.9% mAP on VOC 2012..."    │
  │  ground_truth:"On the VOC 2012 test set, YOLO scores      │
  │                57.9% mAP."                                 │
  └────────────────────────────────────────────────────────────┘
         │              │              │              │
         │              ▼              ▼              ▼
         │    LLMContextRecall   Faithfulness  FactualCorrectness
         │    uses:              uses:         uses:
         │    contexts ✅        answer ✅     answer ✅
         │    ground_truth ✅    contexts ✅   ground_truth ✅
         │    question ❌        question ❌   question ❌
         │
         └── All metrics receive question for context,
             but primary inputs vary per metric
```

---

### LLMContextRecall — Step-by-Step Internals

```
  Inputs:
    ground_truth = "On the VOC 2012 test set, YOLO scores 57.9% mAP."
    contexts     = [chunk1, chunk2, chunk3, chunk4]

  Step 1: GPT-4o-mini decomposes ground truth into atomic claims
  ┌────────────────────────────────────────────────────────────┐
  │  Atomic claims extracted from ground truth:                │
  │  [1] "The test set is VOC 2012"                            │
  │  [2] "YOLO achieves 57.9% mAP on this test set"           │
  └────────────────────────────────────────────────────────────┘

  Step 2: For each claim, GPT-4o-mini checks all 4 context chunks
  ┌────────────────────────────────────────────────────────────┐
  │  Claim [1] "The test set is VOC 2012"                      │
  │    chunk1: "...VOC 2012 dataset for evaluation..." → ✅    │
  │    (found — stop checking remaining chunks)                │
  │                                                            │
  │  Claim [2] "YOLO achieves 57.9% mAP"                      │
  │    chunk1: mentions VOC but not 57.9% → ❌               │
  │    chunk2: "YOLO: 57.9% mAP on VOC 2012..." → ✅         │
  └────────────────────────────────────────────────────────────┘

  Step 3: Calculate score
  ┌────────────────────────────────────────────────────────────┐
  │  Supported: 2/2 = 1.0                                      │
  │  LLMContextRecall = 1.0 ← retrieval found everything       │
  └────────────────────────────────────────────────────────────┘

  If score was LOW:
  ┌────────────────────────────────────────────────────────────┐
  │  Claim [2] not found in ANY of 4 retrieved chunks          │
  │  LLMContextRecall = 0.5 ← retriever missed this chunk      │
  │  Fix: increase k, improve embeddings, reduce chunk_size    │
  └────────────────────────────────────────────────────────────┘
```

---

### Faithfulness — Step-by-Step Internals

```
  Inputs:
    answer   = "YOLO achieves 57.9% mAP on VOC 2012 and is the fastest
                object detector in the world."
    contexts = [chunk1, chunk2, chunk3, chunk4]

  Step 1: GPT-4o-mini extracts all claims from the answer
  ┌────────────────────────────────────────────────────────────┐
  │  Claims extracted:                                         │
  │  [1] "YOLO achieves 57.9% mAP on VOC 2012"               │
  │  [2] "YOLO is the fastest object detector in the world"   │
  └────────────────────────────────────────────────────────────┘

  Step 2: Each claim verified against all context chunks
  ┌────────────────────────────────────────────────────────────┐
  │  Claim [1]: chunks contain "57.9% mAP on VOC 2012" → ✅  │
  │  Claim [2]: no chunk says "fastest in the world" → ❌     │
  │             (hallucination — not grounded in context)      │
  └────────────────────────────────────────────────────────────┘

  Step 3: Calculate score
  ┌────────────────────────────────────────────────────────────┐
  │  Supported: 1/2 = 0.5                                      │
  │  Faithfulness = 0.5 ← LLM hallucinated claim [2]          │
  └────────────────────────────────────────────────────────────┘

  Fix: Add to prompt — "Only answer from the provided context.
       Do not include any information not present in the context."
```

---

### FactualCorrectness — Claim F1 Scoring

```
  Ground Truth: "The encoder is composed of a stack of N = 6 identical layers"
  Answer:       "The Transformer encoder uses 6 identical stacked layers"

  Step 1: Extract claims from BOTH answer and ground truth
  ┌─────────────────────────────────────────────────────────────┐
  │  Ground Truth Claims:  │  Answer Claims:                    │
  │  [1] "encoder uses 6   │  [1] "encoder uses 6 layers"      │
  │       identical layers"│  [2] "layers are stacked"          │
  │  [2] "layers are in    │                                    │
  │       a stack"         │                                    │
  └─────────────────────────────────────────────────────────────┘

  Step 2: NLI (Natural Language Inference) checks entailment
  ┌─────────────────────────────────────────────────────────────┐
  │  TP (True Positives):                                       │
  │    Answer claim [1] entailed by ground truth → ✅           │
  │    Answer claim [2] entailed by ground truth → ✅           │
  │                                                             │
  │  FP (False Positives): Answer claims NOT in ground truth: 0 │
  │  FN (False Negatives): Ground truth claims NOT in answer: 0 │
  │                                                             │
  │  Precision = TP/(TP+FP) = 2/2 = 1.0                        │
  │  Recall    = TP/(TP+FN) = 2/2 = 1.0                        │
  │  F1        = 2*(1.0*1.0)/(1.0+1.0) = 1.0                   │
  │  FactualCorrectness = 1.0 ✅                                │
  └─────────────────────────────────────────────────────────────┘

  Bad answer example: "The encoder uses 8 identical layers"
  ┌─────────────────────────────────────────────────────────────┐
  │  Answer claim "8 layers" contradicts "N=6"                 │
  │  TP=0, FP=1, FN=2                                           │
  │  FactualCorrectness ≈ 0.0 ❌                                │
  └─────────────────────────────────────────────────────────────┘
```

---

### Two LLMs — Different Roles in the Pipeline

```
  ┌─────────────────────────────────────────────────────────────┐
  │                  TWO LLMs — DIFFERENT JOBS                   │
  │                                                               │
  │  LLM 1: Cohere command-r-plus-08-2024                        │
  │  ──────────────────────────────────────────────────────────  │
  │  Role:    RAG GENERATOR (the system being tested)            │
  │  Task:    Receive context + question → generate answer       │
  │  When:    During chain.invoke() for each test question       │
  │  Cost:    ~$0.001 per question (Cohere pricing)              │
  │  API Key: COHERE_API_KEY                                     │
  │                                                               │
  │  LLM 2: OpenAI gpt-4o-mini                                   │
  │  ──────────────────────────────────────────────────────────  │
  │  Role:    RAGAS EVALUATOR JUDGE (scores the generator)       │
  │  Task:    Decompose claims, check entailment, score quality  │
  │  When:    During ragas.evaluate() for each metric            │
  │  Cost:    ~$0.003 per question per metric                    │
  │  API Key: OPENAI_API_KEY                                     │
  │                                                               │
  │  Why separate LLMs?                                           │
  │  Using the same LLM as both generator AND judge creates       │
  │  self-evaluation bias — the model tends to score its own     │
  │  outputs higher. A different, independent judge LLM          │
  │  gives more objective, unbiased scores.                      │
  └─────────────────────────────────────────────────────────────┘
```

---

### Full Data Flow — End to End

```
  Sample Queries (2 questions):
  ┌──────────────────────────────────────────────────────────────┐
  │  Q1: "What is the score of YOLO on VOC 2012 test set?"       │
  │  Q2: "How many layers does the Encoder of Transformer have?" │
  └──────────────────────────────────────────────────────────────┘
                    │
  For each (query, ground_truth):
                    │
                    ▼
  ┌─────────────────────────────────────────────┐
  │  vectordb.similarity_search(query)           │
  │  → [chunk1, chunk2, chunk3, chunk4]          │
  │  (top-4 most similar chunks from ChromaDB)   │
  └──────────────────────────────────────────────┘
                    │
                    ▼
  ┌─────────────────────────────────────────────┐
  │  chain.invoke(query)                         │
  │  → Retrieves context + generates answer      │
  │  → Returns answer string                     │
  └──────────────────────────────────────────────┘
                    │
                    ▼
  dataset = [
    {
      "question":    "What is YOLO's score on VOC 2012?",
      "contexts":    ["chunk1 text...", "chunk2 text...", ...],
      "answer":      "YOLO achieves 57.9% mAP...",
      "ground_truth":"On the VOC 2012 test set, YOLO scores 57.9%"
    },
    {
      "question":    "How many Transformer encoder layers?",
      "contexts":    [...],
      "answer":      "The encoder consists of N=6 layers...",
      "ground_truth":"The encoder is composed of N=6 identical layers"
    }
  ]
                    │
                    ▼
  HuggingFace Dataset.from_list(dataset)
                    │
                    ▼
  ragas.evaluate(dataset, metrics=[...], llm=evaluator_llm)
                    │
                    ▼
  result.to_pandas():
  ┌─────────────────────────────────────────────────────────────┐
  │ question │ answer │ ground_truth│LLMContextRecall│Faithfulness│FactualCorrectness │
  │ YOLO?    │ ...   │ 57.9% mAP  │     0.95       │   1.00     │      0.90         │
  │ Layers?  │ ...   │ N=6 layers │     1.00       │   1.00     │      0.95         │
  └─────────────────────────────────────────────────────────────┘
```

---

## 📋 The Evaluation Dataset Structure

RAGAS requires a very specific dataset format — a HuggingFace `Dataset` object with exactly these four fields:

| Field | Type | Required by | Description |
|---|---|---|---|
| `question` | `str` | All metrics | The question asked to the RAG system |
| `contexts` | `list[str]` | LLMContextRecall, Faithfulness | Retrieved document chunks |
| `answer` | `str` | Faithfulness, FactualCorrectness | LLM-generated answer |
| `ground_truth` | `str` | LLMContextRecall, FactualCorrectness | Human reference answer |

```python
# Required structure
dataset_row = {
    "question":    "What is YOLO?",                           # str
    "contexts":    ["chunk text 1", "chunk text 2", ...],     # list[str]
    "answer":      "YOLO is a real-time detection system...", # str
    "ground_truth":"YOLO (You Only Look Once) is..."          # str
}
```

> ⚠️ **Critical:** Missing any of these fields causes RAGAS to raise a `ValueError`. Different metrics require different fields — see the table above.

---

## 📁 Project Structure

```
ragas-rag-evaluation/
│
├── Evaluating_RAG_pipeline_with_RAGAs.ipynb  # Main Colab notebook
├── requirements.txt                           # All Python dependencies
└── README.md                                  # This file

[Auto-generated at runtime:]
├── /content/1706.03762v7.pdf   # Transformers paper (auto-downloaded)
├── /content/1506.02640v5.pdf   # YOLO paper (auto-downloaded)
└── /content/chroma_db/         # ChromaDB persistent vector store
```

---

## 🛠️ Tech Stack & Tools

| Tool / Library | Version | Purpose |
|---|---|---|
| **LangChain** | ≥ 0.2.0 | LCEL chain — retrieval, prompt, parsing |
| **langchain-cohere** | ≥ 0.1.0 | Cohere LLM + embedding integration |
| **langchain-community** | ≥ 0.2.0 | ChromaDB integration |
| **langchain-openai** | ≥ 0.1.0 | OpenAI LLM for RAGAS judge |
| **langchain-text-splitters** | ≥ 0.2.0 | RecursiveCharacterTextSplitter |
| **Cohere** | command-r-plus-08-2024 | RAG generation LLM |
| **Cohere Embeddings** | embed-english-v3.0 | 1024-dim chunk + query embeddings |
| **ChromaDB** | ≥ 0.5.0 | Persistent local vector database |
| **pdfminer.six** | ≥ 20221105 | PDF text extraction |
| **RAGAS** | ≥ 0.2.0 | RAG evaluation framework (3 metrics) |
| **datasets** | ≥ 2.0.0 | HuggingFace Dataset format for RAGAS |
| **OpenAI** | gpt-4o-mini | RAGAS evaluator judge LLM |
| **pandas** | ≥ 2.0.0 | Results DataFrame display |
| **pydantic** | ≥ 2.0.0 | Data validation |
| **Python** | 3.10+ | Runtime |

---

### Why RAGAS?

RAGAS (Retrieval-Augmented Generation Assessment) is the most widely adopted, dedicated framework for evaluating RAG pipelines:

| Feature | RAGAS | DeepEval | Manual | LLMContextRecall |
|---|---|---|---|---|
| RAG-specific metrics | ✅ 10+ | ⚠️ Some | ❌ | Built-in to RAGAS |
| No ground truth needed (some) | ✅ | ❌ | ❌ | ❌ (needs GT) |
| HuggingFace integration | ✅ Native | ❌ | ❌ | ✅ |
| Per-question DataFrame | ✅ | ✅ | ❌ | ✅ |
| Component-level attribution | ✅ | ❌ | ❌ | ✅ |
| Open source | ✅ | ✅ | ✅ | ✅ |
| Testset generation | ✅ | ❌ | ❌ | ✅ |

### Why `command-r-plus-08-2024`?

Cohere's `command-r-plus` series is specifically **optimized for RAG tasks**:
- Trained with Retrieval-Augmented Generation as a primary use case
- Better at following context constraints than general models
- Reduced hallucination when context is provided
- Supports grounded generation (can cite which part of context it used)

### Why `LangchainLLMWrapper`?

RAGAS has its own LLM interface. To use LangChain LLMs (like `ChatOpenAI`) as the RAGAS evaluator, they must be wrapped:

```python
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI

open_ai_llm = ChatOpenAI(model="gpt-4o-mini")
evaluator_llm = LangchainLLMWrapper(open_ai_llm)  # ← required adapter
```

Without this wrapper, RAGAS cannot call LangChain LLMs and will raise a `TypeError`.

---

## 🔍 Component Deep Dive

### 1. Building the Evaluation Dataset

```python
dataset = []

for query, reference in zip(sample_queries, expected_responses):
    # Step 1: Retrieve context (separate from chain — gives raw chunks)
    relevant_docs = vectordb.similarity_search(query)

    # Step 2: Generate answer using the full RAG chain
    response = chain.invoke(query)

    # Step 3: Build the dataset row with all 4 RAGAS fields
    dataset.append({
        "question":    query,
        "contexts":    [doc.page_content for doc in relevant_docs],  # list of strings
        "answer":      response,
        "ground_truth": reference
    })
```

**Why call `similarity_search` AND `chain.invoke` separately?**
- `chain.invoke(query)` triggers the full LCEL chain (retrieval + prompt + LLM + parsing) — it generates the answer BUT doesn't expose the raw retrieved chunks
- `vectordb.similarity_search(query)` retrieves the raw chunks as `Document` objects, which we extract the `page_content` from for RAGAS's `contexts` field
- Both calls are needed to populate all 4 RAGAS fields

---

### 2. Ground Truth Quality

```python
expected_responses = [
    "On the VOC 2012 test set, YOLO scores 57.9% mAP.",           # Q1
    "The encoder is composed of a stack of N = 6 identical layers", # Q2
]
```

**Why these are "one-liner" ground truths:**
> *"While an LLM might produce a bigger response, our need is to identify that the response by LLM does not exclude the actual answer"*

RAGAS's FactualCorrectness checks whether the LLM's answer **contains the key factual claim** from the ground truth — not whether it matches it word for word. A one-liner ground truth works as a factual anchor.

---

### 3. HuggingFace Dataset Format

```python
from datasets import Dataset

evaluation_dataset = Dataset.from_list(dataset)
# Creates a structured HuggingFace dataset from the list of dicts
# RAGAS's evaluate() function requires this exact format

print(evaluation_dataset)
# Dataset({
#     features: ['question', 'contexts', 'answer', 'ground_truth'],
#     num_rows: 2
# })
```

---

### 4. RAGAS Evaluation Call

```python
from ragas import evaluate
from ragas.metrics import LLMContextRecall, Faithfulness, FactualCorrectness
from ragas.llms import LangchainLLMWrapper

evaluator_llm = LangchainLLMWrapper(open_ai_llm)

result = evaluate(
    dataset=evaluation_dataset,     # HuggingFace Dataset (4 required fields)
    metrics=[
        LLMContextRecall(),         # retrieval quality metric
        Faithfulness(),             # hallucination detection metric
        FactualCorrectness()        # factual accuracy metric
    ],
    llm=evaluator_llm              # LangchainLLMWrapper(ChatOpenAI)
)

df = result.to_pandas()           # per-question scores as DataFrame
```

**What `evaluate()` does internally:**
1. For each dataset row and each metric, it calls the evaluator LLM with a structured prompt
2. Parses the LLM's JSON response to extract scores and reasoning
3. Aggregates all scores into the result object
4. `to_pandas()` converts to a DataFrame with one row per dataset row

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10 or higher
- A [Cohere API key](https://dashboard.cohere.com/) (for RAG generation)
- An [OpenAI API key](https://platform.openai.com/api-keys) (for RAGAS evaluation)
- pip

### Step 1: Clone the repository
```bash
git clone https://github.com/your-username/ragas-rag-evaluation.git
cd ragas-rag-evaluation
```

### Step 2: Install dependencies
```bash
pip install -U langchain langchain-core langchain-community langchain-cohere \
               langchain-openai langchain-text-splitters cohere pydantic \
               ragas pdfminer.six chromadb
```

### Step 3: Set up API keys
```bash
echo "COHERE_API_KEY=your-cohere-key" > .env
echo "OPENAI_API_KEY=sk-your-openai-key" >> .env
```

Then in the notebook:
```python
from dotenv import load_dotenv
load_dotenv()
```

### Step 4: Run the notebook
```bash
jupyter notebook Evaluating_RAG_pipeline_with_RAGAs.ipynb
```

---

## ☁️ Running on Google Colab

### Step 1: Upload the notebook
[colab.research.google.com](https://colab.research.google.com) → File → Upload Notebook

### Step 2: Add BOTH API keys to Colab Secrets
1. Click 🔑 **Secrets** in the left sidebar
2. Secret 1: Name = `COHERE_KEY`, Value = your Cohere key
3. Secret 2: Name = `OpenAI`, Value = your OpenAI key
4. Toggle **Notebook access** ON for both

### Step 3: Install dependencies (first cell)
```python
!pip install -U langchain langchain-core langchain-community langchain-cohere \
               langchain-openai langchain-text-splitters cohere pydantic \
               ragas pdfminer.six chromadb
```

### Step 4: Run all cells
Runtime → Run all (`Ctrl+F9`)

> ⏱️ **Runtime estimate:**
> - PDF download + ChromaDB indexing: ~2–3 minutes
> - Dataset generation (2 questions × retrieval + generation): ~15 seconds
> - RAGAS evaluation (2 rows × 3 metrics): ~30–60 seconds
> - **Total: ~5 minutes**

---

## 🔑 API Keys Required

| Key | Where to Get | Free Tier | Used For |
|---|---|---|---|
| `COHERE_API_KEY` | [dashboard.cohere.com](https://dashboard.cohere.com) | 20 trial calls/month | Embeddings + RAG generation |
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com/api-keys) | $5 credit for new accounts | RAGAS evaluator judge |

---

## ⚙️ Configuration & Customization

### Add More Test Questions
```python
sample_queries = [
    "What is the score of YOLO on VOC 2012 test set?",
    "How many layers does the Encoder of Transformer is composed of?",
    "What is the attention mechanism formula in the Transformer?",
    "How does YOLO divide the input image?",
    "What is multi-head attention and how many heads are used?",
    "What optimizer did the Transformer paper use?",
]

expected_responses = [
    "On the VOC 2012 test set, YOLO scores 57.9% mAP.",
    "The encoder is composed of a stack of N = 6 identical layers",
    "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V",
    "YOLO divides the input image into an S × S grid",
    "Multi-head attention uses h = 8 parallel attention heads",
    "The Transformer used the Adam optimizer",
]
```

### Add All RAGAS Metrics
```python
from ragas.metrics import (
    LLMContextRecall,
    Faithfulness,
    FactualCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)

result = evaluate(
    dataset=evaluation_dataset,
    metrics=[
        LLMContextRecall(),     # retrieval recall
        Faithfulness(),         # anti-hallucination
        FactualCorrectness(),   # factual accuracy
        AnswerRelevancy(),      # is answer on-topic?
        ContextPrecision(),     # are retrieved chunks relevant?
    ],
    llm=evaluator_llm
)
```

### Visualize Results
```python
import matplotlib.pyplot as plt

df = result.to_pandas()
metrics = ['llm_context_recall', 'faithfulness', 'factual_correctness']

fig, ax = plt.subplots(figsize=(10, 5))
df[metrics].plot(kind='bar', ax=ax)
ax.set_xticklabels(df['question'].str[:40], rotation=45, ha='right')
ax.set_ylim(0, 1)
ax.set_title('RAGAS Evaluation Scores per Question')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('ragas_scores.png')
plt.show()

# Print average scores
print("\nAverage Scores:")
print(df[metrics].mean())
```

### Use Cohere as Evaluator (no OpenAI needed)
```python
from langchain_cohere import ChatCohere
from ragas.llms import LangchainLLMWrapper

# Use Cohere for BOTH generation and evaluation (single API key)
cohere_evaluator = LangchainLLMWrapper(
    ChatCohere(model="command-r-plus-08-2024")
)

result = evaluate(
    dataset=evaluation_dataset,
    metrics=[LLMContextRecall(), Faithfulness(), FactualCorrectness()],
    llm=cohere_evaluator  # ← Cohere as judge instead of OpenAI
)
```

---

## 📄 Sample Outputs

### RAG Chain Response
```
Query:    "What is the score of YOLO on VOC 2012 test set?"
Response: "According to the YOLO paper, on the VOC 2012 test set, YOLO
           achieves 57.9% mAP. This is compared to Fast R-CNN which
           achieves 70.0% mAP, showing that YOLO trades some accuracy
           for significantly faster inference speed."
```

### RAGAS Evaluation DataFrame
```python
display(df.head())

#                         question   llm_context_recall  faithfulness  factual_correctness
# 0  What is YOLO's score on ...              0.95          1.00              0.90
# 1  How many layers does ...                 1.00          1.00              0.95

# Average scores:
# llm_context_recall     0.975
# faithfulness           1.000
# factual_correctness    0.925
```

### Interpreting Results

| Score | LLMContextRecall | Faithfulness | FactualCorrectness |
|---|---|---|---|
| 0.9 – 1.0 | ✅ Excellent retrieval | ✅ No hallucination | ✅ Highly accurate |
| 0.7 – 0.9 | ⚠️ Most info retrieved | ⚠️ Minor hallucination | ⚠️ Mostly accurate |
| 0.5 – 0.7 | 🔴 Missing context | 🔴 Significant hallucination | 🔴 Some errors |
| < 0.5 | 🚨 Retrieval broken | 🚨 Major hallucination | 🚨 Factually wrong |

---

## ⚠️ Limitations

### 1. Only 2 Test Questions — Statistically Meaningless
**What happens:** Two data points cannot represent the full performance of a RAG system. A score of 1.0 on 2 questions could mean perfect performance OR just lucky question selection. Standard benchmarks use 50–500+ questions.

---

### 2. Ground Truths Are One-Liner Phrases
**What happens:** The expected responses are minimal one-liners ("57.9% mAP", "N=6 identical layers"). These are sufficient for FactualCorrectness anchoring but don't capture the full expected answer quality — detail, completeness, or explanation depth.

---

### 3. Both API Keys Required — Cohere + OpenAI
**What happens:** The project uses Cohere for the RAG system and OpenAI for RAGAS evaluation. Users must have and pay for two different API providers. The Cohere trial key limit (20 calls/month) may be exhausted.

---

### 4. ChromaDB Lost on Colab Session Restart
**What happens:** All indexed PDF chunks are stored in `/content/chroma_db/` which is ephemeral. Every new Colab session must re-download and re-index the PDFs — making 2 × N embedding API calls (N = number of chunks per paper, ≈30–50 per paper).

---

### 5. `similarity_search` and `chain.invoke` Both Query the Same DB — Double Retrieval
**What happens:** For each question, `vectordb.similarity_search(query)` is called explicitly to get raw chunks for the `contexts` field, AND `chain.invoke(query)` internally calls the retriever again. This means 2 embedding API calls per question instead of 1.

---

### 6. Default Retriever Returns `k=4` Without Tuning
**What happens:** `vectordb.as_retriever()` with default `k=4` may not retrieve the most relevant chunk for specific factual questions like "What is YOLO's score on VOC 2012?" — the answer might be in chunk 5 or 6 based on the chunking strategy.

---

### 7. RAGAS Evaluation Cost Grows with Dataset Size
**What happens:** RAGAS calls the evaluator LLM (GPT-4o-mini) for each (metric, question) pair. With 3 metrics and 100 questions, that's 300 evaluator LLM calls — significant cost at scale.

---

### 8. No Mixed-Source Questions in Test Set
**What happens:** Both test questions happen to be about different papers (Q1: YOLO, Q2: Transformers). There are no cross-paper questions like "How does YOLO's speed compare to Transformer's complexity?" — which would test the system's ability to synthesize across documents.

---

### 9. No Visualization of RAGAS Results
**What happens:** Results are shown as a raw DataFrame with `display(df.head())`. There are no charts, heatmaps, or comparative visualizations to easily identify which metric is lowest or which questions score worst.

---

### 10. RAGAS `LLMContextRecall` Can Fail with Poor Ground Truths
**What happens:** If the ground truth is ambiguous or uses terminology not present in the retrieved chunks (e.g., "mAP" vs "mean average precision"), RAGAS's claim extraction may fail to verify the claim against the context, artificially lowering the score.

---

## 🔧 How Limitations Can Be Resolved

### Fix 1: Build a Larger Test Dataset with RAGAS TestsetGenerator
```python
from ragas.testset import TestsetGenerator
from langchain_community.document_loaders import PyPDFLoader

# Auto-generate questions + ground truths from your documents
loader = PyPDFLoader("/content/1706.03762v7.pdf")
documents = loader.load()

generator = TestsetGenerator.from_langchain(
    llm=ChatOpenAI(model="gpt-4o-mini"),
    embedding_model=OpenAIEmbeddings()
)

testset = generator.generate_with_langchain_docs(
    documents,
    test_size=20,           # generate 20 test cases automatically
    distributions={simple: 0.5, reasoning: 0.3, multi_context: 0.2}
)
```

---

### Fix 2: Persist ChromaDB to Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')

persist_directory = "/content/drive/MyDrive/ragas_chroma_db"
# ChromaDB now survives Colab session restarts
# Re-indexing only needed once — ever
```

---

### Fix 3: Avoid Double Retrieval — Extract Contexts from Chain
```python
# More efficient: run retrieval once, reuse for both contexts and generation
from langchain_core.runnables import RunnableLambda

def build_dataset_row(query, ground_truth):
    # Single retrieval call
    relevant_docs = vectordb.similarity_search(query, k=4)
    contexts = [doc.page_content for doc in relevant_docs]

    # Generate answer using pre-retrieved context (no second retrieval)
    formatted_prompt = prompt.format_messages(
        context="\n\n".join(contexts),
        question=query
    )
    answer = llm.invoke(formatted_prompt).content

    return {
        "question": query,
        "contexts": contexts,
        "answer": answer,
        "ground_truth": ground_truth
    }
```

---

### Fix 4: Use Cohere for RAGAS Evaluation (Single API Key)
```python
# Eliminate OpenAI dependency — use Cohere for everything
cohere_evaluator = LangchainLLMWrapper(
    ChatCohere(model="command-r-plus-08-2024")
)

result = evaluate(
    dataset=evaluation_dataset,
    metrics=[LLMContextRecall(), Faithfulness(), FactualCorrectness()],
    llm=cohere_evaluator
)
```

---

### Fix 5: Tune Retrieval for Factual Questions
```python
# Increase k to retrieve more candidates
retriever = vectordb.as_retriever(search_kwargs={"k": 8})

# Or use Maximum Marginal Relevance for diversity
retriever = vectordb.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 6, "fetch_k": 20}
)
```

---

### Fix 6: Add Full Visualization Dashboard
```python
import matplotlib.pyplot as plt
import seaborn as sns

df = result.to_pandas()
metrics = ['llm_context_recall', 'faithfulness', 'factual_correctness']

# Heatmap of all scores
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Per-question heatmap
scores_df = df[metrics].copy()
scores_df.index = [f"Q{i+1}" for i in range(len(df))]
sns.heatmap(scores_df.T, annot=True, fmt='.2f', cmap='RdYlGn',
            vmin=0, vmax=1, ax=ax1)
ax1.set_title('RAGAS Scores per Question')

# Average scores bar chart
df[metrics].mean().plot(kind='bar', ax=ax2, color=['#2ecc71', '#3498db', '#e74c3c'])
ax2.set_ylim(0, 1)
ax2.set_title('Average RAGAS Scores')
ax2.axhline(y=0.7, color='orange', linestyle='--', label='Acceptable threshold')
ax2.legend()

plt.tight_layout()
plt.savefig('ragas_evaluation.png', dpi=150)
plt.show()
```

---

### Fix 7: Add Cost Estimation Before Running
```python
# Estimate RAGAS evaluation cost before running
n_questions = len(dataset)
n_metrics = 3
avg_tokens_per_eval = 500  # approximate tokens per metric call

total_calls = n_questions * n_metrics
total_tokens = total_calls * avg_tokens_per_eval
estimated_cost = (total_tokens / 1_000_000) * 0.15  # gpt-4o-mini input price

print(f"Questions: {n_questions}")
print(f"Metrics: {n_metrics}")
print(f"Total LLM calls: {total_calls}")
print(f"Estimated cost: ${estimated_cost:.4f}")
```

---

## 📚 Key Concepts for Beginners

### What is RAGAS?
**RAGAS (Retrieval-Augmented Generation Assessment)** is an open-source framework specifically designed to evaluate RAG pipelines. It provides metrics that measure different components of the RAG system — retrieval quality, answer faithfulness, and factual correctness — using an LLM as the judge.

### What is LLM-as-Judge?
In LLM-as-Judge evaluation, a capable LLM (like GPT-4o-mini) acts as an automated evaluator. Instead of human reviewers reading and scoring each answer, the judge LLM reads the question, context, answer, and ground truth — then assigns a numeric score with reasoning. This enables fast, scalable, consistent evaluation.

### What is Context Recall vs Precision?
- **Recall** — "Did we find all the relevant information?" (completeness)
- **Precision** — "Was everything we retrieved actually relevant?" (quality)
- `LLMContextRecall` measures recall: were all ground truth claims covered by the retrieved chunks?
- Missing from this project but also important: `ContextPrecision` measures precision: were the retrieved chunks actually useful?

### What is Natural Language Inference (NLI)?
NLI is the task of determining whether one text **entails** (logically implies), **contradicts**, or is **neutral toward** another text. RAGAS uses NLI-style reasoning in `FactualCorrectness` to check whether the claims in an answer are consistent with the claims in the ground truth.

### What is `Dataset.from_list()`?
RAGAS requires data in HuggingFace's `Dataset` format — a structured, typed dataset object optimized for ML pipelines. `Dataset.from_list(list_of_dicts)` converts a standard Python list of dictionaries into this format. RAGAS's `evaluate()` function validates the field names and types before running.

### What does `LangchainLLMWrapper` do?
RAGAS has its own internal LLM interface. `LangchainLLMWrapper` is an adapter that makes a LangChain LLM (like `ChatOpenAI`) compatible with RAGAS's internal interface — without it, RAGAS cannot call LangChain LLMs and raises a type error.

### Why use a Separate Evaluator LLM?
Using the same LLM (Cohere) for both generation and evaluation creates **self-evaluation bias** — the model tends to rate its own outputs more favorably. Using an independent judge (OpenAI GPT-4o-mini) gives more objective, unbiased scores.

---

## ⚖️ RAGAS vs Other Evaluation Frameworks

| Feature | RAGAS | DeepEval | Giskard | Manual |
|---|---|---|---|---|
| RAG-specific metrics | ✅ Best | ⚠️ Some | ❌ | ❌ |
| Context recall/precision | ✅ Native | ❌ | ❌ | ❌ |
| Faithfulness | ✅ Native | ✅ | ⚠️ | ❌ |
| Factual correctness | ✅ Native | ✅ | ❌ | ❌ |
| Prompt injection testing | ❌ | ❌ | ✅ | ❌ |
| Safety scanning | ❌ | ❌ | ✅ | ❌ |
| HuggingFace integration | ✅ | ❌ | ❌ | ❌ |
| Testset auto-generation | ✅ | ❌ | ❌ | ❌ |
| Custom metrics (GEval) | ❌ | ✅ | ❌ | ✅ |
| HTML safety report | ❌ | ❌ | ✅ | ❌ |

**Best practice:** Use RAGAS + DeepEval + Giskard together:
- RAGAS for RAG-specific quality metrics (this project)
- DeepEval for custom quality dimensions (coherence, tone via GEval)
- Giskard for security and safety scanning

---

## 🎯 Real-World Use Cases

| Use Case | Why RAGAS is Critical | Key Metrics |
|---|---|---|
| 📚 Research paper assistant | Must cite correct facts and figures | FactualCorrectness, Faithfulness |
| 🏥 Medical knowledge base | Cannot hallucinate drug dosages or diagnoses | Faithfulness (0.95+), FactualCorrectness |
| ⚖️ Legal document Q&A | Answers must be grounded in the actual document | Faithfulness, LLMContextRecall |
| 🏢 Enterprise knowledge base | Retrieved chunks should be relevant | LLMContextRecall, ContextPrecision |
| 🎓 Educational tutoring | Answers must be pedagogically accurate | FactualCorrectness |
| 💰 Financial advisory RAG | Cannot fabricate investment data | FactualCorrectness (0.99+) |

---

## 🚀 What to Build Next

### Level 1 — More Questions
```python
# Build a 20-question evaluation set covering both papers
sample_queries = [...20 diverse questions...]
```

### Level 2 — Auto-Generate Test Set
```python
from ragas.testset import TestsetGenerator
testset = generator.generate_with_langchain_docs(documents, test_size=50)
```

### Level 3 — Add All RAGAS Metrics
```python
metrics = [LLMContextRecall(), Faithfulness(), FactualCorrectness(),
           AnswerRelevancy(), ContextPrecision()]
```

### Level 4 — Visualize & Compare
```python
# Compare command-r-08-2024 vs command-r-plus-08-2024
# Plot side-by-side RAGAS scores for both models
```

### Level 5 — Combine RAGAS + Giskard
```python
# Complete evaluation pipeline:
# RAGAS → quality metrics
# Giskard → safety & security
# DeepEval → custom quality dimensions
```

---

## 🤝 Contributing

Ideas for extending this project:

- 📊 Add **visualization** — heatmaps and bar charts for RAGAS scores
- 🔢 Add more test questions (20–50) for statistical significance
- 🔄 Use **TestsetGenerator** to auto-generate questions from PDFs
- 📋 Add **ContextPrecision** and **AnswerRelevancy** metrics
- 🔀 Compare different **Cohere model versions** on the same test set
- 💾 Add **Google Drive persistence** for ChromaDB
- 🤖 Add **Giskard scan** alongside RAGAS for complete evaluation coverage
- 🌐 Build a **Gradio interface** to input custom questions and see RAGAS scores live

To contribute:
```bash
git checkout -b feature/add-ragas-visualization
git commit -m "Add matplotlib heatmap for per-question RAGAS scores"
git push origin feature/add-ragas-visualization
# Then open a Pull Request on GitHub
```

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- [RAGAS](https://docs.ragas.io/) — for the RAG evaluation framework
- [LangChain](https://www.langchain.com/) — for the LCEL chain framework
- [Cohere](https://cohere.com/) — for `command-r-plus-08-2024` and `embed-english-v3.0`
- [OpenAI](https://openai.com/) — for `gpt-4o-mini` used as the RAGAS evaluator
- [ChromaDB](https://www.trychroma.com/) — for the embedded vector database
- [HuggingFace](https://huggingface.co/) — for the `datasets` library used by RAGAS
- [Vaswani et al.](https://arxiv.org/abs/1706.03762) — "Attention Is All You Need"
- [Redmon et al.](https://arxiv.org/abs/1506.02640) — "You Only Look Once"

---

*Built with ❤️ using LangChain, Cohere, ChromaDB, and RAGAS*
