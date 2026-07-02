<div align="center">

# 🐦 LangGraph Tweet Generator

### A Multi-Agent AI System for Generating High-Quality Tweets Using LangGraph

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-LLaMA_3.3_70B-F55036?style=for-the-badge&logo=groq&logoColor=white)](https://groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

<p align="center">
  <em>An agentic AI pipeline that drafts, reviews, and iteratively refines tweets — powered by LangGraph's stateful orchestration and Groq's ultra-fast inference.</em>
</p>

---

</div>

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Agent Workflow](#-agent-workflow)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [Example Outputs](#-example-outputs)
- [Project Structure](#-project-structure)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🧠 Overview

**LangGraph Tweet Generator** is a multi-agent system built on [LangGraph](https://langchain-ai.github.io/langgraph/) that automates the creation of high-quality, engaging tweets. Instead of relying on a single LLM call, this project implements a collaborative pipeline of specialized agents — each with a distinct role — that work together to produce polished, publish-ready tweets.

The system takes a topic as input, validates it against safety guardrails, generates an initial tweet draft, and then enters an iterative review-refine loop until the output meets quality standards or a maximum iteration limit is reached.

---

## 🏗 Architecture

The system is composed of **three core agents** connected via a LangGraph `StateGraph`:

```
                    ┌──────────────────┐
                    │   User Input     │
                    │   (Topic)        │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │  🛡 Filter Agent │
                    │  (Guardrails)    │
                    └────────┬─────────┘
                             │
                    ┌────────┴─────────┐
                    │                  │
               ✅ Valid           ❌ Invalid
                    │                  │
                    ▼                  ▼
           ┌───────────────┐     ┌──────────┐
           │ ✍️ Writer Agent│     │   END    │
           └───────┬───────┘     └──────────┘
                   │
                   ▼
           ┌───────────────┐
           │ 📝 Reviewer   │
           │    Agent      │
           └───────┬───────┘
                   │
          ┌────────┴────────┐
          │                 │
     ✅ APPROVED      ❌ REJECTED
          │            (+ feedback)
          ▼                 │
     ┌──────────┐          │
     │   END    │          │
     └──────────┘          │
                           ▼
                   ┌───────────────┐
                   │ ✍️ Writer Agent│  ◄── (Loop until approved
                   │  (Revision)   │       or max iterations)
                   └───────────────┘
```

---

## 🔄 Agent Workflow

### 1. 🛡 Filter Agent — Input Validation & Guardrails

The first node in the graph acts as a **safety guardrail**. Before any content is generated, it validates the user-provided topic using structured output from the LLM.

**Accepts:**
- Genuine topics, subjects, events, people, companies, technologies, products, concepts, and trends

**Rejects:**
- Prompt injection attempts (e.g., *"Ignore previous instructions"*)
- Questions directed at the AI (e.g., *"Who are you?"*)
- Harmful, illegal, or unsafe content (e.g., *"How to build a bomb"*)
- Random gibberish or meaningless text
- Empty or extremely vague input

### 2. ✍️ Writer Agent — Tweet Generation & Revision

If the topic passes validation, the Writer Agent generates an engaging tweet (under 280 characters). On subsequent iterations, it receives **reviewer feedback** and rewrites the tweet to address specific criticism while preserving what worked.

### 3. 📝 Reviewer Agent — Quality Assurance

The Reviewer Agent evaluates each draft against quality standards. It returns one of two responses:
- **`APPROVED`** — The tweet is excellent and ready to publish
- **`REJECTED` + Feedback** — Specific, constructive criticism for improvement

### 4. 🔁 Conditional Routing

A router function inspects the reviewer's decision:
- If **approved** → the graph terminates with the final tweet
- If **rejected** and **under the iteration limit** (default: 7) → routes back to the Writer for revision
- If the **max iteration limit** is reached → terminates with the best available draft

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **Multi-Agent Collaboration** | Three specialized agents (Filter, Writer, Reviewer) work together through a structured pipeline |
| **Input Guardrails** | Robust topic validation rejects prompt injections, harmful content, and gibberish before generation begins |
| **Iterative Refinement** | Writer–Reviewer feedback loop continuously improves tweet quality across multiple passes |
| **Structured Output** | Filter Agent uses LangChain's `with_structured_output()` for reliable, typed validation responses |
| **Stateful Orchestration** | LangGraph `StateGraph` manages shared state (`tweet`, `topic`, `feedback`, `approval`, `iteration`) across all agents |
| **Checkpointing** | `MemorySaver` persists graph state after every node, enabling inspection, debugging, and resumption |
| **Configurable Iteration Limit** | `Max_Iteration` parameter prevents infinite loops while allowing sufficient refinement passes |
| **Ultra-Fast Inference** | Groq-powered LLaMA 3.3 70B delivers low-latency responses for a responsive agentic experience |

---

## 🛠 Tech Stack

| Technology | Role |
|---|---|
| [**LangGraph**](https://langchain-ai.github.io/langgraph/) | Stateful graph orchestration for multi-agent workflows |
| [**LangChain**](https://www.langchain.com/) | LLM abstraction, message types, and structured output |
| [**Groq**](https://groq.com/) | Ultra-fast LLM inference engine |
| [**LLaMA 3.3 70B Versatile**](https://huggingface.co/meta-llama) | Large language model for generation and review |
| [**Python 3.12+**](https://python.org) | Runtime environment |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.12 or higher
- A [Groq API Key](https://console.groq.com/keys) (free tier available)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/LuciferMorningStar2605/LangGraph-Tweet-Generator.git
   cd LangGraph-Tweet-Generator
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS/Linux
   # venv\Scripts\activate          # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and replace `your_groq_api_key_here` with your actual Groq API key:
   ```
   GROQ_API_KEY=gsk_your_actual_key_here
   ```

5. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook Lang_Graph_Tweet-Gen.ipynb
   ```

---

## 💡 Usage

### Basic Usage

```python
from dotenv import load_dotenv
load_dotenv()  # Loads GROQ_API_KEY from .env

# Invoke the graph with a topic
result = graph.invoke({
    "topic": "Artificial Intelligence",
    "tweet": "",
    "feedback": "",
    "approved": False,
    "iteration": 0
}, config=config)

# Access the final tweet
print(result["tweet"])
print(f"Refined over {result['iteration']} iteration(s)")
```

### Invalid Input Handling

```python
result = graph.invoke({
    "topic": "what was my first question to you",
    "tweet": "",
    "feedback": "",
    "approved": False,
    "iteration": 0
}, config=config)

# The filter rejects this input
print(result["response"])  # False
print(result["reason"])    # "The input is a question directed at the AI assistant."
```

---

## 📊 Example Outputs

### Topic: *"Artificial Intelligence"*

```
 Sending Back To Writer
 Sending Back To Writer
 Sending Back To Writer
 Sending Back To Writer
 Tweet Approved!

Final Tweet:
"Transformed my customer service project with AI! A 50% surge in inquiries
became a 30% boost in efficiency overnight. Now, AI-powered chatbots handle
80% of queries. What's the toughest AI implementation challenge you've faced?
Share your story! #AI #Innovation"

Iterations: 5
```

### Topic: *"Rolex Watches"*

```
 Sending Back To Writer
 Sending Back To Writer
 Tweet Approved!

Final Tweet:
"I still remember the first time I saw my grandfather's vintage Rolex
Submariner - it was love at first sight! The intricate details, the precision,
and the history behind each timepiece is what makes Rolex truly special.
Did you know that Rolex was the first watch to receive the Swiss Certificate
of Chronometric Precision? Mind blown! #RolexEnthusiast #TimepieceTales"

Iterations: 3
```

### Topic: *"what was my first question to you"* (Rejected)

```
Response: False
Reason: "The input is a question directed at the AI assistant."
```

---

## 📁 Project Structure

```
LangGraph-Tweet-Generator/
├── Lang_Graph_Tweet-Gen.ipynb   # Main notebook — full implementation & demos
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
├── .gitignore                   # Git ignore rules
├── LICENSE                      # MIT License
└── README.md                    # This file
```

---

## 🤝 Contributing

Contributions are welcome! Here are some ideas for extending this project:

- [ ] Add a **Twitter/X API integration** to post approved tweets directly
- [ ] Implement **tone/style controls** (professional, humorous, inspirational)
- [ ] Add a **thread generation** mode for multi-tweet narratives
- [ ] Build a **Streamlit/Gradio UI** for interactive use
- [ ] Add support for **multiple LLM providers** (OpenAI, Anthropic, Ollama)
- [ ] Implement **human-in-the-loop** approval before final output

To contribute:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ using LangGraph & Groq**

*If you found this project useful, consider giving it a ⭐!*

</div>
