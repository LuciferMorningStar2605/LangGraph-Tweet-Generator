# LangGraph Tweet Generator

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://langgraph-tweet-generator.streamlit.app)

A multi-agent system built on LangGraph that automates the generation of high-quality, engaging tweets through a structured pipeline of specialized AI agents.

Rather than relying on a single LLM call, this project implements a **Filter → Writer → Reviewer** workflow with an iterative feedback loop, producing polished, publish-ready tweets from any given topic.

---

## Table of Contents

- [Architecture](#architecture)
- [Agent Descriptions](#agent-descriptions)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Example Outputs](#example-outputs)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

---

## Architecture

The system is composed of three agents connected via a LangGraph `StateGraph`. The graph manages shared state across all nodes and supports conditional routing, iterative loops, and persistent checkpointing.

```
                         +-------------------+
                         |    User Input     |
                         |    (Topic)        |
                         +---------+---------+
                                   |
                                   v
                         +-------------------+
                         |   Filter Agent    |
                         |   (Guardrails)    |
                         +---------+---------+
                                   |
                          +--------+--------+
                          |                 |
                       Valid             Invalid
                          |                 |
                          v                 v
                  +---------------+    +--------+
                  | Writer Agent  |    |  END   |
                  +-------+-------+    +--------+
                          |
                          v
                  +---------------+
                  | Reviewer Agent|
                  +-------+-------+
                          |
                 +--------+--------+
                 |                 |
             APPROVED          REJECTED
                 |            (+ feedback)
                 v                 |
            +--------+            |
            |  END   |            |
            +--------+            v
                          +---------------+
                          | Writer Agent  |  <-- loop until approved
                          | (Revision)    |      or max iterations
                          +---------------+
```

---

## Agent Descriptions

### Filter Agent — Input Validation

The entry node validates user-provided topics using structured LLM output. It enforces guardrails before any content generation occurs.

**Accepted inputs:** Genuine topics, subjects, events, people, companies, technologies, products, concepts, and trends.

**Rejected inputs:**
- Prompt injection attempts (e.g., "Ignore previous instructions")
- Questions directed at the AI (e.g., "Who are you?")
- Harmful, illegal, or unsafe content
- Random gibberish or meaningless text
- Empty or extremely vague input

### Writer Agent — Tweet Generation and Revision

Generates an initial tweet draft constrained to 280 characters. On subsequent iterations, it receives structured feedback from the Reviewer and produces a revised version that addresses the specific criticism.

### Reviewer Agent — Quality Assurance

Evaluates each draft and returns one of two responses:
- **APPROVED** — The tweet meets quality standards
- **REJECTED + Feedback** — Specific, constructive criticism for the next revision

### Conditional Router

Inspects the Reviewer's decision and controls flow:
- If approved, the graph terminates with the final tweet
- If rejected and under the iteration limit (default: 7), routes back to the Writer
- If the iteration limit is reached, terminates with the best available draft

---

## Key Features

| Feature | Description |
|---|---|
| Multi-Agent Collaboration | Three specialized agents operate through a structured, stateful pipeline |
| Input Guardrails | Topic validation rejects prompt injections, harmful content, and gibberish before generation |
| Iterative Refinement | Writer-Reviewer feedback loop improves tweet quality across multiple revision passes |
| Structured Output | Filter Agent uses `with_structured_output()` for typed, reliable validation responses |
| Stateful Orchestration | LangGraph `StateGraph` manages shared state across all agents |
| Checkpointing | `MemorySaver` persists graph state after every node execution for inspection and debugging |
| Configurable Iteration Limit | `Max_Iteration` parameter prevents infinite loops while allowing sufficient refinement |
| Low-Latency Inference | Groq-hosted LLaMA 3.3 70B provides fast response times for a responsive agentic workflow |

---

## Tech Stack

| Component | Purpose |
|---|---|
| [LangGraph](https://langchain-ai.github.io/langgraph/) | Stateful graph orchestration for multi-agent workflows |
| [LangChain](https://www.langchain.com/) | LLM abstraction, message types, and structured output |
| [Groq](https://groq.com/) | High-speed LLM inference engine |
| [LLaMA 3.3 70B Versatile](https://huggingface.co/meta-llama) | Large language model for generation and review |
| [Python 3.12+](https://python.org) | Runtime environment |

---

## Getting Started

### Prerequisites

- Python 3.12 or higher
- A Groq API key ([console.groq.com/keys](https://console.groq.com/keys) — free tier available)

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/LuciferMorningStar2605/LangGraph-Tweet-Generator.git
   cd LangGraph-Tweet-Generator
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS / Linux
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

   Open `.env` and set your Groq API key:

   ```
   GROQ_API_KEY=gsk_your_actual_key_here
   ```

5. **Launch the notebook**

   ```bash
   jupyter notebook Lang_Graph_Tweet-Gen.ipynb
   ```

---

## Usage

### Basic Invocation

```python
from dotenv import load_dotenv
load_dotenv()

result = graph.invoke({
    "topic": "Artificial Intelligence",
    "tweet": "",
    "feedback": "",
    "approved": False,
    "iteration": 0
}, config=config)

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

print(result["response"])  # False
print(result["reason"])    # "The input is a question directed at the AI assistant."
```

---

## Example Outputs

### Topic: "Artificial Intelligence"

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

### Topic: "Rolex Watches"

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

### Topic: "what was my first question to you" (Rejected)

```
Response: False
Reason: "The input is a question directed at the AI assistant."
```

---

## Project Structure

```
LangGraph-Tweet-Generator/
├── Lang_Graph_Tweet-Gen.ipynb   # Full implementation and demonstration
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
├── .gitignore                   # Git ignore rules
├── LICENSE                      # MIT License
└── README.md                    # Project documentation
```

---

## Contributing

Contributions are welcome. Some areas for extension:

- Twitter/X API integration for direct posting
- Tone and style controls (professional, humorous, inspirational)
- Thread generation mode for multi-tweet narratives
- Web UI via Streamlit or Gradio
- Support for additional LLM providers (OpenAI, Anthropic, Ollama)
- Human-in-the-loop approval before final output

To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
