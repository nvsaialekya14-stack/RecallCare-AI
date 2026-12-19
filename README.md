# 🧠 RecallCare AI

### Intelligent Customer Support with Persistent AI Memory

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![AI](https://img.shields.io/badge/Artificial_Intelligence-7C3AED?style=for-the-badge)
![LangChain](https://img.shields.io/badge/LangChain-009688?style=for-the-badge)
![Hindsight](https://img.shields.io/badge/Hindsight-Persistent_Memory-blueviolet?style=for-the-badge)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite)
![Groq](https://img.shields.io/badge/Groq-LLM-orange?style=for-the-badge)

---

## 📌 Project Overview

RecallCare AI is an intelligent customer support platform designed to deliver personalized, context-aware, and memory-driven customer service.

Unlike traditional chatbots that treat every conversation as a new interaction, RecallCare AI uses Hindsight persistent memory to remember previous customer interactions, preferences, complaints, and support history.

The platform combines Artificial Intelligence, Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), and persistent memory to provide relevant and personalized customer support.

## 🎯 Problem Statement

Traditional customer support systems face several challenges:

- Customers repeatedly explain the same issues.
- Chatbots forget previous conversations.
- Support responses lack personalization.
- Customer service teams spend time reviewing historical records.
- AI-generated responses may lack relevant business context.

RecallCare AI addresses these challenges by integrating persistent memory with intelligent knowledge retrieval.

## 💡 Proposed Solution

RecallCare AI provides a unified customer support platform that retrieves relevant business information, remembers previous interactions, and generates context-aware responses.

The system is designed to improve customer experience and reduce repetitive support interactions.

## 🚀 Key Features

- 🧠 Persistent AI memory using Hindsight
- 💬 Intelligent customer support chatbot
- 📚 Retrieval-Augmented Generation (RAG)
- 🔍 Semantic knowledge retrieval
- 👤 Personalized customer interactions
- 🔄 Cross-session memory recall
- 🎛️ Memory ON/OFF comparison
- 🤖 General AI and customer support modes
- 📊 Admin analytics dashboard
- 🎫 Customer support ticket management
- 🔐 User authentication
- 🕒 Customer conversation history
- 🌐 Interactive and responsive web interface

## 🧠 Hindsight Memory Integration

Hindsight enables RecallCare AI to retain and retrieve relevant information across customer interactions.

### Retain

Stores useful information from customer conversations, including previous issues, preferences, and support context.

### Recall

Retrieves relevant historical memories when a customer starts a new conversation.

### Reflect

Uses stored information to reason about customer needs and generate more context-aware responses.

## 🏗️ System Architecture

```mermaid
flowchart TD
    
## 🏗️ System Architecture

```mermaid
flowchart TD
    A([👤 Customer]) --> B[RecallCare AI Web Interface]
    B --> C[User Authentication]
    C --> D[Customer Query]
    D --> E[Flask Backend]
    E --> F{AI Agent Orchestrator}

    F --> G[Hindsight Memory Engine]
    F --> H[RAG Knowledge Engine]

    subgraph MEMORY["🧠 Persistent Memory System"]
        G --> I[Recall Previous Interactions]
        I --> J[Customer History and Preferences]
        J --> K[Relevant Memory Context]
    end

    subgraph RAG["📚 Retrieval-Augmented Generation"]
        H --> L[Query Embedding]
        L --> M[(ChromaDB Vector Database)]
        M --> N[Semantic Search]
        N --> O[Relevant Knowledge Context]
    end

    K --> P[Context Fusion]
    O --> P
    D --> P

    P --> Q[LLM - Groq / Gemini]
    Q --> R[Context-Aware Response]
    R --> S[Personalized Customer Support]
    S --> T([Customer Receives Response])

    R --> U[Hindsight Retain]
    U --> V[(Persistent Customer Memory)]
    V -. Future Conversations .-> G

    classDef entry fill:#0891b2,stroke:#22d3ee,color:#fff
    classDef backend fill:#1e293b,stroke:#64748b,color:#fff
    classDef memory fill:#6d28d9,stroke:#a78bfa,color:#fff
    classDef rag fill:#1d4ed8,stroke:#60a5fa,color:#fff
    classDef ai fill:#be185d,stroke:#f472b6,color:#fff
    classDef output fill:#047857,stroke:#34d399,color:#fff

    class A,B,T entry
    class C,D,E,F backend
    class G,I,J,K,U,V memory
    class H,L,M,N,O rag
    class P,Q ai
    class R,S output
```


## ⚙️ How It Works

1. The customer submits a query.
2. The Flask backend processes the request.
3. Hindsight retrieves relevant customer memories.
4. The RAG pipeline retrieves relevant knowledge.
5. Retrieved information is combined into a contextual prompt.
6. The LLM generates a personalized response.
7. The response is displayed to the customer.
8. Useful interaction details are retained for future conversations.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Flask | Backend web framework |
| HTML5 | Web page structure |
| CSS3 | User interface styling |
| JavaScript | Interactive frontend |
| Hindsight | Persistent AI memory |
| LangChain | RAG and AI orchestration |
| ChromaDB | Vector database |
| Groq / Gemini | LLM response generation |
| SQLite | Application database |
| GitHub | Version control |

## 📸 Project Screenshots

### Landing Page

<img width="959" height="443" alt="Screenshot 2026-12-18 193245" src="https://github.com/user-attachments/assets/48c1758a-5a52-4967-a4b1-b27f836e0a7b" />

### Customer Support Dashboard

<img width="959" height="439" alt="Screenshot 2026-12-18 193640" src="https://github.com/user-attachments/assets/5aa761bc-8a4d-41c6-976b-22ffb88ddf13" />

### AI Chatbot

<img width="959" height="443" alt="Screenshot 2026-12-17 165152" src="https://github.com/user-attachments/assets/6a4a3f80-f432-476b-8b19-23db94bdb7d0" />

### Hindsight Memory Visualization

<img width="959" height="438" alt="Screenshot 2026-12-17 165516" src="https://github.com/user-attachments/assets/c55bb761-a193-4eb7-8ad7-f0766560ac12" />

### Admin Dashboard

<img width="959" height="437" alt="Screenshot 2026-12-18 194127" src="https://github.com/user-attachments/assets/bd581d86-dc25-476e-8882-a3627b23d68a" />

### Help Centre

<img width="959" height="440" alt="Screenshot 2026-12-18 194234" src="https://github.com/user-attachments/assets/0b9b44b4-cf4e-4097-b6e4-282197cf66bc" />

## 🔄 Memory ON vs Memory OFF

| Memory OFF | Memory ON |
|---|---|
| Limited historical context | Persistent customer context |
| Repeated explanations | Relevant past issues recalled |
| Generic responses | Personalized responses |
| Session-based interactions | Cross-session interactions |

## 🌍 Real-World Example

### First Conversation

Customer:

> My order #1024 was damaged during delivery.

RecallCare AI:

> I can help you with the damaged order and guide you through the replacement process.

### Second Conversation

Customer:

> What about my previous complaint?

RecallCare AI retrieves relevant stored context and can respond:

> Your previous complaint was regarding damaged order #1024. Let me help you check the available replacement information.

This demonstrates the intended benefit of persistent memory.

## 📂 Project Structure

```text
RecallCare-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── templates/
├── static/
├── screenshots/
├── knowledge_base/
└── services/
```

## 💻 Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/nvsaialekya14-stack/RecallCare-AI.git
cd RecallCare-AI
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the environment

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure environment variables

Create a `.env` file and configure the API credentials required by your implementation.

Example:

```env
GROQ_API_KEY=your_api_key
GEMINI_API_KEY=your_api_key
HINDSIGHT_API_KEY=your_api_key
SECRET_KEY=your_secret_key
```


### Step 6: Run the application

```bash
python app.py
```

Open the application URL displayed in the terminal.

## 🔒 Security and Privacy

- Environment-based API credential management
- User authentication
- Controlled access to administrative features
- Responsible handling of customer memories
- Protection of sensitive customer information

## 🏢 Applications

- E-commerce customer support
- Banking and financial support
- IT helpdesk systems
- Educational support platforms
- SaaS customer service
- Enterprise support automation

## ✨ Project Innovation

RecallCare AI goes beyond traditional chatbot functionality by combining persistent memory with retrieval-augmented generation.

Its primary contribution is enabling customer support interactions that can use relevant historical context instead of treating every conversation as an isolated request.

## 📈 Expected Impact

- Reduced repetitive customer queries
- Improved customer experience
- More personalized support
- Better continuity across conversations
- Reduced manual support workload
- Improved knowledge accessibility

## 🔮 Future Scope

- Multilingual customer support
- Voice-based AI assistance
- WhatsApp integration
- Advanced customer sentiment analysis
- Automated ticket prioritization
- CRM integration
- Multi-agent support workflows

## 🏆 Hackathon

Developed for HackWithHyderabad 4.0.

**Domain:** Operations and Support

**Project:** RecallCare AI

**Team Name:** STARS

**Team Members:** Venkata sai Alekya Nerella , Sk.Shafrin , Sk.Tehaseen Banu , Vankeswaram Revathi , Suda Sowmya, Kundana Sai Vejandla 

## 🎥 Project Demonstration

- Demo Video: https://youtu.be/ma8p8zXtRFk?si=LVLBkcG3ivV05eSN
- Technical Article: https://dev.to/alekya14/how-failed-fixes-became-hindsight-memories-20ad 
- LinkedIn Post: https://lnkd.in/p/dD5QuuRw
- Hindsight : https://github.com/vectorize-io/hindsight
- Documentation : https://hindsight.vectorize.io/

## 🔗 GitHub Repository

https://github.com/nvsaialekya14-stack/RecallCare-AI

## 🙏 Acknowledgements

- Hindsight
- Groq
- LangChain
- ChromaDB
- Flask
- HackWithHyderabad organizers

---

### RecallCare AI — Support That Remembers.

⭐ If you find this project useful, consider starring the repository.
