# Lab 1: LLM agents with Hugging Face models

Course: Agentic AI and Multiagent Systems, University of Messina
Student(s): _your name(s)_

## How to run

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python check_setup.py
python -m pytest -q
python react_agent.py "How many kilometres can robot Atlas travel on a full battery?"
python evaluate.py
python smol_agent.py
```

## Results (Exercise 1.6)

Model used: _e.g. Qwen/Qwen2.5-1.5B-Instruct_   Device: _cpu / cuda / mps_   Speed: _tokens per second_

| Mode   | Accuracy | Avg. time (s) | Avg. tool calls |
|--------|----------|---------------|-----------------|
| Direct |          |               | 0               |
| Agent  |          |               |                 |

## Answers to the lab questions

1. The device that was used is the integrated graphics Intel Iris Xe 96EU with DP4A enabled. The computer generated on average around 15-16 tokens per seconds. By comparision, using CPU will only yield about 5-6 tokens per second with Qwen2.5-1.5B-Instruct.

2. With temperture 0, the model repeats the same answer in all 3 attemps while temperture 1 will have different answers. Because temperture controls the probability distribution of the next token, setting it to 0 ensures the model being deterministic, which an agent needs to achieve compare to other tasks like creative writing where temperture 1 is favored. For a small model with less reasoning capability, this is particularly important due to the already fragile generation process so we want to avoid adding additional randomness. 

3. The model answered wrongly about the battery of robot Atlas (100 Wh vs 1200 Wh) and this behaviour is called Model hallucination. It's very dangerous in an agent that takes action because it will lead to cascade failure. For example, a chatbot can make mistake but a human read the answer and can detect it. In contrast, an agent made a mistake like overestimate the max payload of Atlas thus sending it to carry a weight that it cannot in reality and accident happens because there is no safeguard to hold the agent back. 

4. We do not decode the whole output because we only care about the assistant's reply not the entire conversation. If you decode the whole output it will return also the system prompts, chat history, chat template and the question. This is a serious information leakage vulnerability where internal instructions, business rules, or other sensitive data is leaked out to the users or bad actors with malicious intents. 
