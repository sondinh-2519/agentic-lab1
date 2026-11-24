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

Model used: Qwen2.5-1.5B-Instruct. Device: iris xe gpu. Speed: 15 tokens per second

| Mode   | Accuracy | Avg. time (s) | Avg. tool calls |
|--------|----------|---------------|-----------------|
| Direct | 25%      | 0.4           | 0               |
| Agent  | 67%      | 19.1          | 2.7             |

## Answers to the lab questions

1. The device that was used is the integrated graphics Intel Iris Xe 96EU with DP4A enabled. The computer generated on average around 15-16 tokens per seconds. By comparision, using CPU will only yield about 5-6 tokens per second with Qwen2.5-1.5B-Instruct.

2. With temperture 0, the model repeats the same answer in all 3 attemps while temperture 1 will have different answers. Because temperture controls the probability distribution of the next token, setting it to 0 ensures the model being deterministic, which an agent needs to achieve compare to other tasks like creative writing where temperture 1 is favored. For a small model with less reasoning capability, this is particularly important due to the already fragile generation process so we want to avoid adding additional randomness. 

3. The model answered wrongly about the battery of robot Atlas (100 Wh vs 1200 Wh) and this behaviour is called Model hallucination. It's very dangerous in an agent that takes action because it will lead to cascade failure. For example, a chatbot can make mistake but a human read the answer and can detect it. In contrast, an agent made a mistake like overestimate the max payload of Atlas thus sending it to carry a weight that it cannot in reality and accident happens because there is no safeguard to hold the agent back. 

4. We do not decode the whole output because we only care about the assistant's reply not the entire conversation. If you decode the whole output it will return also the system prompts, chat history, chat template and the question. This is a serious information leakage vulnerability where internal instructions, business rules, or other sensitive data is leaked out to the users or bad actors with malicious intents. 

5. The model with direct answer has an accuracy of 25% while the agent increases to 67%. Both of them got right on question 7 and 10 while the agent got from 1 to 4 then 9 and 11 correct while the model cannot. Both also got wrong answer for question 5, 6 and 12. Intrestingly, the model got question 8 correct while the agent failed, so I've inspected the reasoning trace to see what went wrong. 

        "Thought: I need the distance between North and Campus.
        Action: get_distance
        Action Input: {"origin": "North", "destination": "Campus"}
        Observation: 4
        Thought: Now that I have the distance, I can calculate the driving time.
        Action: calculator
        Action Input: {"expression": "4 / 50 * 60"}
        Observation: 4.8
        Thought: I now know the final answer
        Final Answer: 4.8"

    First, it calls the get_distance function from tools.py and got the correct distance between North and Campus is 4km. However, it then hallucinate speed of the robot instead of calling get_robot to get the real speed. From that, it plug the wrong speed into the correct formula to calculate the time and output the wrong asnwer. This can be fix by adding system instruction that forbids the agent to assume and always use the tool to get everyt number. 

6. The agent on average is 47 times slower than direct answer but is due to the outlier of question 6 and question 9 where the agent took 57s and 71s to answer. After removing it, the agent is now 23 times slower than the model. The discrepency in time can be explained by the agent have to spent time reasoning and calling tools.  

7. In Question 5 ("Which robot has the largest maximum payload?"), the model called get_robot with an invalid argument by hallucinating a non-existent robot name:
        "Thought: I need to find out which robot has the largest maximum payload.
        Action: get_robot
        Action Input: {"name": "Luna"}
        Observation: Error: no robot called 'Luna'. Known robots: Atlas, Borea, Cirrus, Delta, Etna

    The tool caught the invalid name and returned an error observation containing the valid fleet list (Known robots: Atlas, Borea...). Instead of terminating the program, the ReAct loop fed this error message back into the model's context as an Observation. In the subsequent step, the model acknowledged the error and corrected itself by calling get_robot with valid names from the list.

8. The max_steps acts as a safety guardrail for the agent to not getting stuck in an infinite loop. Without it, the agent can repeatedly calling the same tool over and over again or alternate back and forth between 2 tools without getting to the final answer steps. Adjusting the value to 2 in config.py leads to the execution time of the agent decreased to on average 8.4s but the accuracy also drops to 50%. This can be explained that the agent now has less headrooms for the agent to recover from errors or even reach the final answer like on question 9 that it needs at least 8 steps while now it only has 2 so it cannot output an answer. 