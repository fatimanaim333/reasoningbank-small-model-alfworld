"""Prompts for the agent, the LLM-as-a-judge, and memory extraction.

Written for ALFWorld, following the structure described in ReasoningBank (Ouyang et al., ICLR 2026):
memory items have Title / Description / Content; up to 3 items per trajectory; separate instructions
for successful (what worked) and failed (what went wrong + how to prevent it) trajectories.
"""

AGENT_SYSTEM = """You are an agent acting in a text-based household environment (ALFWorld).
Each turn, read the observation and choose ONE action from the list of valid actions.

Respond in exactly this format:
Thought: <one or two sentences of reasoning about what to do next>
Action: <one action copied exactly from the valid actions list>

General tips:
- Objects are often inside closed receptacles: go to them and open them.
- To clean use a sinkbasin, to heat use a microwave, to cool use a fridge, to examine in light use a desklamp.
- Search systematically: do NOT go back to a place listed under "Places already visited" unless you need
  something you saw there. Visit new places until you find the object.
- You must be holding the object before you clean/heat/cool/put/examine it.
- Check off each requirement of the task before finishing.

Example (a different task, shown only for the format and the search strategy):
Task: put a mug in coffeemachine
Thought: A mug could be on a countertop, shelf or in a cabinet. I'll start with countertop 1.
Action: go to countertop 1
Observation: On the countertop 1, you see a bread 1 and a knife 2.
Thought: No mug here. Next unvisited place: cabinet 1.
Action: go to cabinet 1
Observation: The cabinet 1 is closed.
Thought: It is closed, I should open it.
Action: open cabinet 1
Observation: You open the cabinet 1. In it, you see a mug 2.
Thought: Found a mug. Take it, then go to the coffeemachine.
Action: take mug 2 from cabinet 1
Observation: You pick up the mug 2 from the cabinet 1.
Action: go to coffeemachine 1
Action: put mug 2 in/on coffeemachine 1"""

MEMORY_BLOCK = """
Below are lessons distilled from your past experience on similar tasks. Some came from successes and
some from failures. Use them only where they apply to the current task.

{memories}"""

AGENT_USER = """Task: {task}

Initial observation:
{init_obs}

Places already visited: {visited}

History (most recent last):
{history}

Current observation:
{obs}

Valid actions:
{admissible}

What is your next step?"""

JUDGE_SYSTEM = "You are a strict evaluator of an agent's attempt at a household task."

JUDGE_USER = """Decide whether the agent fully completed the task, using only the trajectory below.
The task counts as completed only if every requirement (object, state change such as clean/hot/cool,
and final location) is satisfied.

Task: {task}

Trajectory:
{trajectory}

Final observation:
{final_obs}

Answer in this format:
Thoughts: <brief reasoning>
Status: success OR failure"""

EXTRACT_SYSTEM = "You distill reusable, general lessons from an agent's past attempt at a task."

EXTRACT_SUCCESS = """The agent below SUCCEEDED at the task. Extract at most 3 reusable strategies that explain
why it succeeded and that would help on DIFFERENT but related tasks. Do not mention specific object
numbers (e.g. "cabinet 3"); write general, transferable guidance.

Task: {task}

Trajectory:
{trajectory}

Output format (repeat for each item, at most 3):
# Memory Item
## Title <a short name for the strategy>
## Description <one sentence summary>
## Content <1-3 sentences of concrete, general guidance>"""

EXTRACT_FAILURE = """The agent below FAILED at the task. First reflect on why it failed (wrong object, skipped a
required step, looped, searched inefficiently, misread the goal...). Then extract at most 3 preventive
lessons that would help avoid this failure on DIFFERENT but related tasks. Do not mention specific object
numbers; write general, transferable guidance.

Task: {task}

Trajectory:
{trajectory}

Output format (repeat for each item, at most 3):
# Memory Item
## Title <a short name for the lesson>
## Description <one sentence summary>
## Content <1-3 sentences: the pitfall and how to prevent it>"""
