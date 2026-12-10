"""The LLM layer of RQ1's fourth attempt: prompt, generation backends, policy, GRPO and SFT loops.

The RL core (tables, guard, env, rewards, objective) lives in leaguetst.rl4;
this package talks to it only through leaguetst.rl4.interfaces and the small
protocols in trainer.py. torch, transformers, peft and vllm are imported
lazily, so the prompt and parser work without them.
"""
