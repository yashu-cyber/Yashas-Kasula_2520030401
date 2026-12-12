# Experiment 11: LLM Generation & Sampling Strategies

## Objective
The objective of this experiment is to explore, implement, and analyze different decoding/sampling strategies for Large Language Models (LLMs) using the Hugging Face library and a lightweight instruct-tuned model (**Qwen2.5-0.5B-Instruct**). 

## Understanding Sampling & Decoding
When generating text, an LLM outputs probability distributions over its vocabulary for the next token. How we select the next token from this distribution is determined by the **decoding/sampling strategy**:

1. **Greedy Decoding**: Always selects the token with the absolute highest probability. It is deterministic, computationally efficient, but can lead to repetitive and monotonous outputs.
2. **Temperature Scaling**: Modulates the logits before calculating softmax probabilities. 
   - Low Temperature (e.g., `0.3`): Sharpens the distribution, leading to highly focused and deterministic outputs.
   - High Temperature (e.g., `1.2`): Flattens the distribution, injecting creativity, diversity, and randomness into the generation.
3. **Top-K Sampling**: Limits the generation pool to the top `K` most probable tokens. This prevents the model from choosing highly improbable 'gibberish' tokens.
4. **Top-P (Nucleus) Sampling**: Accumulates probabilities dynamically until the cumulative sum reaches `P` (e.g., `0.9`). Only tokens in this dynamic nucleus are considered, adjusting to the context's confidence.

## Project Layout
```
Week 11/
    app.py
    evalkit.py
    sweep.py
    review.py
    golden.json
    requirements.txt
    README.md
    sweep_raw.csv
    sweep_summary.csv
    pass_rate.png
    terminal_output.txt
    static/
        index.html
```

## Key Observations from Sweep
- **Greedy** and **Low Temperature (0.3)** strategies are highly factual and stable, yielding consistent, accurate answers.
- **High Temperature (1.2)** without constraints sometimes leads to rambling, tangential, or grammatically loose phrasing, decreasing accuracy.
- Combining **Temperature (1.2)** with **Top-K (10)** or **Top-P (0.9)** successfully constraints creativity, striking an optimal balance between variety and structure.