# Assignment 5

GPT-2 with LoRA, trained on [Nectar](https://huggingface.co/datasets/berkeley-nest/Nectar), then post-trained with REINFORCE.

The target format is `Sure, <answer>` on one line, with at least three alphabetic words.

## Run

From the repository root:

```bash
docker build -f Dockerfile.assignment5 -t assignment5 .
docker run --rm -p 127.0.0.1:8005:80 assignment5
```

Open http://127.0.0.1:8005/docs. Docker downloads the base model during the build. Both trained adapters are included.

- `/generate_with_llm`: starting model
- `/generate_with_rl`: model after RL

Example request:

```json
{"start_word": "What is reinforcement learning?", "length": 32, "seed": 42}
```

`length` is the maximum number of new tokens. The API returns the generated text and its format score.

## Training

The run used 256 training prompts, 100 RL updates, and four responses per prompt. LoRA rank was 8; the KL penalty was 0.01.

Reward: 0.6 for the exact prefix, 0.2 for one line, and 0.2 for at least three alphabetic words. A response starting with `Sure` but missing the exact prefix gets 0.3 prefix credit.

```bash
pip install -r assignment5/requirements.txt pytest
python -m scripts.train_llm cache
python -m scripts.train_llm rl --steps 100 --group-size 4 --max-new-tokens 32
python -m scripts.train_llm evaluate --eval-samples 32 --max-new-tokens 32
python -m pytest tests/test_llm_rl.py -q
```

## Results

On 32 held-out prompts in Linux Docker CPU inference:

| | Before RL | After RL |
| --- | ---: | ---: |
| Format passes | 0/32 | 28/32 |
| Mean reward | 0.3250 | 0.9375 |

These scores measure formatting, not answer accuracy. The model can still miss the format or give incorrect answers.

[Evaluation responses](reports/evaluation.json) · [Training log](reports/rl_training_history.json) · [Theory answers](Assignment5_Theory_Answers.pdf)
