# SPS Generative AI

## Assignment 5

GPT-2 post-training with REINFORCE. The target response starts with `Sure, ` and uses one line.

```bash
docker build -f Dockerfile.assignment5 -t assignment5 .
docker run --rm -p 127.0.0.1:8005:80 assignment5
```

Open http://127.0.0.1:8005/docs.

- `POST /generate_with_llm`: before RL
- `POST /generate_with_rl`: after RL

[Training and results](assignment5/README.md) · [Theory answers](assignment5/Assignment5_Theory_Answers.pdf)

## Earlier assignments

- [Assignment 4: image generation](assignment4/README.md)
- [Assignment 3: GAN](assignment3/README.md)
- [Assignment 2: theory answers](submission/theory_answers.txt)

To run the full API:

```bash
docker build -t sps-genai .
docker run --rm -p 127.0.0.1:8001:80 sps-genai
```
