# Assignment 5 verification

The initial checks below were performed on the complete offline package in a Linux aarch64 Docker container using CPU inference. The GitHub repository stores the trained adapters; its Docker build downloads and caches the same pinned public base model. Repository-specific build and integration checks are recorded separately in `reports/repository_validation.json`.

- Docker image built successfully from the delivered Dockerfile.
- Uvicorn started and served real HTTP requests.
- `/llm/health`, `/docs`, and `/openapi.json` returned HTTP 200.
- Both `/generate_with_llm` and `/generate_with_rl` returned HTTP 200 with generated model output.
- Inference succeeded with Docker networking disabled, using the packaged GPT-2 base and adapters.
- Localhost port mapping at `127.0.0.1:8005` also served documentation and inference successfully.
- Zero or excessive generation length, a blank prompt, and a negative seed were rejected with HTTP 422.
- Switching adapters and returning to the starting adapter preserved its seeded result.
- API-selected RL logits exactly matched a directly loaded saved RL checkpoint on two prompts (maximum absolute difference 0).
- All four numerical/reward tests passed, including EOS masking and sampled-action likelihood replay.
- Packaged adapter hashes match the weights used by the tested container.

## Held-out results

| Linux Docker CPU, 32 prompts | Starting policy | RL policy |
| --- | ---: | ---: |
| Complete format passes | 0/32 | 28/32 |
| Format pass rate | 0.0% | 87.5% |
| Mean reward | 0.3250 | 0.9375 |

The format is a single-line response starting with `Sure, ` and containing at least three alphabetic words. These scores measure syntax, not factual accuracy. The model does not always satisfy the format, especially on inputs outside the small training distribution. Both successful and unsuccessful responses are preserved in the JSON reports.

The Apple MPS comparison produced 27/32 passes after RL; its separate report is included. Neither evaluation was used to choose a checkpoint. The final 100-step RL checkpoint was fixed before either final evaluation.

See `assignment5/reports/deployment_validation.json` for actual HTTP response bodies and runtime versions, and `assignment5/reports/evaluation.json` for every CPU evaluation response.

## Repository integration checks

All 17 unit and regression tests passed. Both `Dockerfile.assignment5` and the root `Dockerfile` built successfully, and both images served real HTTP inference with external networking disabled. The combined application also passed existing root, bigram generation, and embedding requests; classifier and image-generation routes remained present. The model adapter hashes match those in the verified offline package. See `reports/repository_validation.json` for the actual responses and software versions.

No CourseWorks submission was performed.
