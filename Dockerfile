# Use an official Python runtime as a parent image
FROM python:3.12-slim-bookworm

# The installer requires curl (and certificates) to download the release archive
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates

# Download the latest installer
ADD https://astral.sh/uv/install.sh /uv-installer.sh

# Run the installer then remove it
RUN sh /uv-installer.sh && rm /uv-installer.sh

# Ensure the installed binary is on the `PATH`
ENV PATH="/root/.local/bin/:$PATH"

# Set the working directory
WORKDIR /code

ENV HF_HOME=/code/hf-cache \
    HF_HUB_DISABLE_XET=1 \
    LLM_LOCAL_FILES_ONLY=1 \
    LLM_DEVICE=cpu

# Copy the pyproject.toml and uv.lock files
COPY pyproject.toml uv.lock /code/

# Install dependencies using uv
RUN uv sync --frozen --no-dev --no-cache

# Copy the application code
COPY ./app /code/app
COPY ./models /code/models
COPY ./scripts /code/scripts
COPY ./assignment5 /code/assignment5

# Cache the pinned GPT-2 weights once; new LLM endpoints work offline at runtime.
RUN /code/.venv/bin/python -m scripts.train_llm cache

# Command to run the application
CMD ["/code/.venv/bin/fastapi", "run", "app/main.py", "--port", "80"]
