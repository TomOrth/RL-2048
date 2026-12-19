# RL-2048

Can reinforcement learning help a language model play 2048 after it learns to imitate recorded moves? We trained Qwen3-1.7B with supervised fine-tuning (SFT), then tested two forms of Group Relative Policy Optimization (GRPO).

[Live GRPO model](https://huggingface.co/tomorth212/qwen3-1.7b-2048-grpo-live) · [SFT model](https://huggingface.co/tomorth212/qwen3-1.7b-2048-sft) · [Training commands](experiments/README.md) · [Local web app](#start-the-app)

## Results across 100 games

SFT more than doubled the average score. Live GRPO had the highest average and reached a 512 tile in 11 games. No checkpoint reached a 1024 or 2048 tile. The game awards points for every merge, so the score can exceed 2048 without a 2048 tile.

| Qwen3-1.7B checkpoint | Mean score | Median score | Mean moves | Games reaching 512 |
| --- | ---: | ---: | ---: | ---: |
| Base | 1,163.84 | 1,106 | 126.35 | 0 |
| SFT | 2,461.76 | 2,418 | 217.68 | 4 |
| Fixed-reward GRPO | 2,546.00 | 2,352 | 221.94 | 7 |
| Live GRPO | 2,748.96 | 2,504 | 235.98 | 11 |

**How much did live GRPO help?** It scored higher than fixed-reward GRPO on 50 seeds, lower on 37, and tied on 13. The mean gain was 203 points. The paired 95% bootstrap interval ranged from −99 to +506 points, so the evidence for an improvement remains inconclusive.

All four checkpoints played the same 100 development seeds. We reused these seeds during model selection. We evaluated the base and SFT models with MLX and the GRPO models with Transformers on Apple Silicon. The runtime change makes it harder to isolate the effect of GRPO relative to SFT.

## How the model learned

### 1. Imitate recorded moves

We trained a rank-16 LoRA adapter on 10,000 decisions from 5,402 games in [Yeth's 2048 dataset](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset). We split the data by game and checked each move against the Python game engine. Training took about 65 minutes on Apple Silicon.

On 100 validation boards, the model's agreement with recorded moves rose from 32% to 52%. We merged the adapter into Qwen3-1.7B to create the starting point for GRPO.

[Generate training plots](experiments/README.md#training-plots-and-publication-exports) · [Dataset license](experiments/sft/dataset-LICENSE.txt)

### 2. Estimate the value of each move

For each legal move on 32 training boards, we played out eight games using the frozen SFT model after the first move. We averaged the points earned to estimate the value of each move. We then trained a new LoRA adapter for 500 optimizer steps using this fixed [reward table](docs/grpo-training.md).

```text
move reward = estimated points / 1164 + 0.10 × corner
```

The corner bonus applied when a largest tile occupied any corner after the slide and before the random tile appeared. An illegal move or malformed answer earned −1. The divisor 1,164 came from the median difference between action values that passed the [calibration check](docs/grpo-reward-design.md).

### 3. Learn from live games

We continued training the same adapter on one NVIDIA A40 for about 7.5 hours. The model played eight trajectories from the same starting board per update. We subtracted the group's mean reward from each trajectory's reward to determine which moves to reinforce.

```text
trajectory reward = points gained / 1164
                  + 0.50 × fraction of moves with a largest tile in a corner
                  + 0.80 × average fraction of empty cells
```

Both board features used the position after each slide and before the next tile appeared. Some trajectories started from earlier games. Only points earned after the starting position counted.

Over 64 updates, the model played 512 trajectories and made 71,771 moves. It encountered 70,311 distinct decision boards. None contained a tile larger than 512, so the model had little opportunity to learn late-game play.

## Try the trained model

The [published checkpoint and Python example](https://huggingface.co/tomorth212/qwen3-1.7b-2048-grpo-live#use-the-standalone-model) include the merged weights, prompt template, and inference helper. You can load the model without a separate adapter.

For evaluation, the engine supplies the current board and legal directions. With thinking disabled, the model scores each complete legal JSON answer, such as `{"direction":"left"}`, including the end token. The evaluator picks the answer with the highest summed log probability. The web app below uses a separate chat interface and can produce different moves.

We measured the [100-game results](https://huggingface.co/tomorth212/qwen3-1.7b-2048-grpo-live/blob/main/evaluation-development-100.json) before merging the live adapter. The merged model selected the same moves on all 64 boards in a separate verification check.

## Find the code

| Task | Start here |
| --- | --- |
| Check game rules and prompts | [Game engine](backend/app/engine.py) and [shared prompt builder](backend/app/prompts.py) |
| Prepare examples and train SFT | [Data preparation](experiments/sft/prepare.py) and [training loop](experiments/sft/train.py) |
| Train with fixed rewards | [Board collection](experiments/grpo/collect.py), [reward estimates](experiments/grpo/rewards.py), and [trainer](experiments/grpo/train.py) |
| Train on live trajectories | [Runpod setup](docs/grpo-live-training.md), [rollouts](experiments/grpo/live_rollouts.py), and [policy updates](experiments/grpo/live_train.py) |
| Compare policies on matched games | [Evaluation runner](experiments/evaluation/run.py) and [paired comparison](experiments/evaluation/compare.py) |
| Follow a model request | [HTTP routes](backend/app/llm/router.py), [game manager](backend/app/llm/manager.py), and [model client](backend/app/llm/client.py) |

### Local experiment files

Keep weights in `artifacts/`, prepared datasets in `data/`, and outputs for each experiment in `runs/<run-name>/`. These directories are ignored. Save checkpoints, game reports, and plots together so you can archive a run without moving source files. The [experiment guide](experiments/README.md) explains how to generate them.

## Start the app

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/), and Node.js 20.19+ or 22.12+ with npm.

From this directory:

```sh
uv sync
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open [127.0.0.1:8000](http://127.0.0.1:8000). Start a game and use arrow keys, WASD, direction buttons, or swipe the board. Games continue past 2048 until no legal move remains.

For development, keep the backend running and use `npm run dev --prefix frontend`; Vite proxies API requests to port 8000. Rebuild the frontend and restart the backend when switching back to the single-server app.

## Connect an LLM

Start a game, enter the model server URL and exact served model name under **Model connection**, then save settings. Supply an API key only if your server requires one. **Check** makes a small inference request without moving the board. **One move** selects a single action; **Run model** plays until paused, game over, or an error. Human takeover discards any pending model response.

The connector sends OpenAI-compatible Chat Completions requests. Examples:

| URL entered | Request endpoint |
| --- | --- |
| `http://localhost:8001` | `http://localhost:8001/v1/chat/completions` |
| `http://localhost:8001/v1` | `http://localhost:8001/v1/chat/completions` |
| `https://api.openai.com/v1` | `https://api.openai.com/v1/chat/completions` |
| A full URL ending in `/chat/completions` | Used directly |

The backend posts `model`, `messages`, `stream: false`, the selected token-limit field, and an OpenAI-compatible strict `response_format` JSON Schema. The model must return `choices[0].message.content` as `{"direction":"left"}` with a direction legal for the current board. The schema's direction enum is limited to the current legal moves, and the backend validates the complete JSON response before applying a move. It sends optional authentication as `Authorization: Bearer <key>`.

The configured server must support `response_format.type: "json_schema"` for Chat Completions. vLLM documents this format in its [structured outputs guide](https://docs.vllm.ai/en/stable/features/structured_outputs/); support can depend on the deployed vLLM version, model, and decoding backend. A 400 or 422 response includes a safe hint that the schema or another request parameter may be unsupported. The backend does not fall back to unconstrained text.

Each inference receives a fixed system prompt describing the rules, random tile spawning, and the objective of maximizing final score while continuing beyond 2048. It suggests preserving space and mobility, preparing merges, and keeping large tiles ordered near a corner when practical. The user message contains only the current board and legal moves; previous moves are not included. The prompt is defined in `backend/app/prompts.py`. These strategy suggestions have not been benchmarked against the original prompt; compare both on the same seeds and model settings before claiming a performance improvement.

**Modern** sends `max_completion_tokens`; **Legacy** sends `max_tokens`. Use the setting your server accepts. Output must fit the configured budget; reasoning models may need a higher limit or server configuration that disables reasoning. Unsupported output, connection errors, and illegal moves pause the controller with a visible error.

Credentials stay in backend memory. A blank key preserves the existing value; the explicit clear action removes it when settings are saved. A server restart discards games, history, model settings, and keys. Export a game's JSON history to keep it. The app runs on localhost and has no remote-user authentication.

Application logs appear in the backend terminal at INFO level alongside Uvicorn's server logs. LLM diagnostics include the endpoint, model, token budget, HTTP status, completion finish reason, and safe failure message. They omit authentication headers and raw upstream bodies. A 502 from `/llm/check` means the inference or response validation failed; read `error.message` in the response and the `app.llm` log entries for its cause. Backend code edits require a restart; adding `--reload` to the startup command enables automatic restarts during development (each restart discards in-memory sessions).

## External controller

Switch a game to **External**, then copy its game ID/API URL. Your harness reads the board and legal moves and posts actions with the observed revision. Open the copied share link to watch that exact game.

```sh
python3 examples/play_via_api.py --help
```

The example client can create a seeded external game or attach to an existing one and select random legal moves. It demonstrates the game interface without requiring a model. See [docs/api.md](docs/api.md) for endpoints and examples; interactive API documentation is at [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Verify

```sh
uv sync --group dev --locked
uv run mypy
uv run ruff check backend/app experiments examples
uv run pytest
npm run build --prefix frontend
npm run lint --prefix frontend
npm run format:check --prefix frontend
```

Backend tests cover merge rules, reproducibility, controller ownership and stale moves, and the model HTTP contract using a mock server. Real model inference needs a configured endpoint. Fine-tuning and experiment orchestration are outside this app.

Frontend linting includes React Hooks rules for hook dependencies, rendering purity, and effect usage. `npm run format --prefix frontend` applies consistent source formatting.

## Documentation and typing

Python modules, public interfaces, and non-obvious helpers use [Google-style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings). Describe the contract with a concise summary and `Args`, `Returns`, `Yields`, or `Raises` sections where applicable. Keep type information in annotations; use comments to explain invariants, concurrency, and optional imports. Pydantic model docstrings also appear in generated API documentation.

`uv run mypy` checks the backend, experiments, examples, and test bodies using the configuration in `pyproject.toml`. Production code uses strict checking against Python 3.11, the app's minimum supported version. Test function signatures are relaxed. Shared records use `TypedDict`, and policy/tokenizer/callback contracts use `Protocol`. Dynamic JSON payloads and third-party tensor/plot objects retain explicit `Any` boundaries. Missing third-party stubs for optional MLX, Transformers, and plotting libraries are narrowly exempted; installing the GPU stack is unnecessary for this lightweight check. This does not verify those libraries' full APIs or replace real model preflight and evaluation.

Ruff checks the Google docstring convention; test docstrings and trivial constructors/magic methods are exempt. Frontend source uses TSDoc comments for exported contracts and ordinary comments for non-obvious behavior, with CSS block comments for related rule groups. See [the frontend contributor guide](frontend/README.md#comment-style-and-checks) and [experiment interfaces](experiments/README.md#python-interfaces-and-optional-dependencies).
