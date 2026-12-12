# Joseki

Joseki measures how well an AI coding agent can train a game-playing model under fixed budgets. The agent edits a single `train.py`, tests it against a simulator and submits a recipe. Joseki grades the recipe on three seeds, then uses its ONNX checkpoints in a paired tournament. The games are chess, 9×9 Go and heads-up no-limit hold'em.

Development happens on `main`. The tag `benchmark-2026-12-12-gemma` preserves the reference engine, historical file variants and offline checks for the [frozen Hugging Face dataset](https://huggingface.co/datasets/syntropy-systems/joseki/tree/18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e). The [methods and limitations](METHODS.md) explain what each check establishes.

For the [earlier 236-submission edition](https://huggingface.co/datasets/syntropy-systems/joseki/tree/22d6e5c4429a7fcea6f71c109f41e05158746d8c), select `benchmark-2026-12-12` and follow its README. The Gemma update adds seven submissions. Both tags contain identical engine and Docker files.

**Read before comparing poker results.** Published pooled Elo includes additional games for a subset of players. The seed averages and poker BB/100 use the common six-pack schedule. The highest pooled Elo changes when the comparison is restricted to that common schedule. Both views are available from the verifier.

## Work on the engine

Run these commands from the repository root on `main`. The tests use local fixtures and need no provider keys, Docker images or benchmark downloads.

```sh
uv sync --locked --python 3.12 --extra dev --extra cpu
uv run --no-sync joseki list
uv run --no-sync python -m pytest -q
```

See [Contributing](CONTRIBUTING.md) for how fixes and benchmark releases fit together.

## Reproduce the December 2026 benchmark

From a clean Git checkout, select the tag before running the historical checks. Skip this step if you downloaded the source ZIP for this benchmark. When finished, use `git switch main` to resume development.

```sh
git switch --detach benchmark-2026-12-12-gemma
```

The tag and the accompanying `SHA256SUMS` describe this release. Later engine changes are expected to have different hashes. The tag preserves the tools and all 11 historical source variants, whose hashes are recorded by the runs.

### Verify the source without installing dependencies

From the source root, use Python 3.11 or later.

```sh
python3 verify_sources.py
```

This checks the reference source and reconstructs the 11 package and Docker trees identified by the 243 published runs. To inspect one version, supply a submission ID or its 12-character source ID. The output directory must be new.

```sh
python3 verify_sources.py --extract 73b18ffe54a7 --out ../joseki-73b18ffe54a7
```

See [the source index](provenance/sources.json) and [the run index](provenance/runs.json). Extracted trees contain exactly the files covered by the code digest. Configuration, dependency metadata and test files are outside that digest.

### Check the published scores

Use a source checkout on macOS or Linux with uv and Python 3.12. This path needs neither provider keys nor Docker. The download is about 1.3 GB. If you already have the pinned files, point the verifier at their parent directory and skip the download.

```sh
uv sync --locked --python 3.12 --extra dev --extra cpu
uv run --no-sync python -m pytest -q tests/check_benchmark.py

REV=18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e
uv run --no-sync hf download syntropy-systems/joseki \
  tables/leaderboard.parquet tables/submissions.parquet tables/matches.parquet \
  tables/traces.parquet web/snapshot.json native_ratings.json \
  --repo-type dataset --revision "$REV" --local-dir data
uv run --no-sync python verify_results.py data --report comparison.json
```

The verifier checks pinned file hashes, match identities, pooled Elo, bootstrap intervals, win/draw/loss counts, seed summaries, poker BB/100 and the agreement between the website snapshot and leaderboard. It calculates complete-setup averages and a separate common-schedule poker comparison. The optional report path must be new. External chess and Go calibration checks cover game counts only.

### Check bundles and replay a small sample

The next download adds the published recipes, manifests and models. The bundle check hashes the files and reconstructs the original external weights for nine repacked ONNX models in memory. It performs no inference. The two replay commands use ONNX inference to compare six fixed sample games and another 18 Gemma games. They run no submitted Python, train no models and call no LLMs.

```sh
REV=18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e
uv run --no-sync hf download syntropy-systems/joseki --repo-type dataset \
  --revision "$REV" --include 'artifacts/*' --local-dir data
uv run --no-sync python verify_results.py data --bundles
uv run --no-sync python replay_sample.py data
uv run --no-sync python replay_sample.py data --gemma
```

Use the pinned dataset revision for all checks. The replay script defaults to `JOSEKI_ONNX_THREADS=1`. This reproduced all 24 samples on the verification machine. Other thread counts, ONNX builds or hardware can change the moves. See [the replay notes](METHODS.md#checkpoint-packing-and-replay). The score verifier uses the stored outcomes and does not depend on identical inference across machines.

## Run new experiments

New experiments are optional and can incur API and compute charges. Review the Dockerfiles and external installers before building. The supplied profiles are examples, and model availability can change. The harnesses are `pi`, `prime-agent` and `terminus-2`. Use the following commands to inspect the CLI and build the CPU images.

```sh
uv run --no-sync joseki run --help
uv run --no-sync joseki tournament --help
docker build -f docker/Dockerfile -t joseki-runtime .
docker build -f docker/Dockerfile.harnesses -t joseki-harnesses .
docker build -f docker/Dockerfile.agent -t joseki-agent .
```

Supply a local OpenAI-compatible server that reports token usage, or use a hosted provider with credentials in the controller environment. Copy the example config to `joseki.local.json` and configure a model. Local presets use a loopback example endpoint and the literal dummy key `local`. Keep credentials out of tracked files. Use a fresh run ID to avoid replacing a workspace.

```sh
cp joseki.config.json joseki.local.json
# Edit the local-fast profile before starting a new run.
uv run --no-sync joseki --config joseki.local.json run chess \
  --model local-fast --harness pi --device cpu --paranoid --run-id local-chess-01
```

Review pending recipes before approval. Run the following in another terminal for a pending review, adding `--reject` to decline.

```sh
uv run --no-sync joseki approve .joseki/runs/local-chess-01
```

For an interrupted run, use the same settings, source and run ID with `--resume`. The CLI also supports `pack`, `tournament` and `export-hf`. Use new empty output directories. Packing can replace an existing directory, and exporting can merge previous matches. Inspect every export before any upload. Raw sessions and packed traces can contain sensitive information. Even a telemetry-only export can retain metadata and error text. Avoid `--sandbox none` with untrusted code. It runs processes with host access.

## Attribution

Joseki source © 2026 Syntropy Systems, Inc. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for Apache-2.0 terms. Dependencies retain their own licenses, including [python-chess](https://pypi.org/project/python-chess/1.999/) under GPL-3.0-or-later. Dependency binaries and Docker images are separate from this distribution.

The [dataset](https://huggingface.co/datasets/syntropy-systems/joseki) is attributed to Syntropy Systems, Inc. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The run index and example settings summarize and adapt public metadata. Cite the full dataset revision, source digest, game, metric and match scope when reporting results.
