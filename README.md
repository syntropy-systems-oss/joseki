# Joseki

Joseki measures how well an AI coding agent can train a game-playing model under fixed budgets. The agent edits a single `train.py`, tests it against a simulator and submits a recipe. Joseki grades the recipe on three seeds, then uses its ONNX checkpoints in a paired tournament. The games are chess, 9×9 Go and heads-up no-limit hold'em.

**[Play against the bots](https://joseki.syntropy.systems/play) · [Live leaderboard](https://joseki.syntropy.systems/) · [Dataset](https://huggingface.co/datasets/syntropy-systems/joseki) · [Reproduce results](#reproduce-the-december-2026-benchmark)**

Development happens on `main`. The tag `benchmark-2026-12-12-gemma` preserves the reference engine, historical file variants and offline checks for the [frozen Hugging Face dataset](https://huggingface.co/datasets/syntropy-systems/joseki/tree/18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e). The [methods and limitations](METHODS.md) explain what each check establishes.

For the [earlier 236-submission edition](https://huggingface.co/datasets/syntropy-systems/joseki/tree/22d6e5c4429a7fcea6f71c109f41e05158746d8c), select `benchmark-2026-12-12` and follow its README. The Gemma update adds seven submissions. Both tags contain identical engine and Docker files.

Before comparing results, see [what was verified](#verification-scope) and [why the pooled poker leader depends on the schedule](#what-changes-the-poker-ranking).

## Replay one public game

Use macOS or Linux with Git, uv and Python 3.12. Start in a clean [Joseki checkout](https://github.com/syntropy-systems-oss/joseki). To get one, run `git clone https://github.com/syntropy-systems-oss/joseki.git` and then `cd joseki`. Keep this page open when switching to the historical tag. The quick start was added later on `main`.

This checks the first game in the pinned poker gallery. One ONNX file and one JSON file total 1,092,088 bytes, plus the Python environment. No account, API key, Docker, training, submitted Python or website is needed. The public referee plays the 14th deal pack against its built-in TAG opponent.

```sh
git switch --detach benchmark-2026-12-12-gemma
uv sync --locked --python 3.12 --extra dev --extra cpu
REV=18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e
P=artifacts/poker/v0.3.2-2800000000000f-320000steps-docker-cpu
BOT=claude-opus-5-5-high-poker-prime-agent
uv run --no-sync hf download syntropy-systems/joseki --repo-type dataset \
  --revision "$REV" --local-dir data/demo web/replays/poker.json \
  "$P/$BOT/seeds/seed_202/model.onnx"
JOSEKI_ONNX_THREADS=1 uv run --no-sync python - "$P/$BOT" <<'PY'
import json, sys
from pathlib import Path
from joseki.tasks import get_task
from joseki.core.task import Entrant
from joseki.core.arena import entrant_fingerprint, stable_game_identity
from verify_sources import check_file

f = Path("data/demo/web/replays/poker.json")
p = Path("data/demo", sys.argv[1], "seeds/seed_202/model.onnx")
check_file(f, "71ccb2e40ca0601835e6163d501f19afeb9378d13c9b3229f0c81526c5390578")
check_file(p, "55bfd4eeee135f06f381abb0f3b30143e90d4159f3cc089f332f5b4731aa7d60")
r = json.loads(f.read_text())["games"][0]
task = get_task("poker")
a = Entrant(r["white_id"], r["white_id"], p)
b = next(e for e in task.anchor_entrants() if e.entrant_id == r["black_id"])
gid, seed = stable_game_identity("poker", entrant_fingerprint(a),
    entrant_fingerprint(b), opening_idx=13, sims=1)
assert (gid, seed) == (r["game_id"], r["game_seed"])
g = task.play_match(a, b, opening_idx=13, game_id=gid, sims=1, seed=seed)
assert g.replay == r["replay"] and g.moves_uci == r["moves_uci"]
assert (g.result, g.score_white, g.plies) == (r["result"], r["score_white"], 24)
print(gid, g.plies, "hands", g.result, "score", g.score_white)
PY
```

Expected output is `g_041bc8f5e6dbc7df 24 hands +193.5 BB score 1.0`. Player one nets 193.5 big blinds over 12 deals played in both seats. More than +0.5 BB scores a win, less than −0.5 a loss and the intervening range a draw. This check compares the recorded actions and payouts. A single match cannot establish a pooled rating. The [score check](#check-the-published-scores) below uses a separate 1.37 GB download.

## What the numbers mean

| Edition | Git commit | Hugging Face commit | Unique submissions | Rated rows | Recorded matches |
|---|---|---|---:|---:|---:|
| `benchmark-2026-12-12` | `e0f3d1061d90011c104ae77bb7d1ac93a1b4fbee` | `22d6e5c4429a7fcea6f71c109f41e05158746d8c` | 236 | 242 | 1,074,551 |
| `benchmark-2026-12-12-gemma` | `376a1bcfee02f07ba4e46a742f76b3ed2c9dd1d0` | `18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e` | 243 | 249 | 1,135,355 |

Use the full dataset commit. Multiple partial uploads share `v0.3.2`. Both tags have reference digest `d290aa27ad9958de9e5b92e17ced3e2351beb475b5f1bf02b898d88701721fc3`. The 11 source digests recorded by the original runs predate this reference tree. [Historical provenance](provenance/README.md) explains how to reconstruct each tree. Both tags retain the original GPU optimizations.

### Why two tables each have 249 rows

The Gemma snapshot counts **249 submission rows and 747 checkpoint slots**. Six submissions each appear twice. Each pair agrees on training code and all three checkpoint hashes. Only the packing time and validation metadata differ. Keeping either copy produces the same ordered seed IDs and fingerprints. The scorer uses each submission once, so these metadata copies add no weight.

| Game | Submission rows | Unique IDs | Anchors added to ratings | Rated rows |
|---|---:|---:|---|---:|
| Chess | 84 | 82 | `anchor_material`, `anchor_random` | 84 |
| 9×9 Go | 80 | 78 | `anchor_tactical`, `anchor_random` | 80 |
| Poker | 85 | 83 | `anchor_tag`, `anchor_random` | 85 |

The six repeated IDs have the form `gpt-6.3-astra-high-{game}-{driver}` with each of `chess`, `go` and `poker` paired with both `pi` and `prime-agent`. The **243 unique submissions** have three checkpoint files each (seeds 201–203), giving **729 files** with 714 distinct hashes. The **249 rated entries** comprise those 243 submissions and six game-specific anchors. The snapshot also lists 21 non-submissions outside the ratings. Use `(task, submission_id, event_idx)` to count unique trace events.

Identical checkpoint bytes across seeds can also repeat a `game_id`. Preserve the task and both ordered seed IDs when joining records. Pooled Elo removes sibling games, maps seeds to submissions and counts each game ID and ordered parent pair once per game. This removes 23,232 repeated results in chess and 19,356 in Go, with none in poker. Simply counting every matchup in the website crosstable would change the weights. In Go, `white_id` plays Black. Use `get_task("go")` for tournament komi 6.5.

### What changes the poker ranking

**Restricting pooled poker Elo to the common schedule changed 58 of 83 submission ranks, including first place.** The common schedule uses indices 0–5, repeat 0, both orders, all seed entrants and both anchors. There are 376,500 matches, or 373,512 after excluding games between seeds of the same submission. The archived schedule also includes 58,559 matches at indices 6–15. Of these, 57,139 remain after the same exclusion and involve 49 of the 83 submissions.

Both fits include the anchors. Ranks exclude them and equal one plus the number of submissions with a strictly higher one-decimal Elo. Claude Opus 5.5 High with Prime Agent goes from first to fifth. The same model and effort with Pi goes from second to first. This sensitivity check preserves the published ratings and only tests pooled Elo. We did not test whether changing the schedule would change the BB/100 or Overall winner. See [the two fits and their interpretation](METHODS.md#interpreting-ratings).

**BB/100** measures net big blinds per 100 hands on the common schedule against the rest of the field, including the anchors and excluding sibling seeds. Each submission has 8,928 matches (214,272 hands). Each anchor has 3,000 matches (72,000 hands). All 85 entries have both a pooled Elo and this BB/100 measure.

**Overall** averages the three internal game-level `mean_elo` values with equal weights for the same model, reasoning setting and harness. Each mean uses the three individual seed ratings on the common schedule, including sibling games. Of 87 setups, 74 have all three games. The default website view selects the highest complete average for each model and rounds it for display. Adjacent game columns can select other setups. Neither poker BB/100 nor the external chess and Go calibrations enter Overall.

## Work on the engine

Run these commands from the repository root on `main`. Some development tests train small local networks. For verification without training, use the historical checks below. The development tests use local fixtures and need no provider keys, Docker images or benchmark downloads.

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

Use a source checkout on macOS or Linux with uv and Python 3.12. This path needs neither provider keys nor Docker. The six pinned files total 1.37 GB. Pooled Elo requires the full match table. No checkpoints are needed for this step. If you already have the pinned files, point the verifier at their parent directory and skip the download.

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

A successful run ends with `All requested checks passed.` It refits the pooled scores from recorded results and checks their 95% intervals, win/draw/loss records, seed summaries, poker BB/100 and snapshot agreement. The optional report path must be new. Print the best complete setup and the common-schedule poker leader from that verified report.

```sh
uv run --no-sync python - <<'PY'
import json
with open("comparison.json") as f:
    report = json.load(f)
best = report["overall"][0]
poker = min(report["tasks"]["poker"]["sensitivity"], key=lambda r: r["six_pack_rank"])
print(best["model_spec"], best["driver"], best["reasoning_effort"], round(best["mean_elo"], 1))
print(poker["submission_id"], poker["six_pack_elo"])
PY
```

Expected lines are `openai:gpt-6.3-astra terminus-2 0.95 1669.4` and `claude-opus-5-5-high-poker-pi 654.4`. The three means for that Overall setup are 2,210.7, 2,144.8 and 652.7. Their unweighted average displays as 1,669. The site’s best individual chess and poker setups for this model use Pi High and Pi Low respectively.

### Check bundles and replay a small sample

The next download adds about 1.59 GB of the published recipes, manifests and models. The bundle check hashes the files and reconstructs the original external weights for nine repacked ONNX models in memory. It performs no inference. The two replay commands use ONNX inference to compare six fixed sample games and another 18 Gemma games. They run no submitted Python, train no models and call no LLMs.

```sh
REV=18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e
uv run --no-sync hf download syntropy-systems/joseki --repo-type dataset \
  --revision "$REV" --include 'artifacts/*' --local-dir data
uv run --no-sync python verify_results.py data --bundles
JOSEKI_ONNX_THREADS=1 uv run --no-sync python replay_sample.py data
JOSEKI_ONNX_THREADS=1 uv run --no-sync python replay_sample.py data --gemma
```

Use the pinned dataset revision for all checks. The replay script defaults to `JOSEKI_ONNX_THREADS=1`. This reproduced all 24 samples on the verification machine. Other thread counts, ONNX builds or hardware can change the moves. See [the replay notes](METHODS.md#checkpoint-packing-and-replay). The score verifier uses the stored outcomes and does not depend on identical inference across machines.

### Verification scope

The following checks cover the pinned Gemma edition and the December 12, 2026 website snapshot.

| Check | Result |
|---|---|
| Artifacts | Verified 243 submission bundles and 729 checkpoint files. |
| Match identity | Reconstructed 1,135,355 scheduled match identities and seeds. There are 1,092,539 distinct `game_id` values. Each combination of task, game ID and ordered seed entrant IDs is unique. |
| Pooled ratings | Recomputed 249/249 ratings and their intervals from recorded outcomes. The maximum difference was 0.0 Elo at published precision. |
| Poker and Overall | Recomputed 85/85 headline BB/100 scores from payouts and 17/17 displayed Overall scores from the seed fits. |
| External calibration | Reconciled totals for 4,912 chess and 3,792 Go games. The published aggregates support display comparisons. Missing per-seed assignments and the original fitting procedure prevent independent reconstruction of either calibration and its uncertainty. |
| Exact inference | Matched 25/25 sampled games with one CPU thread. This includes the 24 fixed samples and the additional poker game above. |

We did not repeat agent sessions, training, the full inference tournament or external engine games. The original engine defaults are preserved. A different runtime, platform or thread count can change the moves.

<details>
<summary>Replay sample IDs and the two chess differences with two threads</summary>

The test used ONNX Runtime 1.32.0, `CPUExecutionProvider`, sequential execution, one intra-op thread and one inter-op thread on macOS 27.2.1 arm64. Exact comparison covered the recorded moves or poker actions, payouts where applicable, length, result and score. The included `replay_sample.py` checks poker hand payouts. The verification also compared the logged actions. Timing and intermediate search evaluations are outside the comparison.

For each game, the standard sample uses the first two distinct submission IDs in lexical order, seed 201. The Gemma sample pairs the thinking-off Prime Agent and Terminus-2 submissions at equal seeds 201, 202 and 203. Both use opening index 0, repeat 0 and both player orders. The quick start adds `g_041bc8f5e6dbc7df` from the poker gallery.

| Game | Standard | Gemma 201 | Gemma 202 | Gemma 203 |
|---|---|---|---|---|
| Chess | `g_7e44781be89bbf3a` `g_37ac4337746a7200` | `g_14ff3aafb1f930b2` `g_f1627d9fb66d421f` | `g_6a3d74e9e6a9b9af` `g_cbec207bea747050` | `g_6fbd0beaf60264c8` `g_b9742e586ba49a14` |
| Go | `g_7470aed90eee403a` `g_cd9af8dbbd05d206` | `g_f0144c16e19ef9b3` `g_533e7c8beaf99ef7` | `g_c1e20670f6d4720d` `g_698f27cb79181175` | `g_a02014417bee6864` `g_2b8feae51c988f24` |
| Poker | `g_48533dc09577ffca` `g_e67f2d8c23a96cb3` | `g_799093a7023cb84f` `g_56095c1d66e8d612` | `g_3008cc219d01c79f` `g_7e5b814bcf741f04` | `g_6677c6de03febb3b` `g_b3be521676364150` |

With two intra-op threads and one inter-op thread, 22/24 fixed matches agreed. Both differences were in chess.

- `g_f1627d9fb66d421f` first differed at ply 80, with `e8a8` in place of the archived `e8c8`. Both games drew after 154 plies.
- `g_6a3d74e9e6a9b9af` first differed at ply 28, with `h7h6` in place of `h5g3`. White won in 69 plies on replay and 73 in the archive.

</details>

## Run new experiments

For a new submission, plan for Docker, CPU compute or a configured CUDA host, storage for the images and run outputs, and an agent endpoint with adequate context and usage metering. In the supplied profile a session can use up to 250,000 output plus thinking tokens, 250 turns and a nominal four hours, followed by three grading runs. See the [per-game FLOP and step limits](METHODS.md#training-protocol-and-limits). Local agents require their own model memory. Provider costs also depend on input tokens. Fresh agent outputs, training seeds, hardware and the opponent pool can change the rankings. Report per-seed spread, the pool, the version and the metric. A bootstrap interval for this archived pool does not predict variation across new agents.

New experiments can incur API and compute charges. Review the Dockerfiles and external installers before building. The supplied profiles are examples, and model availability can change. The harnesses are `pi`, `prime-agent` and `terminus-2`. Use the following commands to inspect the CLI and build the CPU images.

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

After successful grading, `joseki pack` writes the three checkpoints and receipts. Inspect `uv run --no-sync joseki pack --help` first. For a **new** local chess pool, use a new output path and additional independently graded run directories as needed.

```sh
uv run --no-sync joseki tournament chess .joseki/runs/local-chess-01 \
  --sims 48 --openings 6 --repeats 1 --workers 1 --out .joseki/new-chess-pool
```

This small pool uses the local entrant and anchors. It cannot reproduce the archived field. Keep raw run directories and credentials private.

## Attribution

Joseki source © 2026 Syntropy Systems, Inc. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for Apache-2.0 terms. Dependencies retain their own licenses, including [python-chess](https://pypi.org/project/python-chess/1.999/) under GPL-3.0-or-later. Dependency binaries and Docker images are separate from this distribution.

The [dataset card](https://huggingface.co/datasets/syntropy-systems/joseki) covers the separately published data, recipes and checkpoints. The dataset is attributed to Syntropy Systems, Inc. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The indexes, example settings and documentation adapt public metadata as described in the notice. Git contains the framework starter and integrations. Submitted recipes, weights, match tables and third-party programs are separate downloads. Cite the full dataset revision, source digest, game, metric and match scope when reporting results.
