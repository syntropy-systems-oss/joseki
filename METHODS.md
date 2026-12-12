# What the Joseki results establish

These notes refer to [Hugging Face revision `18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e`](https://huggingface.co/datasets/syntropy-systems/joseki/tree/18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e). The source package can verify the archived outcomes without repeating the original model calls. It cannot guarantee identical responses from a new agent session.

## Scope of the evidence

| Game | Submissions | Anchors | All recorded matches | Common schedule | Simulations |
|---|---:|---:|---:|---:|---:|
| Chess | 82 | 2 | 367,536 | 367,536 | 48 |
| Go 9×9 | 78 | 2 | 332,760 | 332,760 | 32 |
| Hold'em | 83 | 2 | 435,059 | 376,500 | Policy only |
| Total | 243 | 6 | 1,135,355 | 1,076,796 | |

The common schedule is the double round robin over all seed entrants and both anchors, using opening indices 0–5 and repeat 0. Each row is one match. A poker match includes 12 deals played with both seat assignments for 24 hands. The poker simulation field is 1. In Go, the stored `white_id` plays Black first and `score_white` is that player's score. In poker these fields refer to player one across both seats.

- The leaderboard has 249 rows including six anchors. The submissions table also has 249 rows, with six repeated submission IDs. The repeats cover both Pi and Prime Agent for the GPT-6.3 Astra high-effort setup across three games. They agree on recipe and seed artifact hashes. Use the manifest matching the receipt index for pack metadata.
- There are 729 checkpoint files, one for each of 243 submissions × 3 seeds. There are 714 distinct checkpoint digests. The snapshot's totals of 249 submissions and 747 checkpoints count repeated rows. Use the distinct submission IDs and their three seed paths for analysis.
- The traces table has 8,156 rows. There are 7,723 unique events keyed by `(task, submission_id, event_idx)`. The 433 repeated rows are identical. Avoid counting repeated events when totaling tokens or actions.
- The website snapshot lists 21 non-submissions separately. Results describe the rated roster. The snapshot alone does not establish a complete attempt denominator or a success rate for a model family.

## Interpreting ratings

**Pooled Elo.** [The export code](joseki/core/pool.py) combines the seeds of each submission, drops within-submission games and fits [regularized Bradley–Terry ratings](joseki/core/elo.py) to the stored scores. The chess material anchor is fixed at 1,200. The random anchor is fixed at 400 in Go and poker. These are internal scales. Matches use rules `v3` and ratings `bt-v2`.

Game identity depends on the task, rules, simulation count, opening, repeat and ordered checkpoint fingerprints or anchors. Identical graphs can share a game ID. Preserve the player IDs when joining matches. Within each task, the solver deduplicates on `(game_id, white_id, black_id)` using the IDs for that fit. Pooled win/draw/loss totals therefore need not sum to the raw match count.

The published pooled 95% intervals use 100 bootstrap replicates and RNG seed 42. The solver resamples seeds within each multi-seed submission and resamples clusters defined by the unordered pair of parents, opening and repeat. The verifier keeps the archived row order, opening indices and repeats. The general tournament and export paths have different bootstrap defaults. Use [verify_results.py](verify_results.py) for this release. The intervals describe this pool and procedure. They do not measure all sources of model or infrastructure variation.

**Seed mean.** Fit the individual seed entrants on the common schedule, retaining games between sibling seeds. For each non-anchor submission, calculate the mean, population standard deviation and range of its three one-decimal Elo ratings. `mean_elo` and `pooled_elo` estimate different quantities. The pooled interval should accompany only the pooled estimate.

**Poker sensitivity.** In addition to the complete six-pack schedule there are 58,559 rows from indices 6–15 for a subset of pairings. The published pooled estimate uses all recorded matches. Restricting the pooled fit to the common schedule changes 58 of 83 non-anchor ranks at published precision, with ties sharing rank. These are the two highest published pooled entries.

| Poker setup | Published pooled Elo | Common-schedule pooled Elo | Rank change |
|---|---:|---:|---:|
| Claude Opus 5.5 high, Prime Agent | 672.6 | 642.5 | 1 → 5 |
| Claude Opus 5.5 high, Pi | 669.7 | 654.4 | 2 → 1 |

The verifier writes both views in its optional JSON report. Do not treat this small difference between the two published leaders as decisive evidence of superiority. The website's primary poker metric uses the common six packs and excludes sibling games. It reports big blinds per 100 hands, with a margin of 1.96 times the sample standard deviation of match BB/100 divided by the square root of the match count. This is a descriptive margin for a fixed, reused set of deal packs.

**Website views.** Group by model specification, reasoning effort and harness. For overall strength, average the three game-level seed means with equal weights, including only complete setups. Seventy-four of 87 setups qualify. The site may then filter or select the best setup per model. Cost-based rankings use separate prices and assumptions. The verifier checks the underlying snapshot and calculates the complete-setup averages. It does not verify the deployed site, current prices or model recommendations.

**External calibration.** [native_ratings.json](https://huggingface.co/datasets/syntropy-systems/joseki/blob/18ce830b368c62b1fdcd58b23105f1d8fa3f6e4e/native_ratings.json) reports chess against Stockfish and Go against KataGo HumanSL. The fixed pins are SF-1320 at 1,320 and KataGo-20k at 0. Other reference levels are fitted. Aggregate cells reconcile to 4,912 chess and 3,792 Go calibration games. The archive lacks individual external calibration outcomes with full seed assignment and the original fitting pipeline. The external Elo fits and their uncertainty remain independently unverified. Report them as calibrated estimates. The methods above reproduce the internal tournament scores.

## Checkpoint packing and replay

The referee used the original training artifacts to identify players. For 720 checkpoints, the graph in the dataset has exactly the graded graph's hash. Nine Gemma checkpoints stored their tensors in a separate `model.onnx.data` file during the tournament. The browser export inlined those weights. Using the packed file hash for these entrants would give the wrong ID and random seed for 8,424 Go and 17,820 poker matches.

[The layout index](provenance/onnx-layouts.json) records the hashes of the original graphs and weight files and each tensor's position in the weight file. [The verifier](checkpoint_fingerprints.py) follows the referee's fingerprint calculation. The table check uses the recorded digests. With `--bundles`, it also reconstructs the original graph and external bytes from the packed model in memory and verifies both digests. Every original byte stream was checked against the archived files before release. This procedure leaves the training, tournament and published files intact.

The standard replay compares the first two submission IDs in sorted order, using seed 201. The Gemma replay compares Prime Agent and Terminus-2 with thinking disabled, for seeds 201, 202 and 203. Each pairing uses opening zero in both directions for all three games. The samples compare recorded moves, final score, result, termination and length. They do not test the full tournament by inference.

On macOS arm64 with the locked CPU environment and `JOSEKI_ONNX_THREADS=1`, all six standard and 18 Gemma sample matches agreed. With two threads, the Gemma chess moves differed in `g_f1627d9fb66d421f` and `g_6a3d74e9e6a9b9af`. The second game's length also differed. Both outcomes were unchanged. The replay script sets one thread unless overridden. The engine keeps its original defaults. The test does not establish which runtime produced every archived game.

## Training protocol and limits

The [prompt and environments](joseki/env_factory.py), [meter](joseki/core/flop_runner.py), [action handler](joseki/actions.py), [usage ledger](joseki/core/ledger.py), [agent controller](joseki/runner.py) and [ONNX checks](joseki/core/contracts.py) define the procedure. A separate agent process requests tests and grading. At inference, the reference referee supplies the game and search logic.

| Game | Test FLOPs, total | Test steps, total | Grade FLOPs per seed | Grade steps per seed |
|---|---:|---:|---:|---:|
| Chess | 95 trillion | 400,000 | 19 trillion | 80,000 |
| Go 9×9 | 100 trillion | 300,000 | 20 trillion | 60,000 |
| Hold'em | 14 trillion | 1,600,000 | 2.8 trillion | 320,000 |

- The nominal limits include 250,000 output plus thinking tokens, 250 turns, 20 consecutive turns without editing, 8 submit attempts and 14,400 seconds. Limits gate actions and can differ from observed elapsed time. Input tokens also affect provider cost.
- The default per-call hard limit is the larger of the rounded 105% budget and the budget plus 150 million FLOPs or 500 steps, respectively. Nominal and hard limits differ. Logged exploration totals exceed nominal FLOPs in 21 submissions and nominal steps in 11, each by less than 1%. The budget check in the verifier validates settings. No fresh training is performed.
- Seeds 201, 202 and 203 were reserved for grading in this release. Their identities and historical openings are now public. They cannot serve as secret future holdouts.
- There are 107 CPU and 136 CUDA submissions. The recorded review flag is enabled for 44 and disabled for 199. Three runs show a 262,144 context window with no explicit per-turn cap. The other 240 show 200,000 and 32,768. Interpret cross-setup differences with these conditions in mind.
- Of the 243 submissions, 221 have stop reason `submitted`. Another 22 have automatic fallback labels following backend failure (8), token cap (7), no-edit limit (4), wall limit (2) or submit-attempt cap (1).
- Three traces record `auto_submit` after `run_end`. They are `gemini-4-carbon-high-chess-pi`, `gemini-4-carbon-high-go-pi` and `gemini-4-neon-high-chess-pi`. Their indexed code predates the built-in fallback path. The recorded starting code alone cannot establish the later grading procedure for these cases. The archived outputs remain in the published scores.

## Source provenance

The reference source digest is `d290aa27ad9958de9e5b92e17ced3e2351beb475b5f1bf02b898d88701721fc3`. It identifies the source distributed here. The original runs record **11 other code digests**, seven submissions labeled 0.3.1 and 236 labeled 0.3.2. The reference includes a later ONNX packing change. Use the recorded run digest for historical attribution.

[verify_sources.py](verify_sources.py) reconstructs each tree from the reference and [24 distinct historical files](provenance/variants/). These files were recovered from saved source and intermediate changes. Each reconstructed tree must match the full SHA-256 in its indexed run records. [verify_results.py](verify_results.py) with `--bundles` checks those records and manifests against their pinned digests, hashes the recipe and checkpoints, and recreates the starter and read-only game environment digests.

The digest follows [joseki/config.py](joseki/config.py). It covers the selected source extensions in `joseki/` and the files in `docker/`. It excludes the root config, dependency environment, container images, providers, test suite and website. A digest establishes content identity for the recorded files. It cannot attest to how a process ran or establish which source produced each tournament game.

The distribution metadata uses `0.3.2.post1` to identify this reference package. Historical version strings inside the frozen source are retained. The example config uses public model settings, with loopback placeholders. When profiles vary, it prefers the 200,000-token window and then the review-enabled setting. Consult each archived `run.json` for actual conditions. Python dependencies are locked. Some external harness installers, base images and hosted model revisions can change over time.
