# Contributing

Target `main` with every framework fix. Add a regression test and run the [development tests](README.md#work-on-the-engine). Keep new fixtures small, synthetic and offline. Proxy tests bind to loopback. Some tests train tiny local networks. The test suite needs no provider key.

## Where to make changes

- Register game implementations in `joseki/tasks/__init__.py`. Keep simulator behavior, grading hooks, prompts, encodings, ONNX contracts and referee rules consistent.
- Register harness adapters in `joseki/harnesses/__init__.py`. Keep provider requests on the metered path. Add tests for interruptions and completion.
- Register provider factories in `joseki/core/backends.py`. Test token accounting and error handling with fake responses.

## Preserve published results

The tag `benchmark-2026-12-12-gemma` identifies the verification code for the 243-submission release. The earlier `benchmark-2026-12-12` tag preserves the 236-submission edition. The historical test in `tests/check_benchmark.py` runs explicitly on the tag, where it checks each reconstructed tree with its own hash function. The regular suite on `main` allows the engine to evolve. A changed hash is expected after an engine edit.

If a fix affects a published result, describe the scope and impact in a correction linked to that benchmark. Leave the original tag and dataset revision in place. For a new benchmark, record a fresh tag, commit, source digests, configuration and dataset revision.

Exclude model keys, local endpoints, raw traces, generated credentials and private submissions from issues, fixtures and pull requests.
