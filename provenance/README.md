# Reading the source index

Each submission ID in [runs.json](runs.json) maps to a task, a short source ID and the SHA-256 hashes of the published run record and manifest. Look up the short ID in [sources.json](sources.json) to find the full Joseki code digest and the files that differ from the reference copy. Unlisted files come directly from the reference tree. Historical variants are stored as plain text, with a suffix derived from each file's own digest.

The [checkpoint layout index](onnx-layouts.json) records the original model and weight digests, packed digest, total external byte length and tensor positions for nine exported models. A segment is `[initializer_index, byte_offset, byte_length]`. These offsets support verification without including extra copies of the weights.

The table follows the observed sequence of source variants. Changes are relative to the preceding row. The counts cover published submissions only.

| Source ID | Runs | Main difference |
|---|---:|---|
| `c7842f7eca15` | 7 | Early 0.3.1 source |
| `d3f74df15ccc` | 25 | 0.3.2 retry, outage accounting and resume support |
| `9283443664fa` | 9 | Adds website token breakdowns |
| `3d885501ec82` | 16 | Adds last-passing fallback, device selection and training restrictions |
| `51b6a137ece1` | 60 | Prime Agent session continuation |
| `8de04a506163` | 5 | Explicit strictness in Responses tool definitions |
| `228739884e77` | 13 | Container cleanup handling |
| `490d5f37cd5a` | 16 | Polling and harness shutdown after submission |
| `73b18ffe54a7` | 67 | Distinguishes manual review time in the watchdog |
| `c2e21560fa63` | 3 | Tournament memory, checkpoint persistence and ONNX session settings |
| `866202502775` | 22 | GPT-6 request routing |
| `d290aa27ad99` | 0 | Reference tree adds inline ONNX weight packing |

The game tasks, starter and environment generator, Elo solver, and Docker files are byte-identical across all of these source trees. Controller behavior changed. See [methods and limits](../METHODS.md) for how to interpret those differences. A source ID is a prefix of the combined content digest, independent of version labels.

To compare two versions, run the following from the release root. Use new output directories. An exit status of 1 from `diff` means it found differences.

```sh
python3 verify_sources.py --extract 490d5f37cd5a --out ../before
python3 verify_sources.py --extract 73b18ffe54a7 --out ../after
diff -u ../before/joseki/runner.py ../after/joseki/runner.py
```
