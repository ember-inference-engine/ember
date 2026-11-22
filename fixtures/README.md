# fixtures

Test inputs for the shipped CPU suite. Packages are synthetic; no model weights.

- `api/`: HTTP route goldens (requests, responses, errors, streams) and the vision-input PNGs.
- `deepseek/`: DeepSeek recipe tokenizer/stream corpus and licences, encoder goldens, V4.1 prompt goldens.
- `packages/`: synthetic ABI4/ABI5 packages, publisher profiles and mutation cases for package verification and refusal tests.
- `template/`: CPython float-printing goldens for the template engine.
