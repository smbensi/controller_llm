# Controller LLM Command Router

Resolve free-form user requests into ranked robot commands using a local LLM running on NVIDIA Jetson hardware. A lightweight keyword fallback keeps the system functional even before the LLM is installed.

## Features
- JSON-driven command catalog with slots and usage examples.
- llama.cpp powered local inference (tested with Phi-2 / Phi-3 Mini quantized GGUF models that fit Jetson Orin NX).
- Structured JSON prompting that asks the model for ranked matches and slot filling.
- Keyword-based fallback scoring for deterministic behaviour when the model is unavailable.
- CLI utility for quick experiments and integration tests.

## Quick Start

1. **Install system dependencies** (Jetson Ubuntu 20.04/22.04):
   ```bash
   sudo apt-get update
   sudo apt-get install python3-dev python3-venv build-essential
   ```

2. **Create a virtual environment and install Python deps**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Download a Jetson-friendly GGUF model** (choose one):
   - [Phi-2 2.7B Q4_K_M](https://huggingface.co/TheBloke/phi-2-GGUF) ~1.6 GB, good accuracy vs. size.
   - [Phi-3 Mini 3.8B Q4_K_M](https://huggingface.co/TheBloke/Phi-3-mini-4k-instruct-GGUF) ~2.2 GB, better reasoning if you have extra RAM.

   Place the downloaded `.gguf` file somewhere on disk, e.g. `~/models/phi-2-q4.gguf`.

4. **Run the CLI**:
   ```bash
   python -m controller_llm.cli \
     "call Alice on speaker" \
     --model-path ~/models/phi-2-q4.gguf
   ```

   Example output:
   ```text
   call: score=0.78 | users=Alice
     reason: User wants to phone Alice using the robot's call capability.
   status_report: score=0.22 | no slots
     reason: Secondary interpretation referencing status keyword.
   ```

   Skip `--model-path` to exercise the heuristic fallback only.

## Integrating in Your Robot Stack

- Load the command catalog once at startup:
  ```python
  from pathlib import Path
  from controller_llm import CommandLibrary, CommandResolver, LLMConfig, LlamaCppClient

  library = CommandLibrary.from_json_file(Path("src/controller_llm/data/commands.json"))
  llm_client = LlamaCppClient(LLMConfig(model_path=Path("~/models/phi-2-q4.gguf")))
  resolver = CommandResolver(library, llm_client)
  ```
- For each ASR transcript or text request, call `resolver.rank(transcript, max_results=3)`.
- Use the `slots` dict to pass contact/location parameters into downstream skills.
- If you need to adapt the schema, extend `CommandDefinition` or add new fields; the prompt consumes whatever appears in the JSON array.

## Customising Commands

Commands live in `src/controller_llm/data/commands.json`. Each entry supports:
- `name`: Internal identifier.
- `description`: Optional operator-facing description.
- `spellings`: Synonyms used both for prompting and keyword fallback.
- `sequence`: Wake word + canonical phrasing (optional).
- `n_slots` / `slot_types`: Slot counts & types for downstream slot filling.
- `examples`: Realistic utterances to guide the language model.

After editing the file, restart the process so the new catalog is loaded.

## Jetson Optimisation Tips

- Enable GPU acceleration by setting `--gpu-layers` to the number your Jetson supports (e.g. `--gpu-layers 20` on Orin NX 16 GB). The default `-1` lets llama.cpp decide.
- Pin `max_new_tokens` in `LLMConfig` to a small number (128–256) to keep latency low.
- Use `use_mlock=True` in `LLMConfig` if your Jetson has enough RAM and you want to avoid paging.
- Quantised models (`Q4_K_M`, `Q5_K_M`) balance accuracy and speed for embedded GPUs.

## Next Steps

- Add automated tests that mock the LLM output for deterministic CI.
- Wire the resolver into your speech/NLU pipeline and pass slot values to skill executors.
- Capture real user transcripts and fine-tune prompts or upgrade the model as needed.
