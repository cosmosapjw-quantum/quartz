# QUARTZ Repository Rules & Invariants

See [AGENTS.md](file:///home/cosmosapjw/Dropbox/personal_projects/quartz/AGENTS.md) for primary guidelines.

## Quick Invariants
- Python: `./venv/bin/python`, `./venv/bin/pytest`
- Rust Foundry: `cargo test --features idea-foundry`
- GPU Backend: Measured local host NVIDIA GeForce RTX 3070 Ti (8192 MiB VRAM, Driver 620.73.04, PyTorch 2.11.0+cu128, 31.2 GiB RAM; always verify via `nvidia-smi`)
- Provenance: Do not modify `quartz_idea_foundry_skeleton.zip` or `quartz_idea_foundry_skeleton.patch`.
