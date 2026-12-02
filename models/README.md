Run the SFT and RL training commands in the main README. Full local training
checkpoints are excluded from Git. The deployable SFT transformer weights are
stored as three `servable/sft.safetensors.part-*` files, each below GitHub's
browser upload limit. The manifest records each part's SHA-256 checksum and
the checksum of the complete checkpoint. Docker verifies and reassembles
`servable/sft.safetensors` during its build. The RL format policy is in
`servable/rl_policy.json`.
