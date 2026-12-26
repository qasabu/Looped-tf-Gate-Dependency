# Rules for coding agents

- Read README.md first.
- A new gate goes in `looped/gates/<name>.py` and nowhere else: one file, one subclass of `Gate`.
- Do not change the update rule in `looped/model.py`, or `looped/train.py` or `looped/evaluate.py`, to add a gate.
- Use the make variables (`GATE=`, `TASK=`, `SEEDS=`, `STEPS=`, `HOLD=`, `STOP=`, `OWNSTOP=`, `LOOPCOST=`, `WRONGSTOP=`, `WINDOW=`, `ATTENTION=`, `KEEP=`), never the interactive menu.
- Set `WANDB_MODE=disabled` for test runs.
- Do not start full 100001-step runs or cluster jobs unless you are asked to.
- Run `make smoke` before you finish.
