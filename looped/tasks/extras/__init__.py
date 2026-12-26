"""Extra tasks: tasks that are not in Fan et al.

A task here is a module like the ones one folder up (VOCAB_SIZE, EMBEDDING, make_batch), and its
config is configs/<name>.yaml. On the command line an extra task is always asked for by its name:
"all" means the paper's six tasks.
"""

from looped.tasks.extras import cups, cups_switch

EXTRA_TASKS = {
    "cups": cups,
    "cups_switch": cups_switch,
}
