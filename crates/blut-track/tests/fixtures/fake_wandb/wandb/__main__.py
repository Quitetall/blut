# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
"""``python -m wandb``: records the command (``wandb sync DIR``)."""

import json
import os
import sys

with open(os.environ["FAKE_TRACKER_LOG"], "a", encoding="utf-8") as f:
    key = os.environ.get("WANDB_API_KEY")
    event = {
        "lib": "wandb",
        "call": "cli",
        "argv": sys.argv[1:],
        "api_key_reversed": key[::-1] if key else None,
    }
    f.write(json.dumps(event, sort_keys=True) + "\n")
