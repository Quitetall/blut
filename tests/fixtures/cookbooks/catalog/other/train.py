# SPDX-License-Identifier: Apache-2.0
"""Write a constant model to the file named by --out."""
import sys

with open(sys.argv[sys.argv.index("--out") + 1], "w") as f:
    f.write("{}\n")
