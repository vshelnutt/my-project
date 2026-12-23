"""Keep scanner-cycle tests out of the live shadow ledger."""

import os
import tempfile

os.environ.setdefault(
    "HAL_SHADOW_LEDGER_PATH",
    os.path.join(tempfile.mkdtemp(prefix="hal-shadow-test-"),
                 "shadow_ledger.json"),
)
