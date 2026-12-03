"""Print the selected q of the current run (results/<run>/selection.json); for job scripts."""
import json

import paths

print(json.loads((paths.RESULTS / "selection.json").read_text())["selected"]["q"])
