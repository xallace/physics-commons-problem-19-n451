# Physics Commons Problem 19 — four local search runs at length 451

Claim: strict local minimality within Hamming distance seven of the supplied sequence. Its energy is 16133, above the reference 12625; no official verification or benchmark score is claimed. Eight-flip non-improvability was not established.

Each numbered directory contains the original script, output and work log. Each of runs 2–4 records the SHA-256 of its predecessor’s original output. Use Python 3 with NumPy and SciPy; the work logs specify versions. From the archive root run these commands. They print JSON to standard output; do not overwrite the shipped output files, which later runs read as inputs.

```text
python Problem-19-n451-Lauf01/suche.py
python Problem-19-n451-Lauf02/gruppen_suche.py
python Problem-19-n451-Lauf03/gruppen_suche_5_bis_8.py
python Problem-19-n451-Lauf04/gezielte_suche_6_bis_8.py
```

Run 4 distinguishes exact minimization (six), a complete nonincrease exclusion (seven), and an incomplete nonincrease exclusion (eight). The work logs explain the integer lower bounds used for pruning.

Quick energy check with the Python standard library, from the archive root:

```python
import hashlib
import json
from pathlib import Path

spins = json.loads(Path("Problem-19-n451-Lauf01/ergebnis.json").read_text(encoding="utf-8"))["spins"]
assert len(spins) == 451 and set(spins) == {-1, 1}
bits = "".join("1" if spin == 1 else "0" for spin in spins)
assert hashlib.sha256(bits.encode("ascii")).hexdigest() == "5d20b80b32921420235756fb73f2c68222773568a0b02c3aed88b828b9690f65"
correlations = [sum(a * b for a, b in zip(spins, spins[k:])) for k in range(1, len(spins))]
assert sum(c * c for c in correlations) == 16133
```

This calculation checks the sequence and energy, not neighborhood optimality; use the original scripts and work logs for the latter. SHA256SUMS covers this readme and the twelve original research files.
