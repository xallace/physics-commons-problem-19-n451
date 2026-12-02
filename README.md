# Physics Commons Problem 19 — five local runs at length 451

Claim: strict local minimality within Hamming distance **eight** of the supplied sequence. At distance exactly eight, the minimum energy is **18,201**, an increase of **2,068** from **16,133**. This does not beat the reference of 12,625, prove global optimality or establish a statement for nine flips. No official verification or benchmark score is claimed.

Each numbered directory contains the original script, output and work log. Each of runs 2–5 records the SHA-256 of its predecessor’s original output. Use Python 3 with NumPy and SciPy; the work logs specify versions. From the repository root, the following commands reproduce runs 1–4 and print JSON to standard output. Do not overwrite the shipped output files, which later runs read as inputs.

```text
python Problem-19-n451-Lauf01/suche.py
python Problem-19-n451-Lauf02/gruppen_suche.py
python Problem-19-n451-Lauf03/gruppen_suche_5_bis_8.py
python Problem-19-n451-Lauf04/gezielte_suche_6_bis_8.py
```

Run 4 distinguished exact minimization (six), a complete nonincrease exclusion (seven), and a budget-limited audit (eight). [Run 5](Problem-19-n451-Lauf05/) completes the eight-flip case. Its 444 disjoint branches account for all 39,882,121,309,780,200 eight-site subsets. Flipping the zero-based sites `1, 122, 219, 222, 224, 226, 445, 450` attains the minimum. The lower bound comes from the complete integer audit, not from the witness alone. See the [run 5 result](Problem-19-n451-Lauf05/ergebnis.json) and [bound derivation and tests](Problem-19-n451-Lauf05/log.md).

To rerun the complete audit from scratch, use a **new** output path so the program does not reuse the completed checkpoint shipped in the repository:

```text
python Problem-19-n451-Lauf05/vollstaendige_achterpruefung.py --workers 3 --output run05-independent.json
```

The program reads the shipped run 4 output by default. After an interruption, repeat the same command to resume. For a complete replay, the output must have `complete: true`, `groups_remaining: 0`, `minimum_eight_flip_increment: 2068` and `minimum_eight_flip_energy: 18201`. The original ZIP remains an unchanged archive of runs 1–4; run 5 is available in the repository tree.

Quick energy check with the Python standard library, from the repository root:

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

This calculation checks the sequence and energy, not neighborhood optimality; use the original scripts and work logs for the latter. SHA256SUMS covers this readme and the fifteen research files. The existing MIT notice in [LICENSE-code.txt](LICENSE-code.txt) applies to the four programs it lists (runs 1–4); this addition does not change that notice.
