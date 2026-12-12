# Historical experiment runtime

The monthly ablations and several October panel stages import helpers from
`tmp/rosina-optimization/scripts`. To recreate that directory from a full clone,
run these commands from the repository root:

```sh
python research/experiment_support/prepare_runtime.py
python research/experiment_support/prepare_runtime.py --check
```

The first command extracts `configs`, `scripts` and `src` from commit
`68868a0162d1232eb308f88293703710d97059a7`, applies the historical changes to
two portfolio scripts and seven library modules, and installs the 26 auxiliary
Python modules used by the experiment drivers and their imports. The native
manager arms separately select their original pinned implementation at runtime.
If a shallow clone is missing this commit, fetch the repository's full history
before running the bootstrap.

The second command compares every reconstructed file byte-for-byte. The base
checkout uses CRLF and the auxiliary modules use LF to match the original
receipts on all platforms. Conflicting files stop installation. To inspect a
separate copy, supply `--destination <empty-directory>` to either command.

Setup runs offline using Git and Python's standard library. Use the project
environment for the experiments themselves. Historical market data, precomputed
forecasts, orders, and per-request ledgers are separate inputs. The run guides
for [the monthly studies](../rosina_main_study/RUNNING.md) and
[the October panel](../model_panel_october/RUNNING.md) identify which files each
stage consumes.
