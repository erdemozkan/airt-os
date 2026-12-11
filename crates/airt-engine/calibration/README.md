# Calibration tools: result records

The tools here (`sweep.py`, `truth.py`, `longrun.py`, `heat.py`) measure the engine on a machine; `quiet.py`
is the gate they wait on; `measurements.txt` is what the device model is fitted on (`examples/calibrate`).
Every measuring run records the conditions it ran under, so a number never travels without them.

## What a record holds

Each run (one invocation of a tool) writes one JSON file next to its raw output, in `OUT.records/`
(for example `dist/calibration-raw/m3-sweep/out.jsonl.records/sweep-20261211T101500-4242.json`). The
run id is also written into the raw output (`run_id` in JSONL rows, `run: ID` on the `# before:` /
`# heat:` lines), so every raw row can be traced to its record. A record holds:

- the tool and its arguments, the working folder, and the raw output's path;
- the machine: model identifier (`hw.model`), chip, logical/physical/performance/efficiency cores, RAM,
  OS version, kernel and architecture;
- git: the commit, with `-dirty` when anything in the tree is uncommitted, the uncommitted files, and
  separately the uncommitted files in the code the numbers depend on (see below);
- the binary measured (`examples/infer` or `airtd`): path, size, mtime, sha256, and whether any of its
  Rust source is newer than it;
- power at the start and end (AC or battery, battery percent, low-power mode from `pmset -g`), and
  whether the gate saw the machine off AC at any time during the run;
- thermal state at the start and end (`pmset -g therm`: CPU speed limit, thermal warning level);
- the quiet gate at the start, before the first measurement, and after the last (load, top programs,
  the loud one if any), plus the gate's limits;
- start and end times, the measurements (one entry each, with the gate right after it), and
- `official`, `unofficial_reasons`, and `missing`.

At the end the tool prints the record's path and either `OFFICIAL (...)` or `UNOFFICIAL: reasons`.
`python3 -I record.py --show RECORD.json` prints that verdict again.

## Missing is missing

A value that could not be read or measured is `null` in the record, and `missing` (top level, or in
the measurement) says why. It is never 0: a run with no "generated" line has `gen_tok_s: null`, an
Intel Mac has `efficiency_cpus: null` ("one kind of core"), and unreadable power is not reported as AC.
`sweep.py --lines` never prints a phase it did not see; it prints a `# missing: ...` comment instead.

## When a run is unofficial

Any of these makes a run unofficial (all tools):

- the quiet gate never passed before the first measurement, or was not quiet then;
- another program was loud, the machine was on battery, or AC had just returned (settling) right after
  the last measurement (the load average after is recorded but not judged: our own runs raise it);
- AC power was lost at any time during the run, the power state is unknown, low-power mode was on, or
  the CPU speed was limited below 100%;
- engine code not committed: uncommitted (or untracked) files under `crates/airt-engine`, the root
  `Cargo.toml` or `.cargo/` (for `truth.py` also `crates/airtd` and the crates it uses). Changes to
  `measurements.txt` and to `*.md` files do not count. Reason: the numbers would belong to no commit,
  so nobody could rebuild what was measured. Changes elsewhere in the tree only add `-dirty` to the
  commit; the calibration scripts themselves count as engine code (they choose the prompts);
- the git commit cannot be read, the binary is missing, or older than its Rust source (rebuild);
- no measurements, or the run stopped early (gate timeout, an error, Ctrl-C: the record is still written).

And per tool (the minimums follow what each tool already does by default):

| tool | unofficial when |
|---|---|
| `sweep.py` | `--reps` < 3, `--generate` < 16, `--dry`, a model file missing, or any (prompt length, model, threads) point with fewer than 3 clean runs (parsed, no loud program after). Loud runs are dropped by `--lines` already, so one alone does not make the run unofficial. |
| `truth.py` | `--rounds` < 5, `--rest` < 30 s, `--max` < 32 (chat mode), `--dry`, a model file missing, a daemon that exits before it listens, a final frame without airtd's numbers or `sim`, or a model (and prompt length) with fewer than 5 clean rounds (round 0 is the warm-up and does not count). |
| `longrun.py` | `--quick` or `--dry`, a model file missing, any run skipped by the gate, any run without a `prompt: ... generated` line, a loud program or AC off right after any run (this tool keeps every run), or nothing left to run. |
| `heat.py` | `--repeats` < 3, `--rest` < 30 s, `--dry`, a model file missing, any repeat without a `prompt: ... generated` line, or a loud program or AC off right after any repeat. |

## Only official runs reach measurements.txt

`sweep.py --lines OUT.jsonl` reads the records in `OUT.jsonl.records/` and refuses (exit 1, nothing
printed) when any row it would use comes from an unofficial run, or has no record at all (rows written
before records existed, and the `--lines-text` / `--prompt-lines-text` inputs from the `truth*.sh`
scripts of other machines). It lists the runs and reasons.

To use them anyway, add `--allow-unofficial`: the lines are printed, and every line built from an
unofficial run has a comment line right above it:

    # UNOFFICIAL (--allow-unofficial): run 20261211T101500-4242: engine code not committed (...)
    m3 SmolLM2-135M-Instruct-Q8_0 dotprod 1 16 512.3 32 250.1

`examples/calibrate` skips every line that starts with `#` and does not allow comments at the end of a
data line, so the marker is a line of its own. Keep it with the line when you paste.

`truth.py --table` prints `UNOFFICIAL rows (run ...)` for the runs it shows that are unofficial.

## Trying a tool without measuring

`--dry` (all four tools) skips the quiet gate and runs a tiny part of the plan, so the record path can
be tried on a busy machine; such a run is always unofficial. `python3 -I record.py --self-test` checks
dirty detection, the reasons, null-not-zero, and the refusal, in a throwaway git repository.
