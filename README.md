# snaQSs Python Client

Python client for the snaQCs quantum error correction API. Authenticate once
with your API key, get typed result objects, and use all API endpoints from a
single entry point.

All examples can be run after setting `SNAQCS_API_KEY` and `SNAQCS_API_URL`.
See Auth below.

```bash
git clone https://github.com/point8/snaqcs-python-client
cd snaqcs-python-client
uv run example_fault_analysis.py
```

## Server compatibility

0.3.0 and later talk to the versioned `/api/v1` server API and need a snaQCs
server from the 2026-10-06 URL rename onwards. Older servers (unversioned
`/api/...` paths) need client 0.2.x; there is no version that works with both.

## Auth

The client requires an API key to connect to the snaQCs server:

```python
# Pass directly
client = SnaqcsClient(api_key="snaqcs_...", base_url="https://snaqcs.point8.cloud")
```

Or export environment variables before running:

```bash
export SNAQCS_API_KEY=snaqcs_...
export SNAQCS_API_URL=https://snaqcs.point8.cloud
```

**For contributors:** If you are running the snaQCs backend locally for
development (`just start-backend` → `http://localhost:6090`), you can connect
without a key — the dev server runs with authentication disabled. `client =
SnaqcsClient()` will default to `http://localhost:6090` when no `SNAQCS_API_URL` is
set.

## Declaring what counts as a logical failure

You define the logical failure; the server never guesses it. A protocol config
that sets a code (`code_config` or `decoder_config`) must say, in
`terminal_verdict`, what makes a shot fail when it ends:

| `terminal_verdict` | A shot fails when | Needs | Backends |
|---|---|---|---|
| `"target_state"` | the declared `target_state` is flipped | a code and `target_state` | all |
| `"any_logical"` | the residual is not correctable, X and Z alike, whatever state was prepared | a code, no `target_state` | numpy, stim |
| `"any_residual"` | any non-identity residual is left on `data_qubits` | `data_qubits`, no code | numpy, stim |
| unset | only the protocol's fail nodes decide | no code | all |

A protocol with a code and no `terminal_verdict` is refused (HTTP 422, or a
failed job), and so is a question the backend cannot answer. A code that only
`correct()` / `logical_failure()` in checks should use goes in `check_code`; those
builtins read `check_code` only, and `logical_failure()` judges `target_state`.

## Declaring the target state

With `terminal_verdict="target_state"`, the protocol says which logical state it
prepares in `target_state`. Each entry is a signed logical of the code: `Z<i>` is
`logical_z[i]`, `X<i>` is `logical_x[i]`. There is no default: an unset
`target_state` never means |0>_L.

| State | `target_state` |
|---|---|
| \|0>_L | `["+Z0"]` |
| \|1>_L | `["-Z0"]` |
| \|+>_L | `["+X0"]` |
| \|->_L | `["-X0"]` |
| logical Bell pair, ZZ parity | `["+Z0Z1"]` |

```python
config = {**protocol, "terminal_verdict": "target_state", "target_state": ["+X0"]}
result = client.sample_protocol(config=config, noise_config=noise, num_samples=10_000)
result["verdict_target"]
# {'target_state': ['+X0'], 'readout_basis': 'X', 'error_sector_judged': 'Z'}
```

The readout backends (tableau, clifft, SUSA) read the data out in the target's
basis. A protocol that does not prepare the declared state is refused before
sampling.

**Comparing bases.** A Z-basis target (`|0>`, `|1>`) gives the rate of logical X
flips. An X-basis target (`|+>`, `|->`) gives the rate of logical Z flips. They
are two different quantities from two runs, not one p_L. Their mean is the
basis-averaged rate, and their sum bounds the rate of any logical error.

## Non-Clifford circuits on clifft

`client.sample(...)` runs on the Pauli frame unless you pass `backend="clifft"`.
clifft simulates non-Clifford circuits (T, CCX) exactly. `m_i` still means a
flip: the outcome XOR the noiseless outcome, which the server certifies exactly
for every bit a check reads (`reference_check` in the result). A check that reads
`final_error` or `weight`, the decoder, correlated noise and sample details are
refused on clifft, and the weight histogram comes back as `None`. Each check
carries a 3-sigma Wilson interval (`ci_low`, `ci_high`), and the result names
the `seed` it used, so a run can be replayed.

This is direct Monte Carlo (at most 1e6 shots), so p_L below about 1e-5 is out
of reach here; for low p use the subset sampler (SUSA).

## Proving t_ft

`client.prove_ft(...)` proves how far a protocol is fault tolerant: the largest t
for which no fault configuration of weight <= t fails. It runs no samples.

```python
proto = {"asset_type": "protocol", "asset_id": 12}             # a library protocol
noise = {"asset_type": "noise", "asset_id": 3, "version": 1}  # a library noise model
r = client.prove_ft(protocol_ref=proto, noise_ref=noise, t_useful=5)
r["proven_t"], r["stop"], r["exact"]
# (3, 'refuted', True)   t_ft = 3 exactly; r["witness"] is a failing weight-4 configuration
```

`stop` says why the search ended:
- `refuted` or `upper_bound`: a failing configuration of weight `proven_t + 1` was
  found (`witness`). `proven_t` is exact.
- `saturated`: no weight can fail.
- `useful_limit`: `t_useful` was reached. `proven_t` is a lower bound.
- `budget`: `max_seconds` ran out. `proven_t` is a lower bound.
- `undecided`: a cap was hit, or a configuration could not be judged (`reason`).

The call is synchronous and allows at most 60 s (the server default). Longer proofs
run as a job with the same body:

```python
job = client.jobs.submit_protocol_ft_proof(
    {"refs": {"protocol": proto, "noise": noise}, "max_seconds": 1800}
)
job.wait().result["proven_t"]
```

## Development

```bash
uv run pytest tests/ -v
```
Integration tests against a local dev server are skipped automatically when the
server is not running.


## Acknowledgements

We acknowledge support for snaQCs development from the Bundesministeriums für
Forschung, Technologie und Raumfahrt (BMFTR) with the project snaqcs2025 -
Scalable near-term algorithms for quantum computing systems.


## License

MIT — see [LICENSE](LICENSE) for details.
