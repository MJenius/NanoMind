# Decision ledger

| Date | Decision | Rationale / status |
|---|---|---|
| 2027-01-01 | Pin upstream commit c1a19e395d33448cb474be54bfa4f423257572f7 | Verified GitHub metadata and release recipes. HF snapshot pin pending. |
| 2027-01-01 | 123k primary candidate, 16k smaller smoke/comparison | Upstream recipes say 16 vs 4 shared cycles; prioritize longer trajectories rather than size alone. Actual checkpoints pending. |
| 2027-01-01 | Separate native 3.13 environment and NanoMind setup audit | Upstream expects 3.13/Rust and different versions; available Python 3.14 CPU packages are temporary diagnostic tooling. |
| 2027-01-01 | Policy-only backbone plus independent scorer | Upstream recipes disable value head. Do not invent value output. |
| 2027-01-01 | Store small upstream sample only; independent data acquisition bounded | Avoid data bloat, contamination and falsely claimed test results. |
| 2027-01-01 | No remote runtime or frontend yet | Baseline and research feasibility are first gates. Licensing and Git publication pending. |
| 2027-01-01 | Pin HF revision 8b053e57b5135e542a5fd02bf06f0659a4654da3 | Hashes match upstream SHA256SUMS. |
| 2027-01-01 | Stockfish 19 (sf_19 universal x86-64) as offline teacher | Latest official release; digest verified; never used in deployed move selection. |
| 2027-01-01 | Adapter re-implements upstream loop verbatim, no extrapolation past native T | Bitwise parity at native T; extra cycles have no trained parameters. |
| 2027-01-01 | Lichess puzzle prefix treated as non-independent | Overlaps ChessBench; Phase 1 needs de-dup or alternate source. |
| 2027-01-01 | P1-01 keeps all 2,200 records development-only | Unknown upstream membership and prefix sampling. Preserve source groups for future exclusion. |
| 2027-01-01 | Report general score gaps at 0.02, 0.05 and 0.10 | The stronger-label audit found candidate ranking reversals. Retain the planned primary tolerance and expose sensitivity. |
| 2027-01-01 | Compare every-cycle and stride-four observation | Live decoding overhead outweighed cycle savings. The stride-four follow-up reduces overhead but loses quality. |
| 2027-01-01 | Retain fixed reference and experimental joint policies | No robust general retention win. Puzzle specialist remains separate. |
