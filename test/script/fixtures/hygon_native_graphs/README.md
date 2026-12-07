# Hygon SDK graph export fixtures

These XML files are unchanged exports from the native communicator-init-only
probe in [PR #770, run 47674919717](https://github.com/flagos-ai/FlagCX/actions/runs/47674919717/job/146162756504),
attempt 1, commit `feb3dae6ea86a2f56492e4d34a4a9185639a71bb`.

Artifact: `unirunner-perf-hygon-simulated-2x4-full-1`, ID `15998837544`.
Original paths: `unirunner-perf/hygon/simulated-2x4/native-graphs/export/node{0,1}.xml`.

The vendor SDK exports two inactive graph entries with ID 2: pattern 6 and
pattern 3, each with `nchannels=0` and no children. Active ring/tree IDs remain
unique. Tests use these exact exports throughout the mocked preparation and
offline replay pipeline, checking that inactive entries retain their attributes
and order while only the approved active NET endpoints change.
