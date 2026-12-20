# Pinned XPolicyLab wire codec

Unmodified codec, schema, exception and message modules from
[XPolicyLab commit 53c5da5a01bc720d1cf0e6ab6ed212e8cef0eda2](https://github.com/XPolicyLab/XPolicyLab/tree/53c5da5a01bc720d1cf0e6ab6ed212e8cef0eda2/client_server/ws/protocol).
This is the XPolicyLab revision selected by RoboDojo 09bd5f5 and recorded in
`experiments/review-stmem/upstream-20261016.json`. `provenance.json` records exact
upstream paths and SHA-256 digests. Upstream Apache-2.0 LICENSE is included.

The STMem boundary test loads these four modules in temporary package namespaces
without upstream package initializers, which otherwise import unrelated server
machinery. Serialization and frame validation execute the unmodified upstream
implementations using NumPy, msgpack, msgpack-numpy and Pydantic. No simulator,
model weights, torch import, external checkout or network is required.
