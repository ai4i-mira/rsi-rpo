# variants_s1: second training sample

80 training requests for the second training sample: for each request of `split_v1/training.json`, in the same order,
one of its 10 variants in `rsi/request_variants/pool/` chosen at random with seed 1. Same constraint types and time
windows as the base request, new values and wording (see `rsi/request_variants/README.md`). Validation and tests stay
those of `split_v2`. Registered as the dataset `variants_s1/training`; an experiment uses it with
`"split": "split_v2", "training_split": "variants_s1"`.

Generated from the pool; do not edit by hand.
