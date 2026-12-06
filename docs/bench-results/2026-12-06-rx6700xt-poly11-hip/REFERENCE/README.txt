poly.10 reference rows, copied unchanged from two exports Foreman audited PASS:
- qwen4-vs-qwen36-rx6700xt-20261206 (v2 labels), tgz sha256 3bf7f8ea8c243a0108fa7a46a0c9367533bba80beccb4737fc16059ca05c01b6: P-qwen4-q4kxl and P-qwen36-q4km (2026-12-06 ~02:55Z and ~03:33Z)
- qwen4-tailskip-poly10-INCOMPLETE-20261206, tgz sha256 72f6fa058bf16eccec5abf2da3677d660083316b56ca93d7ec5d3bb51e28532d: P-qwen4-q4kxl-ts0 (2026-12-06 06:08Z, the same config rerun)
The two poly.10 Qwen4 runs differ by 4-6% (chat 61.9 vs 58.4 tok/s, 32K prompt 1066 vs 1018 tok/s): a poly.11 difference under ~6% is within run-to-run spread here.
