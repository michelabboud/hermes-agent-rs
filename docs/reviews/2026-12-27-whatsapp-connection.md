# WhatsApp bridge connection review

The coordinator ran the checks with Rust 1.98.1 on Linux. The independent deep reviewer
(GPT-6.1 Sol, xhigh) inspected Git objects from 46c8717 through 0849605. The reviewer
did not rerun the coordinator's checks. No live account or external bridge was used.

## Evidence and disposition

- An unsupported transport originally performed two independent requests. The regression
  failed before the change. The default now refuses the exchange. At 0849605 the platform
  library had 250 passing tests and all-target Clippy finished with warnings denied.
- The reviewer found that dividing the proof budget among addresses also shortened the
  authenticated reply window. A two-address loopback test with a 16-second response failed
  at 15.02 seconds. This can report failure after a media operation has already succeeded.
- After proof, the adapter keeps the same exchange alive until a separate absolute deadline.
  The delayed response passed in the 251-test run. An additional regression checks that
  a network failure reported after verification cannot replay a POST at another address.

The evidence covers local TCP and injected transport failures. Real TLS interoperability
and a live WhatsApp account are outside this test evidence.

Final platform library run including the replay case: 252 passed, 0 failed, 0 ignored.
