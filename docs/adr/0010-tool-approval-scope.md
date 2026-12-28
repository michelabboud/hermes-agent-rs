# Bind tool approvals to the dispatched arguments

Accepted 2026-12-28 for Plan 12C-1.

A tool name can have aliases. A schema can turn a text argument into a
list. Checking only the original spelling can therefore give a different
answer from checking the values a handler receives.

The CLI and service registries use the same canonical name, argument
coercion and policy evaluator. Each reads the owning profile. A malformed
policy blocks dispatch. All matching rules participate and deny takes
precedence over ask, which takes precedence over allow. An allow still
passes through the existing command, write, browser and other safeguards.

A person must answer an ask unless the same invocation has a saved grant.
The CLI uses an invocation digest in a separate key namespace. Chat keeps
its existing actor, route and session boundaries and separates policy
grants from shell approvals. Neither the smart judge nor a mode switch
can supply the human answer. Recheck refusals after a prompt.

The command-line preview uses the same evaluator without building a live
tool registry. The caller must supply the final argument types when
previewing a tool. The preview cannot promise that other guards will let
the invocation run.
